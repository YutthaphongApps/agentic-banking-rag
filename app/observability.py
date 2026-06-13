"""
app/observability.py - Request correlation, logging enrichment, and error shaping.

Three production concerns, kept in the web/infra layer (the services stay
framework-agnostic):

1. Correlation ID — every request gets a stable ``request_id`` (client-supplied
   via the configured header, or freshly minted). It is stored in a contextvar
   so *every* log line emitted during the request carries it, echoed back in the
   response header, and made available to routes via ``request.state.request_id``
   so the same ID lands in the ChatResponse audit trail.

2. Structured request logging + timing — one log line at start, one at finish
   (with status code and elapsed ms), plus an ``X-Process-Time-Ms`` header.

3. Uniform error shaping — validation, HTTP, and unhandled errors all return the
   same :class:`ErrorResponse` body, always stamped with the request_id.
"""
from __future__ import annotations

import logging
import time
import uuid
from contextvars import ContextVar

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import settings
from app.schemas.chat import ErrorResponse

logger = logging.getLogger("app.request")

# Holds the current request's correlation ID for log enrichment. "-" outside any
# request (startup logs, self-tests) so the format string never breaks.
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


def current_request_id() -> str:
    """Return the correlation ID for the in-flight request (or '-' if none)."""
    return request_id_ctx.get()


def new_request_id() -> str:
    """Mint a fresh correlation ID."""
    return f"req_{uuid.uuid4()}"


class RequestIdFilter(logging.Filter):
    """Injects ``request_id`` onto every LogRecord so the formatter can show it."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get()
        return True


def configure_logging() -> None:
    """
    Install a root logging config whose format includes the correlation ID.

    Idempotent: replaces handlers on the root logger so repeated calls (reload,
    tests) don't stack duplicate output.
    """
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s"
        )
    )
    handler.addFilter(RequestIdFilter())

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(settings.log_level)


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns a correlation ID, times the request, and logs start/finish."""

    async def dispatch(self, request: Request, call_next):
        incoming = request.headers.get(settings.request_id_header)
        request_id = incoming or new_request_id()
        request.state.request_id = request_id
        token = request_id_ctx.set(request_id)

        start = time.perf_counter()
        logger.info("→ %s %s", request.method, request.url.path)
        try:
            response = await call_next(request)
        except Exception:
            # Let the registered exception handlers build the response body;
            # just record how long we got before failing.
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            logger.exception("✗ %s %s failed after %.1fms", request.method, request.url.path, elapsed)
            raise
        finally:
            request_id_ctx.reset(token)

        elapsed = round((time.perf_counter() - start) * 1000, 2)
        response.headers[settings.request_id_header] = request_id
        response.headers["X-Process-Time-Ms"] = str(elapsed)
        logger.info("← %s %s %s (%.1fms)", request.method, request.url.path, response.status_code, elapsed)
        return response


def _error(status_code: int, error: str, detail: str, request: Request) -> JSONResponse:
    """Build a uniform ErrorResponse JSON payload carrying the request_id."""
    request_id = getattr(request.state, "request_id", None) or current_request_id()
    body = ErrorResponse(error=error, detail=detail, request_id=request_id)
    response = JSONResponse(status_code=status_code, content=body.model_dump(mode="json"))
    response.headers[settings.request_id_header] = request_id
    return response


def register_exception_handlers(app: FastAPI) -> None:
    """Wire uniform ErrorResponse handlers for validation, HTTP, and unhandled errors."""

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "validation_error",
            f"Request validation failed: {exc.errors()}",
            request,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, "http_error", str(exc.detail), request)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", type(exc).__name__)
        return _error(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "internal_error",
            f"{type(exc).__name__}: an unexpected error occurred",
            request,
        )
