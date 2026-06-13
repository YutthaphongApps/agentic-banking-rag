"""
app/main.py - FastAPI application entrypoint.

Wires the route modules onto a single app and exposes the ASGI `app` object
that uvicorn serves. Run locally with:

    uvicorn app.main:app --reload --port 8000

Endpoints:
    GET  /health          liveness  (no dependencies)
    GET  /ready           readiness (pings Azure OpenAI + Azure AI Search)
    POST /api/v1/chat     one grounded, security-screened chat turn (stateless)
    POST /api/v1/recovery one recovery-dialogue turn (stateful, session-aware FSM)
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.observability import (
    RequestContextMiddleware,
    configure_logging,
    register_exception_handlers,
)
from app.routes import chat, health, recovery

configure_logging()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Thai retail-banking RAG assistant — loan pre-screening & identity recovery.",
)

# Middleware runs outermost-first; add CORS last so it wraps everything (its
# headers are applied even to error responses from inner layers).
app.add_middleware(RequestContextMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[settings.request_id_header, "X-Process-Time-Ms"],
)

register_exception_handlers(app)

app.include_router(health.router)
app.include_router(chat.router)
app.include_router(recovery.router)


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    """Friendly pointer to the docs; not part of the documented API."""
    return {"service": settings.app_name, "version": settings.app_version, "docs": "/docs"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.server_host,
        port=settings.server_port,
        reload=settings.environment == "dev",
    )
