"""
app/routes/health.py - Liveness and readiness probes.

Two distinct concerns (Kubernetes semantics):
- GET /health  → liveness: is the process up at all? Never touches a
  dependency, so a flaky backend can't cause pods to be killed.
- GET /ready   → readiness: are we able to serve traffic? Pings Azure OpenAI
  and Azure AI Search; returns 503 when any dependency is down so the load
  balancer stops routing to this pod until it recovers.
"""
from __future__ import annotations

from fastapi import APIRouter, Response, status

from app.config import settings
from app.schemas.health import HealthResponse, ReadinessResponse
from app.services.rag_service import get_rag_service

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe",
)
def health() -> HealthResponse:
    """Return healthy as long as the process can serve this request."""
    return HealthResponse(status="healthy", version=settings.app_version)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness probe",
    responses={503: {"model": ReadinessResponse, "description": "A dependency is unavailable"}},
)
def ready(response: Response) -> ReadinessResponse:
    """Ping each Azure backend; ready only when all dependencies report ok."""
    checks = get_rag_service().check_dependencies()
    all_ok = all(v == "ok" for v in checks.values())

    if not all_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return ReadinessResponse(
        status="ready" if all_ok else "not_ready",
        checks=checks,
    )
