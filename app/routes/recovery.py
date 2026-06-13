"""
app/routes/recovery.py - Recovery dialogue endpoint (v1).

Thin HTTP seam over dialogue_service.process_recovery_turn — the stateful,
session-aware counterpart to /api/v1/chat. Validation is Pydantic; the service
owns the FSM + guards + retrieval; unhandled errors become a uniform 500 via the
global exception handlers. Multi-turn: omit session_id on the first call (the
response returns a minted one) and pass it back on every subsequent turn.
"""
from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.chat import ErrorResponse
from app.schemas.recovery import RecoveryRequest, RecoveryResponse
from app.services import dialogue_service

router = APIRouter(prefix="/api/v1", tags=["recovery"])


@router.post(
    "/recovery",
    response_model=RecoveryResponse,
    summary="Process one recovery-dialogue turn (session-aware, multi-turn)",
    responses={500: {"model": ErrorResponse, "description": "Internal processing error"}},
)
def recovery(payload: RecoveryRequest, request: Request) -> RecoveryResponse:
    """Advance the recovery state machine by one turn for this session."""
    # Reuse the HTTP correlation ID as the per-turn audit ID (set by middleware).
    request_id = getattr(request.state, "request_id", None)
    return dialogue_service.process_recovery_turn(payload, request_id=request_id)
