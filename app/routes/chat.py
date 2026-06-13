"""
app/routes/chat.py - Chat endpoint (v1).

Thin HTTP seam over chat_service.process_chat. Request validation is handled by
Pydantic (FastAPI/our handler return 422 for bad bodies), the service owns the
whole RAG + security pipeline, and unexpected failures are shaped into a uniform
500 ErrorResponse by the global exception handlers (app/observability.py) — so
this route carries no error-handling boilerplate of its own.
"""
from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.chat import ChatRequest, ChatResponse, ErrorResponse
from app.services import chat_service

router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Process one chat turn",
    responses={500: {"model": ErrorResponse, "description": "Internal processing error"}},
)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    """Run the full RAG + security pipeline for a single chat turn."""
    # Reuse the HTTP correlation ID as the response audit ID (set by middleware).
    request_id = getattr(request.state, "request_id", None)
    return chat_service.process_chat(payload, request_id=request_id)
