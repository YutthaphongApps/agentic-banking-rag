"""
recovery.py - Pydantic schemas for the Recovery dialogue API (v1).

Separate from chat.py on purpose: /api/v1/recovery is a stateful, multi-turn,
session-aware conversation (a RecoveryCase per session_id), whereas /api/v1/chat
is a stateless single-turn Q&A. Reuses SourceCitation + SecurityAudit from chat.py
so the audit shape stays consistent across both products.
"""
from datetime import datetime
from typing import Optional, List, Literal

from pydantic import BaseModel, Field, field_validator

# Reuse the shared audit/citation shapes — keep one source of truth.
from app.schemas.chat import SecurityAudit, SourceCitation


class RecoveryRequest(BaseModel):
    """Request body for POST /api/v1/recovery (one turn of a recovery dialogue)."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User's message for this turn (Thai or English)",
        examples=["เปลี่ยนมือถือเครื่องใหม่แล้วเข้าแอปไม่ได้"],
    )
    session_id: Optional[str] = Field(
        None,
        description="Conversation/session ID. Omit on the first turn — the server "
        "mints one and returns it; reuse it on every subsequent turn.",
        examples=["sess_abc123"],
    )
    user_id: Optional[str] = Field(
        None,
        description="Anonymized user identifier (optional).",
        examples=["user_anon_001"],
    )
    channel: Literal["chat", "voice", "agent"] = Field(
        "chat",
        description="Channel of origin.",
    )

    @field_validator("query")
    @classmethod
    def validate_query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Query cannot be only whitespace")
        return v.strip()


class ToolCallAudit(BaseModel):
    """A single agentic tool call surfaced on the response (masked, observability).

    Mirrors one entry of the case audit_log's tool_calls. Banking tool results are
    masked by construction, so this carries no PII/secret.
    """

    name: str = Field(..., description="Tool invoked.", examples=["check_otp_delivery_status"])
    iteration: int = Field(..., description="ReAct loop iteration the call happened in.")
    recommended_action: Optional[str] = Field(
        None, description="Tool's recommended action.", examples=["PROCEED", "VERIFY", "ESCALATE"]
    )
    result: dict = Field(default_factory=dict, description="Masked tool result.")


class RecoveryResponse(BaseModel):
    """Response body for POST /api/v1/recovery."""

    request_id: str = Field(..., description="Correlation ID (== X-Request-ID).")
    case_id: str = Field(..., description="Recovery case ID (audit trail key).")
    session_id: str = Field(..., description="Session ID (reuse on the next turn).")

    message: str = Field(..., description="Assistant's reply for this turn.")
    current_state: str = Field(..., description="FSM state after this turn.", examples=["gather_context"])
    intent: Optional[str] = Field(None, description="Detected recovery intent.", examples=["device_change"])

    sources: List[SourceCitation] = Field(
        default_factory=list,
        description="SOP documents cited (present when a SOP was recommended).",
    )
    tool_calls: List[ToolCallAudit] = Field(
        default_factory=list,
        description="Agentic banking tools invoked this turn (masked, observability).",
    )

    refused: bool = Field(False, description="True if the turn was refused (guard hit).")
    refusal_reason: Optional[str] = Field(
        None,
        description="Why the turn was refused.",
        examples=["user_revealed_secret", "injection_attempt", "security_guard"],
    )
    should_escalate: bool = Field(False, description="True when handing off to a human.")
    escalation_status: str = Field("none", description="none | pending | escalated")

    security: SecurityAudit = Field(default_factory=SecurityAudit, description="Per-turn security audit.")

    processing_time_ms: float = Field(..., ge=0)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
