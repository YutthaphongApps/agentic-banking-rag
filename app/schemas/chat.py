"""
chat.py - Pydantic schemas for chat API

Production patterns:
- Strict input validation (banking requires)
- Documented examples for OpenAPI/Swagger
- Versioned schemas (v1) for backward compatibility
"""
from datetime import datetime
from typing import Optional, List, Literal
from pydantic import BaseModel, Field, field_validator


# ───────── Request Schemas ─────────

class ChatRequest(BaseModel):
    """Request body for POST /api/v1/chat"""
    
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User's question or message (Thai or English)",
        examples=["ป้าเปลี่ยนมือถือแล้วเข้าแอปไม่ได้"],
    )
    
    session_id: Optional[str] = Field(
        None,
        description="Conversation session ID (for context continuity)",
        examples=["sess_abc123"],
    )
    
    user_id: Optional[str] = Field(
        None,
        description="User identifier (anonymized OK)",
        examples=["user_anon_001"],
    )
    
    channel: Literal["chat", "voice", "agent"] = Field(
        "chat",
        description="Channel of origin",
    )
    
    @field_validator("query")
    @classmethod
    def validate_query_not_blank(cls, v: str) -> str:
        """Reject queries that are only whitespace."""
        if not v.strip():
            raise ValueError("Query cannot be only whitespace")
        return v.strip()


# ───────── Response Schemas ─────────

class SourceCitation(BaseModel):
    """A source document used in generating the answer."""
    
    source_file: str = Field(..., examples=["personal_loan_policy.txt"])
    chunk_id: int = Field(..., examples=[0])
    category: str = Field(..., examples=["personal_loan"])
    score: float = Field(..., ge=0, description="Vector similarity score")
    rerank_score: Optional[float] = Field(
        None,
        description="Semantic reranker score (when available)",
    )


class SecurityAudit(BaseModel):
    """Security checks performed during request processing."""
    
    pii_detected: bool = False
    pii_types: List[str] = Field(default_factory=list)
    credential_request_blocked: bool = Field(
        False,
        description="True if AI was about to ask for PIN/OTP/password (and was blocked)",
    )
    confidence_score: Optional[float] = Field(
        None,
        description="Top reranker score for confidence assessment",
    )


class ChatResponse(BaseModel):
    """Response body for POST /api/v1/chat"""
    
    request_id: str = Field(
        ...,
        description="Unique request ID for audit trail",
        examples=["req_550e8400-e29b-41d4-a716-446655440000"],
    )
    
    answer: str = Field(
        ...,
        description="AI-generated answer (grounded on knowledge base)",
    )
    
    sources: List[SourceCitation] = Field(
        default_factory=list,
        description="Source documents cited in the answer",
    )
    
    refused: bool = Field(
        False,
        description="True if AI refused to answer (out-of-scope or low confidence)",
    )
    
    refusal_reason: Optional[str] = Field(
        None,
        description="Why the AI refused (if refused=True)",
        examples=["low_confidence", "security_guard", "out_of_scope"],
    )
    
    should_escalate: bool = Field(
        False,
        description="Suggests transferring to human agent",
    )
    
    security: SecurityAudit = Field(
        default_factory=SecurityAudit,
        description="Security audit results",
    )
    
    processing_time_ms: float = Field(
        ...,
        ge=0,
        description="Total processing time in milliseconds",
    )
    
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Response timestamp (UTC)",
    )


# ───────── Error Response Schema ─────────

class ErrorResponse(BaseModel):
    """Standard error response."""
    
    error: str
    detail: Optional[str] = None
    request_id: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)