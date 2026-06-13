"""
health.py - Health and readiness probe schemas
Used by Kubernetes liveness/readiness probes.
"""
from datetime import datetime
from typing import Dict, Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Liveness probe response (app is running)."""
    
    status: Literal["healthy", "unhealthy"] = "healthy"
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    version: str = "1.0.0"


class ReadinessResponse(BaseModel):
    """Readiness probe response (app + dependencies OK)."""
    
    status: Literal["ready", "not_ready"]
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    checks: Dict[str, str] = Field(
        default_factory=dict,
        description="Status of each dependency check",
        examples=[{
            "azure_openai": "ok",
            "azure_search": "ok",
        }],
    )