"""Pydantic models for the Decision Assurance Platform governance pipeline.

These schemas provide typed, serializable representations for sessions,
requests, retrieved evidence, tool usage, decision traces, trust analysis,
and audit reporting.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

try:
    from pydantic import BaseModel, ConfigDict, Field
except ImportError:  # pragma: no cover - fallback for older Pydantic installs
    from pydantic import BaseModel, Field  # type: ignore

    ConfigDict = None  # type: ignore


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class BaseSchema(BaseModel):
    """Common base class with production-friendly serialization helpers."""

    if ConfigDict is not None:
        model_config = ConfigDict(
            extra="forbid",
            populate_by_name=True,
            str_strip_whitespace=True,
            validate_assignment=True,
        )

    def to_dict(self, *, by_alias: bool = False, exclude_none: bool = True) -> dict[str, Any]:
        """Return a plain Python dictionary representation."""
        if hasattr(self, "model_dump"):
            return self.model_dump(  # type: ignore[attr-defined]
                by_alias=by_alias,
                exclude_none=exclude_none,
                mode="python",
            )
        return self.dict(by_alias=by_alias, exclude_none=exclude_none)  # type: ignore[attr-defined]

    def to_json(self, *, by_alias: bool = False, exclude_none: bool = True, indent: int = 2) -> str:
        """Return a JSON string representation."""
        if hasattr(self, "model_dump_json"):
            return self.model_dump_json(  # type: ignore[attr-defined]
                by_alias=by_alias,
                exclude_none=exclude_none,
                indent=indent,
            )
        return json.dumps(self.to_dict(by_alias=by_alias, exclude_none=exclude_none), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BaseSchema":
        """Create a model instance from a dictionary."""
        if hasattr(cls, "model_validate"):
            return cls.model_validate(data)  # type: ignore[misc]
        return cls.parse_obj(data)  # type: ignore[misc]


class Session(BaseSchema):
    """Represents a single AI interaction session."""

    session_id: str
    user_id: str | None = None
    timestamp: datetime = Field(default_factory=_utc_now)
    model_version: str = Field(default="unknown")
    embedding_model: str = Field(default="unknown")
    prompt_version: str = Field(default="unknown")


class ChatRequest(BaseSchema):
    """Represents a user request within a session."""

    question: str
    session_id: str


class RetrievedChunk(BaseSchema):
    """Represents a retrieved knowledge-base chunk."""

    document_name: str
    chunk_text: str
    similarity_score: float = Field(ge=0.0)
    retrieval_rank: int = Field(ge=1)


class ToolCall(BaseSchema):
    """Represents an external tool invocation used during decision making."""

    tool_name: str
    input_parameters: dict[str, Any] = Field(default_factory=dict)
    output_summary: str = ""
    execution_time_ms: int | None = Field(default=None, ge=0)


class DecisionTrace(BaseSchema):
    """Full trace captured for a decision-making workflow."""

    session: Session
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    reasoning_metadata: dict[str, Any] = Field(default_factory=dict)
    prompt: str = ""
    response: str = ""
    latency: float | None = Field(default=None, ge=0.0)
    total_tokens: int | None = Field(default=None, ge=0)
    confidence_score_placeholder: float | None = Field(default=None, ge=0.0, le=1.0)


class DecisionSummary(BaseSchema):
    """Short-form summary of the decision outcome."""

    summary: str
    confidence: float | None = Field(default=None, ge=0.0, le=100.0)
    explanation: str | None = None


class TrustAnalysis(BaseSchema):
    """Trust assessment derived from evidence quality and runtime signals."""

    evidence_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    retrieval_quality: float | None = Field(default=None, ge=0.0, le=1.0)
    latency_factor: float | None = Field(default=None, ge=0.0, le=1.0)
    final_trust_score: float | None = Field(default=None, ge=0.0, le=100.0)
    confidence_level: str | None = None
    breakdown: dict[str, float] | None = None
    reasoning: str | None = None


class KnowledgeGap(BaseSchema):
    """Represents a missing or weak knowledge area discovered during analysis."""

    gap_id: str | None = None
    title: str
    description: str
    detected_at: datetime = Field(default_factory=_utc_now)
    severity: str = Field(default="medium")
    evidence: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class DriftEvent(BaseSchema):
    """Represents a detected drift or change in system behavior."""

    event_id: str | None = None
    event_type: str
    summary: str
    detected_at: datetime = Field(default_factory=_utc_now)
    severity: str = Field(default="medium")
    details: dict[str, Any] = Field(default_factory=dict)
    affected_components: list[str] = Field(default_factory=list)


class AuditReport(BaseSchema):
    """Aggregated governance report for a decision workflow."""

    report_id: str | None = None
    generated_at: datetime = Field(default_factory=_utc_now)
    session_id: str | None = None
    decision_trace: DecisionTrace | None = None
    decision_summary: DecisionSummary | None = None
    trust_analysis: TrustAnalysis | None = None
    knowledge_gaps: list[KnowledgeGap] = Field(default_factory=list)
    drift_events: list[DriftEvent] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


__all__ = [
    "AuditReport",
    "BaseSchema",
    "ChatRequest",
    "DecisionSummary",
    "DecisionTrace",
    "DriftEvent",
    "KnowledgeGap",
    "RetrievedChunk",
    "Session",
    "ToolCall",
    "TrustAnalysis",
]
