"""Build chronological, replayable timelines from governance decision traces.

The timeline is intentionally generic and frontend-friendly. It converts a
DecisionTrace into a JSON-serializable sequence of steps that can be rendered
in a visual workflow or replayed in order.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from governance.schemas import DecisionTrace


class TimelineBuilder:
    """Convert a DecisionTrace into a chronological timeline payload."""

    def build(self, trace: DecisionTrace) -> dict[str, Any]:
        """Return a structured timeline ready for frontend visualization."""
        steps: list[dict[str, Any]] = []
        started_at = trace.session.timestamp

        steps.append(
            self._make_step(
                timestamp=started_at,
                step_name="User Question",
                duration_ms=0,
                metadata={"question": trace.reasoning_metadata.get("input_question", "")},
            )
        )

        steps.append(
            self._make_step(
                timestamp=self._coerce_timestamp(started_at, 50),
                step_name="Retriever",
                duration_ms=50,
                metadata={
                    "retrieval_count": len(trace.retrieved_chunks),
                    "retrieval_scores": [chunk.similarity_score for chunk in trace.retrieved_chunks],
                },
            )
        )

        if trace.retrieved_chunks:
            steps.append(
                self._make_step(
                    timestamp=self._coerce_timestamp(started_at, 120),
                    step_name="Retrieved Chunks",
                    duration_ms=70,
                    metadata={
                        "chunks": [
                            {
                                "document_name": chunk.document_name,
                                "similarity_score": chunk.similarity_score,
                                "retrieval_rank": chunk.retrieval_rank,
                            }
                            for chunk in trace.retrieved_chunks
                        ]
                    },
                )
            )

        steps.append(
            self._make_step(
                timestamp=self._coerce_timestamp(started_at, 200),
                step_name="Prompt Built",
                duration_ms=60,
                metadata={
                    "prompt_version": trace.session.prompt_version,
                    "prompt_preview": trace.prompt[:240] if trace.prompt else "",
                },
            )
        )

        if trace.tool_calls:
            steps.append(
                self._make_step(
                    timestamp=self._coerce_timestamp(started_at, 280),
                    step_name="Tool Calls",
                    duration_ms=sum(call.execution_time_ms or 0 for call in trace.tool_calls),
                    metadata={
                        "tool_calls": [
                            {
                                "tool_name": call.tool_name,
                                "output_summary": call.output_summary,
                                "execution_time_ms": call.execution_time_ms,
                            }
                            for call in trace.tool_calls
                        ]
                    },
                )
            )

        steps.append(
            self._make_step(
                timestamp=self._coerce_timestamp(started_at, 350),
                step_name="Gemini",
                duration_ms=max(1, int((trace.latency or 0.0) * 1000) if trace.latency is not None else 0),
                metadata={
                    "model_version": trace.session.model_version,
                    "total_tokens": trace.total_tokens,
                },
            )
        )

        steps.append(
            self._make_step(
                timestamp=self._coerce_timestamp(started_at, 450),
                step_name="Answer Generated",
                duration_ms=20,
                metadata={"response_preview": trace.response[:240] if trace.response else ""},
            )
        )

        steps.append(
            self._make_step(
                timestamp=self._coerce_timestamp(started_at, 500),
                step_name="Stored",
                duration_ms=10,
                metadata={"session_id": trace.session.session_id},
            )
        )

        return {
            "session_id": trace.session.session_id,
            "timeline": steps,
            "replay": {
                "enabled": True,
                "step_count": len(steps),
                "order": [step["step_name"] for step in steps],
            },
        }

    def replay(self, timeline: dict[str, Any]) -> list[dict[str, Any]]:
        """Return the timeline steps in replay order."""
        return timeline.get("timeline", [])

    def _make_step(
        self,
        *,
        timestamp: datetime,
        step_name: str,
        duration_ms: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "timestamp": timestamp.isoformat(),
            "step_name": step_name,
            "duration_ms": duration_ms,
            "metadata": metadata,
        }

    def _coerce_timestamp(self, base: datetime, offset_ms: int) -> datetime:
        return base.fromtimestamp(base.timestamp() + (offset_ms / 1000.0))


__all__ = ["TimelineBuilder"]
