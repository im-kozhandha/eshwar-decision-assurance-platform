"""Configurable trust scoring helpers for RAG governance and decision traces."""

from __future__ import annotations

from typing import Any

from governance.schemas import DecisionTrace, TrustAnalysis


class TrustEngine:
    """Compute a configurable trust score from retrieval and runtime signals."""

    def __init__(
        self,
        *,
        similarity_weight: float = 0.35,
        support_weight: float = 0.20,
        retrieval_weight: float = 0.20,
        latency_weight: float = 0.15,
        diversity_weight: float = 0.10,
        min_score: float = 0.0,
        max_score: float = 100.0,
    ) -> None:
        self.similarity_weight = similarity_weight
        self.support_weight = support_weight
        self.retrieval_weight = retrieval_weight
        self.latency_weight = latency_weight
        self.diversity_weight = diversity_weight
        self.min_score = min_score
        self.max_score = max_score

    def evaluate(
        self,
        trace: DecisionTrace,
        *,
        rag_result: dict[str, Any] | None = None,
        latency_ms: int | None = None,
        average_similarity: float | None = None,
        supporting_documents: int | None = None,
        retrieval_success: bool | None = None,
        retrieved_chunks: int | None = None,
        source_diversity: float | None = None,
    ) -> TrustAnalysis:
        """Return a structured trust assessment with a transparent breakdown."""
        retrieved_count = retrieved_chunks if retrieved_chunks is not None else len(trace.retrieved_chunks)
        if average_similarity is None:
            avg_similarity = (
                sum(chunk.similarity_score for chunk in trace.retrieved_chunks) / retrieved_count
                if retrieved_count
                else 0.0
            )
        else:
            avg_similarity = average_similarity

        support_count = supporting_documents if supporting_documents is not None else max(0, len(trace.retrieved_chunks))
        success_flag = retrieval_success if retrieval_success is not None else not (rag_result or {}).get("retrieval_weak", False)
        diversity_score = source_diversity if source_diversity is not None else min(1.0, max(0.0, support_count / max(1, retrieved_count)))

        similarity_component = max(0.0, min(1.0, avg_similarity))
        support_component = max(0.0, min(1.0, support_count / max(1, retrieved_count or 1)))
        retrieval_component = 1.0 if success_flag else 0.0
        latency_seconds = (latency_ms or 0) / 1000 if latency_ms is not None else None
        if latency_seconds is None:
            latency_component = 0.5
        elif latency_seconds <= 1.0:
            latency_component = 1.0
        elif latency_seconds <= 3.0:
            latency_component = 0.8
        else:
            latency_component = 0.5
        diversity_component = max(0.0, min(1.0, diversity_score))

        weighted_score = (
            (self.similarity_weight * similarity_component)
            + (self.support_weight * support_component)
            + (self.retrieval_weight * retrieval_component)
            + (self.latency_weight * latency_component)
            + (self.diversity_weight * diversity_component)
        )
        normalized_score = min(
            self.max_score,
            max(self.min_score, weighted_score * self.max_score),
        )

        confidence_level = self._confidence_for_score(normalized_score)
        breakdown = {
            "similarity_component": round(similarity_component, 3),
            "support_component": round(support_component, 3),
            "retrieval_component": round(retrieval_component, 3),
            "latency_component": round(latency_component, 3),
            "diversity_component": round(diversity_component, 3),
            "weighted_score": round(weighted_score, 3),
        }
        reasoning_parts = [
            f"similarity={similarity_component:.2f} contributes {self.similarity_weight:.2f}",
            f"support={support_component:.2f} contributes {self.support_weight:.2f}",
            f"retrieval_success={retrieval_component:.2f} contributes {self.retrieval_weight:.2f}",
            f"latency={latency_component:.2f} contributes {self.latency_weight:.2f}",
            f"diversity={diversity_component:.2f} contributes {self.diversity_weight:.2f}",
        ]
        reasoning = "; ".join(reasoning_parts) + f"; final_score={normalized_score:.2f}/{self.max_score:.0f}"

        return TrustAnalysis(
            evidence_strength=similarity_component,
            retrieval_quality=support_component,
            latency_factor=latency_component,
            final_trust_score=round(normalized_score, 2),
            confidence_level=confidence_level,
            breakdown=breakdown,
            reasoning=reasoning,
        )

    def _confidence_for_score(self, score: float) -> str:
        """Map a numeric score to a simple confidence label."""
        if score >= 80:
            return "High"
        if score >= 50:
            return "Medium"
        return "Low"


__all__ = ["TrustEngine"]
