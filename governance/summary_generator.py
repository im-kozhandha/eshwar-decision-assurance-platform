"""Generate plain-English summaries for decision traces."""

from __future__ import annotations

from typing import Any

from governance.schemas import DecisionSummary, DecisionTrace, TrustAnalysis


class SummaryGenerator:
    """Create a simple, non-technical summary from a completed decision trace."""

    def generate(
        self,
        trace: DecisionTrace,
        *,
        rag_result: dict[str, Any] | None = None,
        trust_analysis: TrustAnalysis | None = None,
    ) -> DecisionSummary:
        """Return a structured summary suitable for a non-technical reviewer."""
        answer = (rag_result or {}).get("answer") or trace.response or "No answer available"
        question = trace.reasoning_metadata.get("input_question") or "No question recorded"
        documents = ", ".join(chunk.document_name for chunk in trace.retrieved_chunks) or "no supporting documents"
        evidence_count = len(trace.retrieved_chunks)
        process_summary = (
            f"The system looked at {evidence_count} supporting piece(s) of information and used the best match to form an answer."
        )
        explanation = (
            f"Question: {question}. Evidence used: {documents}. "
            f"Decision process: {process_summary}. Final answer: {answer}."
        )
        confidence = trust_analysis.final_trust_score if trust_analysis else None
        return DecisionSummary(
            summary=answer[:240],
            confidence=confidence,
            explanation=explanation,
        )


__all__ = ["SummaryGenerator"]
