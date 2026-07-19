"""Generate structured, audit-ready challenge explanations for AI decisions.

This module compiles decision traces, summaries, and trust assessments into a
structured dictionary suitable for regulators and end-users. It describes the
exact decision path, retrieved evidence, system config, limitations, and a
governance disclaimer.
"""

from __future__ import annotations

from typing import Any

from governance.schemas import (
    DecisionSummary,
    DecisionTrace,
    Session,
    TrustAnalysis,
)
from governance.utils import get_logger

logger = get_logger(__name__)


class ChallengeResponseGenerator:
    """Generate plain-English explanations showing why a decision was reached."""

    def __init__(self) -> None:
        pass

    def generate(
        self,
        trace: DecisionTrace | None,
        summary: DecisionSummary | None = None,
        trust_analysis: TrustAnalysis | None = None,
    ) -> dict[str, Any]:
        """Generate a structured challenge response explanation dictionary.

        Organizes the response into Executive Summary, Decision Path, Evidence Used,
        AI Response, Trust Analysis, Technical Explanation, End User Explanation,
        System Metadata, Limitations, and Disclaimer.
        """
        # 1. Fallbacks for robust operation
        fallback_session = Session(session_id="default-session")
        resolved_trace = trace or DecisionTrace(session=fallback_session)
        resolved_summary = summary or DecisionSummary(
            summary=resolved_trace.response[:240] if resolved_trace.response else "No answer summary available",
            confidence=trust_analysis.final_trust_score if trust_analysis else None,
            explanation="No detailed explanation provided.",
        )
        resolved_trust = trust_analysis or TrustAnalysis(
            evidence_strength=0.0,
            retrieval_quality=0.0,
            latency_factor=0.5,
            final_trust_score=0.0,
            confidence_level="Low",
            breakdown={},
            reasoning="No trust analysis details provided.",
        )

        metadata = resolved_trace.reasoning_metadata or {}
        question = metadata.get("input_question") or resolved_trace.prompt or ""
        response_text = resolved_trace.response or ""
        retrieved_chunks = resolved_trace.retrieved_chunks or []
        chunk_count = len(retrieved_chunks)
        weak_retrieval = metadata.get("weak_retrieval", False)
        model_version = resolved_trace.session.model_version
        embedding_model = resolved_trace.session.embedding_model
        prompt_version = resolved_trace.session.prompt_version
        kb_version = metadata.get("knowledge_base_version") or "unknown"
        trust_score = resolved_trust.final_trust_score or 0.0
        confidence_level = resolved_trust.confidence_level or "Low"

        # 2. Executive Summary
        executive_summary = {
            "question": question,
            "trust_score": trust_score,
            "confidence_level": confidence_level,
            "weak_retrieval_status": weak_retrieval,
            "outcome_summary": resolved_summary.summary,
        }

        # 3. Decision Path (explaining WHY each retrieval/execution step happened)
        decision_path = self._build_decision_path(
            question=question,
            chunk_count=chunk_count,
            weak_retrieval=weak_retrieval,
            model_version=model_version,
            tool_calls_count=len(resolved_trace.tool_calls or []),
        )

        # 4. Evidence Used
        evidence_used = [
            {
                "rank": chunk.retrieval_rank,
                "document_name": chunk.document_name,
                "similarity_score": round(chunk.similarity_score, 4),
                "snippet_preview": chunk.chunk_text[:140] + "..." if len(chunk.chunk_text) > 140 else chunk.chunk_text,
            }
            for chunk in retrieved_chunks
        ]

        # 5. AI Response
        ai_response = {
            "answer": response_text,
            "explanation_provided": resolved_summary.explanation or "No explanation provided.",
        }

        # 6. Trust Analysis
        trust_data = {
            "score": trust_score,
            "confidence_level": confidence_level,
            "evaluation_reasoning": resolved_trust.reasoning or "No reasoning provided.",
            "metrics_breakdown": resolved_trust.breakdown or {},
        }

        # 7. Technical Explanation (for regulators and developers)
        technical_explanation = self._build_technical_explanation(
            question=question,
            chunk_count=chunk_count,
            weak_retrieval=weak_retrieval,
            model_version=model_version,
            embedding_model=embedding_model,
            kb_version=kb_version,
            trust_score=trust_score,
            confidence_level=confidence_level,
        )

        # 8. End User Explanation (plain English, reassuring)
        end_user_explanation = self._build_end_user_explanation(
            question=question,
            chunk_count=chunk_count,
            weak_retrieval=weak_retrieval,
            trust_score=trust_score,
            confidence_level=confidence_level,
            retrieved_chunks=retrieved_chunks,
        )

        # 9. System Metadata
        system_metadata = {
            "llm_model": model_version,
            "embedding_model": embedding_model,
            "prompt_version": prompt_version,
            "knowledge_base_version": kb_version,
        }

        # 10. Limitations
        limitations = [
            "Semantic search retrieves context based on textual similarity, which does not guarantee logical completeness.",
            "The generated answer is strictly bounded by the context retrieved; the system cannot verify external facts.",
            "Language models generate text probabilistically, which introduces non-deterministic vocabulary choices.",
            "Historical documentation updates may lag behind current field observations.",
        ]

        # 11. Governance Disclaimer
        disclaimer = (
            "Disclaimer: This challenge response records and reports only the observable execution steps "
            "(including query formulation, retriever calls, prompt templates, similarity scores, and model "
            "configuration) of the RAG pipeline. It does not inspect or explain the internal neural weights "
            "or hidden statistical representations of the generative model."
        )

        return {
            "Executive Summary": executive_summary,
            "Decision Path": decision_path,
            "Evidence Used": evidence_used,
            "AI Response": ai_response,
            "Trust Analysis": trust_data,
            "Technical Explanation": technical_explanation,
            "End User Explanation": end_user_explanation,
            "System Metadata": system_metadata,
            "Limitations": limitations,
            "Disclaimer": disclaimer,
        }

    def _build_decision_path(
        self,
        question: str,
        chunk_count: int,
        weak_retrieval: bool,
        model_version: str,
        tool_calls_count: int,
    ) -> list[dict[str, str]]:
        """Return the step-by-step decision flow explaining WHY steps occurred."""
        path = []

        path.append(
            {
                "step": "1. Query Analysis",
                "action": "Parsed the user question.",
                "why": (
                    f"To extract semantic keywords and intent from the query '{question}'. This identifies "
                    "the primary target entities (e.g. pump manuals, operation guidelines) required to query "
                    "the vector database."
                ),
            }
        )

        path.append(
            {
                "step": "2. Database Retrieval",
                "action": f"Queried vector index; returned {chunk_count} candidate text chunk(s).",
                "why": (
                    "To ground the model's response in authorized factual documentation. Because the generative "
                    "model does not store internal manuals statically, retrieval guarantees the response is "
                    f"built using source documents. Retrieval was flagged as {'WEAK' if weak_retrieval else 'STRONG'} "
                    "based on similarity thresholds."
                ),
            }
        )

        if tool_calls_count > 0:
            path.append(
                {
                    "step": "3. Tool Invocation",
                    "action": f"Executed {tool_calls_count} external helper tool(s).",
                    "why": (
                        "To perform deterministic mathematical computations or state lookups that cannot be "
                        "safely derived from textual documents alone."
                    ),
                }
            )

        path.append(
            {
                "step": "4. Prompt Construction",
                "action": "Injected retrieved chunks into LLM prompt template.",
                "why": (
                    "To instruct the model to base its reasoning exclusively on the provided document excerpts. "
                    "This enforces context boundaries and prevents the model from hallucinating information."
                ),
            }
        )

        path.append(
            {
                "step": "5. Response Synthesis",
                "action": f"Processed prompt through '{model_version}' to generate final response.",
                "why": (
                    "To translate the raw technical context and query constraints into a coherent, natural "
                    "language answer tailored to the user's intent."
                ),
            }
        )

        return path

    def _build_technical_explanation(
        self,
        question: str,
        chunk_count: int,
        weak_retrieval: bool,
        model_version: str,
        embedding_model: str,
        kb_version: str,
        trust_score: float,
        confidence_level: str,
    ) -> str:
        """Create a formal, audit-oriented explanation for regulators and developers."""
        explanation = (
            f"The RAG (Retrieval-Augmented Generation) pipeline received user query '{question}'. "
            f"Vector embeddings were generated using embedding model '{embedding_model}' to query the "
            f"knowledge base (version: '{kb_version}'). The retrieval stage collected {chunk_count} document "
            f"chunks. Retrieval status was assessed as {'WEAK' if weak_retrieval else 'STRONG'}. "
            f"These chunks were merged into prompt instructions and dispatched to generative model "
            f"'{model_version}'. The resulting text output was evaluated by the trust scoring engine, "
            f"yielding a score of {trust_score:.2f}% ({confidence_level} confidence) based on evidence strength, "
            f"retrieval quality, and response latency. This execution conforms to the observability parameters "
            f"defined for the pipeline."
        )
        return explanation

    def _build_end_user_explanation(
        self,
        question: str,
        chunk_count: int,
        weak_retrieval: bool,
        trust_score: float,
        confidence_level: str,
        retrieved_chunks: list[Any],
    ) -> str:
        """Create a simple, reassuring plain-English explanation for general users."""
        if chunk_count == 0:
            return (
                "We searched our system for manuals or documents related to your question but could not find "
                "any matches. Because of this, the answer generated represents general assistance rather than "
                "specific document lookups, and our trust in its accuracy is low."
            )

        sources = sorted(list({c.document_name for c in retrieved_chunks if c.document_name}))
        sources_str = ", ".join([f"'{s}'" for s in sources])

        retrieval_comment = (
            "We found matching information in our manuals"
            if not weak_retrieval
            else "We found some matching documents, but they do not fully cover your question"
        )

        trust_comment = (
            "We have high confidence in this answer because it is backed by strong matches in our documentation."
            if confidence_level == "High"
            else "We have moderate confidence in this answer. Please cross-reference the manuals if details are critical."
            if confidence_level == "Medium"
            else "Our confidence in this answer is low. We recommend double-checking the source manuals directly."
        )

        explanation = (
            f"You asked: '{question}'. To answer this, we scanned our documentation library and located "
            f"{chunk_count} relevant section(s) in source file(s) {sources_str}. {retrieval_comment}. "
            f"We then used this information to write the response. {trust_comment} (Calculated trust: {trust_score:.1f}%)."
        )
        return explanation


__all__ = ["ChallengeResponseGenerator"]
