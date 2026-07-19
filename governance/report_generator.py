"""Generate complete governance reports for the Decision Assurance Platform.

This module compiles RAG decision traces, summaries, trust scores, timeline steps,
knowledge gaps, and drift events into a standardized JSON-serializable report.
It also supports exporting reports to a premium Markdown format and provides
a structured stub for future PDF generation.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from governance.schemas import (
    AuditReport,
    DecisionSummary,
    DecisionTrace,
    DriftEvent,
    KnowledgeGap,
    Session,
    TrustAnalysis,
)
from governance.utils import current_utc_timestamp, get_logger

logger = get_logger(__name__)


class ReportGenerator:
    """Compile and format comprehensive governance reports for RAG decisions."""

    def __init__(self) -> None:
        pass

    def generate(
        self,
        trace: DecisionTrace | None,
        summary: DecisionSummary | None = None,
        trust_analysis: TrustAnalysis | None = None,
        timeline: dict[str, Any] | list[dict[str, Any]] | None = None,
        knowledge_gaps: list[KnowledgeGap] | None = None,
        drift_events: list[DriftEvent] | None = None,
        additional_recommendations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate a complete JSON-serializable governance report.

        This method validates and builds the report using the Pydantic AuditReport schema
        before converting the data to a serialized dictionary structure with additional
        sections (Executive Summary, Retrieval Statistics, and System Metadata).
        """
        # Fallback values for None inputs to ensure robust operation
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
        resolved_gaps = knowledge_gaps or []
        resolved_drift = drift_events or []

        # 1. Generate automatic recommendations
        auto_recs = self._generate_auto_recommendations(
            trace=resolved_trace,
            trust_analysis=resolved_trust,
            knowledge_gaps=resolved_gaps,
            drift_events=resolved_drift,
        )

        # Combine and de-duplicate recommendations
        combined_recs = []
        if auto_recs:
            combined_recs.extend(auto_recs)
        if additional_recommendations:
            combined_recs.extend(additional_recommendations)

        final_recommendations = []
        seen_recs = set()
        for rec in combined_recs:
            rec_clean = rec.strip()
            if rec_clean and rec_clean not in seen_recs:
                seen_recs.add(rec_clean)
                final_recommendations.append(rec_clean)

        # 2. Build report using the existing AuditReport Pydantic schema
        generated_at = current_utc_timestamp()
        session_id = resolved_trace.session.session_id

        audit_report = AuditReport(
            report_id=f"rep-{session_id}",
            generated_at=generated_at,
            session_id=session_id,
            decision_trace=resolved_trace,
            decision_summary=resolved_summary,
            trust_analysis=resolved_trust,
            knowledge_gaps=resolved_gaps,
            drift_events=resolved_drift,
            recommendations=final_recommendations,
        )

        # Convert to dictionary representation (excluding None fields)
        report_dict = audit_report.to_dict()

        # 3. Extract Timeline Steps
        timeline_steps = []
        if timeline is not None:
            if isinstance(timeline, dict):
                timeline_steps = timeline.get("timeline", [])
            elif isinstance(timeline, list):
                timeline_steps = timeline
        elif resolved_trace.reasoning_metadata:
            # Fallback check for any timeline-like data in reasoning_metadata
            timeline_steps = resolved_trace.reasoning_metadata.get("timeline", [])

        # 4. Calculate Retrieval Statistics
        retrieved_chunks = resolved_trace.retrieved_chunks or []
        chunk_count = len(retrieved_chunks)
        scores = [c.similarity_score for c in retrieved_chunks]
        avg_score = sum(scores) / chunk_count if chunk_count > 0 else 0.0
        max_score = max(scores) if chunk_count > 0 else 0.0
        unique_docs = len({c.document_name for c in retrieved_chunks if c.document_name})
        trace_latency = resolved_trace.latency or 0.0

        retrieval_stats = {
            "retrieved_chunks": chunk_count,
            "average_similarity": round(avg_score, 4),
            "highest_similarity": round(max_score, 4),
            "unique_documents": unique_docs,
            "latency": round(trace_latency, 3),
        }

        # 5. Extract System Metadata
        metadata = resolved_trace.reasoning_metadata or {}
        top_k = metadata.get("top_k") or metadata.get("chunks_used") or chunk_count
        system_metadata = {
            "gemini_model": resolved_trace.session.model_version,
            "embedding_model": resolved_trace.session.embedding_model,
            "prompt_version": resolved_trace.session.prompt_version,
            "knowledge_base_version": metadata.get("knowledge_base_version") or "unknown",
            "top_k": top_k,
        }

        # 6. Extract Executive Summary
        weak_retrieval = metadata.get("weak_retrieval", False)
        executive_summary = {
            "trust_score": resolved_trust.final_trust_score or 0.0,
            "confidence": resolved_trust.confidence_level or "Low",
            "weak_retrieval": weak_retrieval,
            "knowledge_gap_count": len(resolved_gaps),
            "drift_count": len(resolved_drift),
            "generation_timestamp": generated_at.isoformat(),
        }

        # 7. Compile Final Output Dictionary with exact requested keys
        return {
            "Session": report_dict.get("decision_trace", {}).get("session", {}),
            "Question": metadata.get("input_question") or resolved_trace.prompt or "",
            "Timeline": timeline_steps,
            "Retrieved Documents": report_dict.get("decision_trace", {}).get("retrieved_chunks", []),
            "Trust": report_dict.get("trust_analysis", {}),
            "Summary": report_dict.get("decision_summary", {}),
            "Knowledge Gaps": report_dict.get("knowledge_gaps", []),
            "Drift": report_dict.get("drift_events", []),
            "Recommendations": final_recommendations,
            "Executive Summary": executive_summary,
            "Retrieval Statistics": retrieval_stats,
            "System Metadata": system_metadata,
        }

    def _generate_auto_recommendations(
        self,
        trace: DecisionTrace,
        trust_analysis: TrustAnalysis,
        knowledge_gaps: list[KnowledgeGap],
        drift_events: list[DriftEvent],
    ) -> list[str]:
        """Generate automatic recommendations based on metrics and evaluation signals."""
        recs = []

        # Trust score checks
        trust_score = trust_analysis.final_trust_score or 0.0
        if trust_score < 50.0:
            recs.append(
                f"CRITICAL: Final trust score is critically low ({trust_score:.2f}%). "
                "This response must not be presented to users without immediate expert human review."
            )
        elif trust_score < 75.0:
            recs.append(
                f"Warning: Final trust score is moderate ({trust_score:.2f}%). "
                "We recommend human auditing of the sources and response accuracy."
            )

        # Weak retrieval check
        metadata = trace.reasoning_metadata or {}
        if metadata.get("weak_retrieval", False):
            recs.append(
                "Retrieval is flagged as weak. The knowledge base may lack coverage for this query. "
                "Consider expanding documentation or adding relevant source files."
            )

        # Latency check
        latency = trace.latency or 0.0
        if latency > 3.0:
            recs.append(
                f"High decision latency detected ({latency:.2f} seconds). "
                "Consider optimizing context size, reducing prompt complexity, or reviewing network performance."
            )

        # Knowledge Gaps recommendations
        for gap in knowledge_gaps:
            if gap.recommendations:
                for gr in gap.recommendations:
                    recs.append(f"Knowledge Gap Recommendation: {gr}")
            else:
                recs.append(f"Address identified knowledge gap: {gap.title} - {gap.description}")

        # Drift events recommendations
        for event in drift_events:
            recs.append(
                f"Drift Alert: A {event.event_type} drift event of {event.severity} severity was detected. "
                f"Details: {event.summary}. Consider retraining or re-indexing components: "
                f"{', '.join(event.affected_components)}."
            )

        return recs

    def generate_markdown(self, report: dict[str, Any] | AuditReport) -> str:
        """Render the governance report into a premium formatted Markdown document.

        Accepts either the generated report dictionary or an AuditReport Pydantic instance.
        """
        # If passed an AuditReport, convert it to the expected dictionary first
        if isinstance(report, AuditReport):
            report_dict = self.generate(
                trace=report.decision_trace,
                summary=report.decision_summary,
                trust_analysis=report.trust_analysis,
                timeline=None,
                knowledge_gaps=report.knowledge_gaps,
                drift_events=report.drift_events,
                additional_recommendations=report.recommendations,
            )
        else:
            report_dict = report

        # Extract data sections
        exec_sum = report_dict.get("Executive Summary", {})
        sys_meta = report_dict.get("System Metadata", {})
        ret_stats = report_dict.get("Retrieval Statistics", {})
        session = report_dict.get("Session", {})
        question = report_dict.get("Question", "")
        summary = report_dict.get("Summary", {})
        trust = report_dict.get("Trust", {})
        timeline_steps = report_dict.get("Timeline", [])
        retrieved_docs = report_dict.get("Retrieved Documents", [])
        gaps = report_dict.get("Knowledge Gaps", [])
        drift = report_dict.get("Drift", [])
        recommendations = report_dict.get("Recommendations", [])

        md = []
        md.append("# Decision Assurance Platform — Governance Report")
        md.append(f"**Generated At:** {exec_sum.get('generation_timestamp', 'N/A')}")
        md.append(f"**Session ID:** `{session.get('session_id', 'N/A')}`")
        md.append("")

        # 1. Executive Summary
        md.append("## Executive Summary")
        trust_score = exec_sum.get("trust_score", 0.0)
        confidence = exec_sum.get("confidence", "Unknown")

        if trust_score < 50.0:
            md.append("> [!CAUTION]")
            md.append(f"> **Critically Low Trust Score: {trust_score:.2f}% ({confidence} Confidence)**")
            md.append("> This decision trace has failed trust checks. Do NOT expose this response to end-users without manual review.")
        elif trust_score < 75.0:
            md.append("> [!WARNING]")
            md.append(f"> **Moderate Trust Score: {trust_score:.2f}% ({confidence} Confidence)**")
            md.append("> Potential retrieval quality or response coherence issues. Audit recommended.")
        else:
            md.append("> [!NOTE]")
            md.append(f"> **High Trust Score: {trust_score:.2f}% ({confidence} Confidence)**")
            md.append("> The decision trace successfully met all governance requirements.")
        md.append("")

        md.append("| Metric | Value |")
        md.append("| :--- | :--- |")
        md.append(f"| **Trust Score** | {trust_score:.2f}% ({confidence}) |")
        md.append(f"| **Weak Retrieval** | {'⚠️ Yes' if exec_sum.get('weak_retrieval') else '✅ No'} |")
        md.append(f"| **Knowledge Gaps Found** | {exec_sum.get('knowledge_gap_count', 0)} |")
        md.append(f"| **Drift Events Detected** | {exec_sum.get('drift_count', 0)} |")
        md.append(f"| **Decision Latency** | {ret_stats.get('latency', 0.0):.2f}s |")
        md.append("")

        # 2. System Config & Performance
        md.append("### System Config & Performance")
        md.append("| Parameter | Value | Metric | Value |")
        md.append("| :--- | :--- | :--- | :--- |")
        md.append(f"| **Gemini Model** | `{sys_meta.get('gemini_model', 'N/A')}` | **Retrieved Chunks** | {ret_stats.get('retrieved_chunks', 0)} |")
        md.append(f"| **Embedding Model** | `{sys_meta.get('embedding_model', 'N/A')}` | **Avg Similarity** | {ret_stats.get('average_similarity', 0.0):.4f} |")
        md.append(f"| **Prompt Version** | `{sys_meta.get('prompt_version', 'N/A')}` | **Max Similarity** | {ret_stats.get('highest_similarity', 0.0):.4f} |")
        md.append(f"| **Knowledge Base** | `{sys_meta.get('knowledge_base_version', 'N/A')}` | **Unique Source Docs** | {ret_stats.get('unique_documents', 0)} |")
        md.append("")

        # 3. Decision Summary
        md.append("## Decision Summary")
        md.append(f"**Query:** *{question}*")
        md.append("")
        md.append("**Outcome / Response:**")
        md.append(f"> {summary.get('summary', 'No summary available.')}")
        if summary.get("explanation"):
            md.append("")
            md.append("**Detailed Explanation:**")
            md.append(summary.get("explanation"))
        md.append("")

        # 4. Decision Timeline
        md.append("## Decision Timeline")
        if not timeline_steps:
            md.append("*No timeline steps recorded.*")
        else:
            for step in timeline_steps:
                duration = f"({step.get('duration_ms', 0)}ms)" if step.get('duration_ms') else ""
                md.append(f"- **{step.get('step_name', 'Step')}** {duration} — *{step.get('timestamp', 'N/A')}*")
                step_meta = step.get('metadata')
                if step_meta:
                    md.append(f"  - `metadata`: {step_meta}")
        md.append("")

        # 5. Retrieved Evidence Chunks
        md.append("## Retrieved Evidence Chunks")
        if not retrieved_docs:
            md.append("*No evidence was retrieved for this request.*")
        else:
            md.append("| Rank | Source Document | Similarity Score | Snippet |")
            md.append("| :---: | :--- | :---: | :--- |")
            for doc in retrieved_docs:
                snippet = doc.get('chunk_text', '').replace('\n', ' ')
                if len(snippet) > 80:
                    snippet = snippet[:77] + "..."
                md.append(f"| {doc.get('retrieval_rank', '-')} | {doc.get('document_name', 'N/A')} | {doc.get('similarity_score', 0.0):.4f} | {snippet} |")
        md.append("")

        # 6. Trust Breakdown & Evaluator Reasoning
        md.append("## Trust Breakdown & Evaluator Reasoning")
        if trust.get("reasoning"):
            md.append(f"**Reasoning:** `{trust.get('reasoning')}`")
            md.append("")
        breakdown = trust.get("breakdown")
        if breakdown:
            md.append("| Component | Value |")
            md.append("| :--- | :--- |")
            for key, val in breakdown.items():
                title_key = key.replace('_', ' ').title()
                md.append(f"| {title_key} | {val} |")
            md.append("")

        # 7. Detected Knowledge Gaps
        md.append("## Detected Knowledge Gaps")
        if not gaps:
            md.append("✅ *No knowledge gaps detected.*")
        else:
            for gap in gaps:
                severity_str = f"[{gap.get('severity', 'medium').upper()}]"
                md.append(f"### {severity_str} {gap.get('title', 'Knowledge Gap')}")
                md.append(f"{gap.get('description', 'No description provided.')}")
                evidence = gap.get("evidence", [])
                if evidence:
                    md.append("- **Evidence:**")
                    for ev in evidence:
                        md.append(f"  - *{ev}*")
                gap_recs = gap.get("recommendations", [])
                if gap_recs:
                    md.append("- **Recommendations:**")
                    for gr in gap_recs:
                        md.append(f"  - {gr}")
                md.append("")

        # 8. Drift Events
        md.append("## Drift Events")
        if not drift:
            md.append("✅ *No behavioral or semantic drift detected.*")
        else:
            for event in drift:
                severity_str = f"[{event.get('severity', 'medium').upper()}]"
                md.append(f"### {severity_str} {event.get('event_type', 'drift_event').replace('_', ' ').title()}")
                md.append(f"**Summary:** {event.get('summary', 'No summary available.')}")
                if event.get("details"):
                    md.append(f"- **Details:** `{event.get('details')}`")
                affected = event.get("affected_components", [])
                if affected:
                    md.append(f"- **Affected Components:** {', '.join(affected)}")
                md.append("")

        # 9. Actionable Recommendations
        md.append("## Actionable Recommendations")
        if not recommendations:
            md.append("*No recommendations generated.*")
        else:
            for rec in recommendations:
                md.append(f"- {rec}")
        md.append("")

        return "\n".join(md)

    def generate_pdf(self, report_data: dict[str, Any] | AuditReport, output_path: str | Path) -> bytes:
        """Stub for future PDF generation.

        This method is designed to compile the report into a PDF document.
        To implement this in the future:
        1. Install a PDF generation library such as ReportLab (`pip install reportlab`) or WeasyPrint (`pip install weasyprint`).
        2. Format the structured report data into HTML/CSS or ReportLab Flowables.
        3. Compile and write the PDF bytes to the target `output_path`.

        Parameters
        ----------
        report_data : dict[str, Any] or AuditReport
            The report data to compile.
        output_path : str or Path
            The file system path to save the generated PDF.

        Returns
        -------
        bytes
            The raw PDF bytes.

        Raises
        ------
        NotImplementedError
            This method is currently a stub for future integration.
        """
        raise NotImplementedError(
            "PDF generation is not yet implemented. "
            "Please use generate_markdown() or export the JSON payload."
        )


__all__ = ["ReportGenerator"]
