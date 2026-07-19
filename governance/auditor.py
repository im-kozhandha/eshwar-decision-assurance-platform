"""Decision auditor wrapper for the existing RAG pipeline.

This module acts as the single entry point for AI requests. It wraps the
existing RAG pipeline, collects structured trace data, sends the trace through
lightweight governance processors, and returns the original answer unchanged to
calling UI code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import backend.rag_pipeline as rag_pipeline
from database.sqlite_store import SQLiteGovernanceStore
from governance.pii_redactor import PIIRedactor
from governance.schemas import DecisionSummary, DecisionTrace, TrustAnalysis
from governance.summary_generator import SummaryGenerator
from governance.timeline_builder import TimelineBuilder
from governance.trace_collector import TraceCollector
from governance.trust_engine import TrustEngine
from governance.utils import generate_uuid, get_logger
from utils.config import Settings, get_settings

logger = get_logger(__name__)


class _LegacyDatabaseWriterAdapter:
    """Compatibility adapter that preserves the historical records attribute."""

    def __init__(self, *, store: SQLiteGovernanceStore | None = None) -> None:
        self.store = store
        self.records: list[dict[str, Any]] = []

    def write(
        self,
        *,
        trace: DecisionTrace,
        summary: DecisionSummary | None = None,
        trust_analysis: TrustAnalysis | None = None,
        redacted_payload: dict[str, Any] | None = None,
        rag_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        record = {
            "trace": trace.to_dict(),
            "summary": summary.to_dict() if summary else None,
            "trust_analysis": trust_analysis.to_dict() if trust_analysis else None,
            "redacted_payload": redacted_payload,
            "rag_result": rag_result,
        }
        self.records.append(record)
        return record


@dataclass
class AuditResult:
    """Structured audit outcome for a completed or failed request."""

    trace: DecisionTrace
    summary: DecisionSummary | None = None
    trust_analysis: TrustAnalysis | None = None
    redacted_payload: dict[str, Any] | None = None
    timeline: dict[str, Any] | None = None
    persisted: bool = False
    status: str = "SUCCEEDED"
    error: str | None = None


class DecisionAuditor:
    """Orchestrate governance observability around the RAG pipeline."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        prompt_version: str = "v1",
        knowledge_base_version: str | None = None,
        user_id: str | None = None,
        rag_pipeline_fn: Callable[..., dict[str, Any]] | None = None,
        trace_collector: TraceCollector | None = None,
        pii_redactor: PIIRedactor | None = None,
        trust_engine: TrustEngine | None = None,
        summary_generator: SummaryGenerator | None = None,
        store: SQLiteGovernanceStore | None = None,
        database_writer: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.prompt_version = prompt_version
        self.knowledge_base_version = knowledge_base_version
        self.user_id = user_id
        self._rag_pipeline_fn = rag_pipeline_fn or rag_pipeline.ask
        self.trace_collector = trace_collector
        self.pii_redactor = pii_redactor or PIIRedactor()
        self.trust_engine = trust_engine or TrustEngine()
        self.summary_generator = summary_generator or SummaryGenerator()
        self.timeline_builder = TimelineBuilder()
        legacy_store = getattr(database_writer, "store", None) if database_writer is not None else None
        self.store = store or legacy_store or SQLiteGovernanceStore()
        self.database_writer = _LegacyDatabaseWriterAdapter(store=self.store)
        self.last_trace: DecisionTrace | None = None
        self.last_summary: DecisionSummary | None = None
        self.last_trust_analysis: TrustAnalysis | None = None
        self.last_redacted_payload: dict[str, Any] | None = None
        self.last_error: Exception | None = None
        self.last_audit_result: AuditResult | None = None
        # Tracks session ids that already have a row in the sessions table so
        # that a reused/injected trace_collector across multiple ask() calls
        # never redundantly re-inserts the same session (create_session is
        # also idempotent at the DB level via ON CONFLICT DO NOTHING).
        self._known_session_ids: set[str] = set()

    def _summarize_output(self, payload: Any, *, limit: int = 140) -> str:
        """Return a compact, non-verbose summary suitable for tool-call logging."""
        if payload is None:
            return "none"
        if isinstance(payload, str):
            text = payload.strip().replace("\n", " ")
            return text[:limit] if len(text) > limit else text
        if isinstance(payload, (dict, list)):
            text = str(payload)
            return text[:limit] if len(text) > limit else text
        return str(payload)[:limit]

    def _build_prompt(
        self,
        question: str,
        chat_history: list[tuple[str, str]] | None = None,
        *,
        collector: TraceCollector | None = None,
    ) -> tuple[str, dict[str, Any], list[tuple[Any, float]]]:
        """Build the prompt and metadata while capturing retrieval evidence."""
        retrieval_started_at = perf_counter()
        scored = rag_pipeline.retrieve_scored(question, settings=self.settings)
        retrieval_elapsed_ms = max(0, int((perf_counter() - retrieval_started_at) * 1000))
        weak = rag_pipeline._is_weak_retrieval(scored, self.settings)
        context = rag_pipeline.format_context(scored) if scored and not weak else ""

        if collector is not None:
            collector.log_tool_call(
                tool_name="retriever",
                input_parameters={
                    "question": question,
                    "chat_history_len": len(chat_history or []),
                    "top_k": len(scored),
                },
                output_summary=f"retrieved {len(scored)} chunks; weak={weak}",
                execution_time_ms=retrieval_elapsed_ms,
            )

        prompt_started_at = perf_counter()
        prompt = rag_pipeline.build_prompt(question, context, weak=weak, chat_history=chat_history)
        prompt_elapsed_ms = max(0, int((perf_counter() - prompt_started_at) * 1000))

        if collector is not None:
            collector.log_tool_call(
                tool_name="prompt_builder",
                input_parameters={
                    "weak_retrieval": weak,
                    "context_length": len(context),
                    "chat_history_len": len(chat_history or []),
                },
                output_summary=f"prompt length={len(prompt)}",
                execution_time_ms=prompt_elapsed_ms,
            )

        metadata = {
            "weak_retrieval": weak,
            "chunks_used": len(scored),
            "context_length": len(context),
            "chat_history_len": len(chat_history or []),
            "retrieval_scores": [round(score, 4) for _, score in scored],
        }
        return prompt, metadata, scored

    def _ensure_session(self, collector: TraceCollector) -> None:
        """Create the session row before any other table writes.

        Must run immediately after the TraceCollector is constructed and
        before any self.store.create_* call, since every other governance
        table has a FOREIGN KEY on session_id. Guarded by
        _known_session_ids so a reused/injected collector never causes a
        redundant insert (create_session is additionally idempotent at the
        DB level via ON CONFLICT DO NOTHING).
        """
        if collector.session_id in self._known_session_ids:
            return
        self.store.create_session(
            session_id=collector.session_id,
            user_id=self.user_id,
            model_version=self.settings.gemini_model,
            embedding_model=self.settings.embedding_model,
            prompt_version=self.prompt_version,
            knowledge_base_version=self.knowledge_base_version,
        )
        self._known_session_ids.add(collector.session_id)

    def _persist_trust_score(self, *, session_id: str, trust_analysis: TrustAnalysis) -> None:
        """Persist the trust analysis into the existing trust_scores table.

        sqlite_store.py exposes no create_trust_score() helper and must not
        be modified, so this writes through the store's own connection
        directly, following the same INSERT + commit pattern the store's
        other create_* methods use. Table columns are
        (session_id, score, confidence, explanation, created_at).
        """
        trust_dict = trust_analysis.to_dict() if hasattr(trust_analysis, "to_dict") else {}
        
        # Robust confidence extraction with fallbacks
        confidence = None
        if isinstance(trust_dict, dict):
            confidence = (
                trust_dict.get("confidence") or 
                trust_dict.get("confidence_level") or 
                getattr(trust_analysis, "confidence_level", None)
            )
        
        # Robust explanation extraction with fallbacks
        explanation = ""
        if isinstance(trust_dict, dict):
            explanation = (
                trust_dict.get("explanation") or 
                trust_dict.get("reasoning") or 
                ""
            )
        
        now = self.store._now()
        self.store.conn.execute(
            """
            INSERT INTO trust_scores (session_id, score, confidence, explanation, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, trust_analysis.final_trust_score, confidence, explanation, now),
        )
        self.store.conn.commit()

    def _persist_artifacts(
        self,
        *,
        trace: DecisionTrace,
        summary: DecisionSummary | None,
        trust_analysis: TrustAnalysis | None,
        redacted_payload: dict[str, Any] | None,
        rag_result: dict[str, Any] | None,
        timeline: dict[str, Any] | None,
        status: str,
    ) -> None:
        """Persist the audit payload through the injected SQLite store."""
        session_id = getattr(trace.session, "session_id", None) or "default-session"
        self.store.create_message(session_id=session_id, role="user", content=trace.prompt or "")
        self.store.create_message(session_id=session_id, role="assistant", content=trace.response or "")
        self.store.create_trace(
            session_id=session_id,
            prompt=trace.prompt or "",
            response=trace.response or "",
            trace_data={
                "summary": summary.to_dict() if summary else None,
                "trust_analysis": trust_analysis.to_dict() if trust_analysis else None,
                "redacted_payload": redacted_payload,
                "rag_result": rag_result,
                "timeline": timeline,
                "status": status,
            },
        )

    def ask(
        self,
        question: str,
        chat_history: list[tuple[str, str]] | None = None,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute the wrapped RAG request and return the original answer payload."""
        collector = self.trace_collector or TraceCollector(
            session_id=session_id or generate_uuid(),
            user_id=self.user_id,
            model_version=self.settings.gemini_model,
            embedding_model=self.settings.embedding_model,
            prompt_version=self.prompt_version,
            knowledge_base_version=self.knowledge_base_version,
        )

        # FIX: create the session row immediately after the TraceCollector
        # exists and before any other database write (create_retrieval,
        # create_tool_call, create_message, create_trace, and the
        # trust_scores insert all have a FOREIGN KEY on session_id).
        self._ensure_session(collector)

        started_at = perf_counter()
        latency_ms = 0
        trace: DecisionTrace | None = None
        rag_result: dict[str, Any] | None = None
        summary: DecisionSummary | None = None
        trust_analysis: TrustAnalysis | None = None
        redacted_payload: dict[str, Any] | None = None
        timeline: dict[str, Any] | None = None
        status = "SUCCEEDED"

        try:
            collector.start_trace(question=question)
            collector.log_input(question=question, metadata={"chat_history_len": len(chat_history or [])})

            prompt, prompt_metadata, scored = self._build_prompt(question, chat_history=chat_history, collector=collector)
            collector.log_prompt(prompt=prompt, metadata=prompt_metadata)

            rag_started_at = perf_counter()
            rag_result = self._rag_pipeline_fn(question, chat_history=chat_history, settings=self.settings)
            rag_elapsed_ms = max(0, int((perf_counter() - rag_started_at) * 1000))
            collector.log_tool_call(
                tool_name="gemini",
                input_parameters={"question": question, "chat_history_len": len(chat_history or [])},
                output_summary=self._summarize_output(rag_result.get("answer", "")),
                execution_time_ms=rag_elapsed_ms,
            )

            for index, (document, score) in enumerate(scored, start=1):
                collector.log_retrieval(
                    document_name=str(document.metadata.get("source", "unknown")),
                    chunk_text=document.page_content[:500],
                    similarity_score=float(score),
                    retrieval_rank=index,
                )

                self.store.create_retrieval(
                    session_id=collector.session_id,
                    document_name=str(document.metadata.get("source", "unknown")),
                    chunk_text=document.page_content[:500],
                    similarity_score=float(score),
                    retrieval_rank=index,
                )
            latency_ms = max(0, int((perf_counter() - started_at) * 1000))
            collector.log_llm_response(
                response=rag_result.get("answer", ""),
                latency=latency_ms / 1000,
                total_tokens=None,
                metadata={
                    "sources": rag_result.get("sources", []),
                    "retrieval_weak": rag_result.get("retrieval_weak", False),
                    "chunks_used": rag_result.get("chunks_used", 0),
                },
            )
            collector.log_output(
                response=rag_result.get("answer", ""),
                metadata={
                    "sources": rag_result.get("sources", []),
                    "retrieval_weak": rag_result.get("retrieval_weak", False),
                    "chunks_used": rag_result.get("chunks_used", 0),
                },
            )

        except Exception as exc:  # pragma: no cover - defensive path
            self.last_error = exc
            status = "FAILED"
            logger.exception("DecisionAuditor request failed: %s", exc)
            if collector is not None:
                try:
                    collector.log_output(response="", metadata={"error": str(exc), "status": status})
                except Exception as finish_exc:  # pragma: no cover - defensive path
                    logger.exception("DecisionAuditor failed while recording failure trace: %s", finish_exc)
            raise

        # Governance pipeline - all tool calls are logged to collector
        redaction_started_at = perf_counter()
        redacted_payload = self.pii_redactor.process(
            {
                "session_id": collector.session_id,
                "question": question,
                "response": rag_result.get("answer", "") if rag_result else "",
                "prompt": prompt,
            }
        )
        redaction_elapsed_ms = max(0, int((perf_counter() - redaction_started_at) * 1000))
        collector.log_tool_call(
            tool_name="pii_redactor",
            input_parameters={"session_id": collector.session_id},
            output_summary=f"redacted payload size={len(str(redacted_payload))}",
            execution_time_ms=redaction_elapsed_ms,
        )

        # Get current trace using public API
        current_trace = collector.trace

        # Create a temporary trace for trust evaluation
        temp_trace = DecisionTrace(
            session=current_trace.session,
            prompt=prompt,
            response=rag_result.get("answer", "") if rag_result else "",
            latency=latency_ms / 1000,
            total_tokens=None,
            tool_calls=current_trace.tool_calls.copy(),
            retrieved_chunks=current_trace.retrieved_chunks.copy(),
            reasoning_metadata={
                "sources": rag_result.get("sources", []) if rag_result else [],
                "retrieval_weak": rag_result.get("retrieval_weak", False) if rag_result else False,
                "chunks_used": rag_result.get("chunks_used", 0) if rag_result else 0,
                "status": status,
            },
        )

        trust_started_at = perf_counter()
        trust_analysis = self.trust_engine.evaluate(temp_trace, rag_result=rag_result, latency_ms=latency_ms)
        trust_elapsed_ms = max(0, int((perf_counter() - trust_started_at) * 1000))
        collector.log_tool_call(
            tool_name="trust_engine",
            input_parameters={"latency_ms": latency_ms},
            output_summary=f"score={trust_analysis.final_trust_score}",
            execution_time_ms=trust_elapsed_ms,
        )

        # FIX: persist the trust analysis into the existing trust_scores
        # table via the existing store, right after evaluation.
        self._persist_trust_score(session_id=collector.session_id, trust_analysis=trust_analysis)

        summary_started_at = perf_counter()
        summary = self.summary_generator.generate(temp_trace, rag_result=rag_result, trust_analysis=trust_analysis)
        summary_elapsed_ms = max(0, int((perf_counter() - summary_started_at) * 1000))
        collector.log_tool_call(
            tool_name="summary_generator",
            input_parameters={"session_id": collector.session_id},
            output_summary=self._summarize_output(summary.summary),
            execution_time_ms=summary_elapsed_ms,
        )

        timeline_started_at = perf_counter()
        timeline = self.timeline_builder.build(temp_trace)
        timeline_elapsed_ms = max(0, int((perf_counter() - timeline_started_at) * 1000))
        collector.log_tool_call(
            tool_name="timeline_builder",
            input_parameters={"session_id": collector.session_id},
            output_summary=f"steps={len(timeline.get('timeline', []))}",
            execution_time_ms=timeline_elapsed_ms,
        )

        # Now finalize the trace with all tool calls included
        trace = collector.finish_trace(
            response=rag_result.get("answer", "") if rag_result else "",
            latency=latency_ms / 1000,
            total_tokens=None,
            metadata={
                "sources": rag_result.get("sources", []) if rag_result else [],
                "retrieval_weak": rag_result.get("retrieval_weak", False) if rag_result else False,
                "chunks_used": rag_result.get("chunks_used", 0) if rag_result else 0,
                "status": status,
            },
        )

        # Persist tool calls after the DecisionTrace has been finalized
        for tool_call in trace.tool_calls:
            self.store.create_tool_call(
                session_id=trace.session.session_id,
                tool_name=tool_call.tool_name,
                input_payload=tool_call.input_parameters,
                output_payload=tool_call.output_summary,
            )

        # Database persistence
        persist_started_at = perf_counter()
        if rag_result:
            rag_result["latency_ms"] = latency_ms

        self._persist_artifacts(
            trace=trace,
            summary=summary,
            trust_analysis=trust_analysis,
            redacted_payload=redacted_payload,
            rag_result=rag_result,
            timeline=timeline,
            status=status,
        )
        persist_elapsed_ms = max(0, int((perf_counter() - persist_started_at) * 1000))
        collector.log_tool_call(
            tool_name="database",
            input_parameters={"session_id": trace.session.session_id},
            output_summary=f"persisted session {trace.session.session_id}",
            execution_time_ms=persist_elapsed_ms,
        )
        
        # Re-finalize trace to include database tool call
        trace = collector.finish_trace(
            response=rag_result.get("answer", "") if rag_result else "",
            latency=latency_ms / 1000,
            total_tokens=None,
            metadata={
                "sources": rag_result.get("sources", []) if rag_result else [],
                "retrieval_weak": rag_result.get("retrieval_weak", False) if rag_result else False,
                "chunks_used": rag_result.get("chunks_used", 0) if rag_result else 0,
                "status": status,
            },
        )

        self.database_writer.write(
            trace=trace,
            summary=summary,
            trust_analysis=trust_analysis,
            redacted_payload=redacted_payload,
            rag_result=rag_result,
        )

        self.last_trace = trace
        self.last_summary = summary
        self.last_trust_analysis = trust_analysis
        self.last_redacted_payload = redacted_payload
        self.last_audit_result = AuditResult(
            trace=trace,
            summary=summary,
            trust_analysis=trust_analysis,
            redacted_payload=redacted_payload,
            timeline=timeline,
            persisted=True,
            status=status,
        )
        return rag_result


__all__ = ["AuditResult", "DecisionAuditor"]