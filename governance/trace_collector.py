"""Reusable trace collector for governance and decision auditing workflows.

This module is intentionally independent from Streamlit and persistence layers.
It collects runtime observations for a single request and returns a structured
DecisionTrace object at the end of the workflow.
"""

from __future__ import annotations

from datetime import datetime, timezone
from time import perf_counter
from typing import Any

from governance.schemas import DecisionTrace, RetrievedChunk, Session, ToolCall
from governance.utils import current_utc_timestamp, generate_uuid


class TraceCollector:
    """Collect runtime trace information for a single decision workflow."""

    def __init__(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        model_version: str = "unknown",
        embedding_model: str = "unknown",
        prompt_version: str = "unknown",
        knowledge_base_version: str | None = None,
    ) -> None:
        self.session_id = session_id or generate_uuid()
        self.user_id = user_id
        self.model_version = model_version
        self.embedding_model = embedding_model
        self.prompt_version = prompt_version
        self.knowledge_base_version = knowledge_base_version
        self._trace: DecisionTrace | None = None
        self._started_at: float | None = None
        self._completed_at: float | None = None

    def start_trace(self, *, question: str | None = None) -> DecisionTrace:
        """Start a fresh trace and initialize the session context."""
        self._started_at = perf_counter()
        self._completed_at = None
        session = Session(
            session_id=self.session_id,
            user_id=self.user_id,
            timestamp=current_utc_timestamp(),
            model_version=self.model_version,
            embedding_model=self.embedding_model,
            prompt_version=self.prompt_version,
        )
        self._trace = DecisionTrace(session=session)
        if question is not None:
            self.log_input(question=question)
        return self._trace

    def log_input(self, *, question: str, metadata: dict[str, Any] | None = None) -> None:
        """Record the incoming user question and optional request metadata."""
        if self._trace is None:
            self.start_trace(question=question)
        assert self._trace is not None
        self._trace.session.user_id = self.user_id  # type: ignore[attr-defined]
        self._trace.reasoning_metadata.update(
            {
                "input_question": question,
                "input_metadata": metadata or {},
            }
        )

    def log_tool_call(
        self,
        *,
        tool_name: str,
        input_parameters: dict[str, Any] | None = None,
        output_summary: str = "",
        execution_time_ms: int | None = None,
    ) -> None:
        """Record a tool invocation and its outcome."""
        if self._trace is None:
            raise RuntimeError("Trace has not been started. Call start_trace() first.")

        self._trace.tool_calls.append(
            ToolCall(
                tool_name=tool_name,
                input_parameters=input_parameters or {},
                output_summary=output_summary,
                execution_time_ms=execution_time_ms,
            )
        )

    def log_retrieval(
        self,
        *,
        document_name: str,
        chunk_text: str,
        similarity_score: float,
        retrieval_rank: int,
    ) -> None:
        """Record a retrieved chunk with its similarity score and rank."""
        if self._trace is None:
            raise RuntimeError("Trace has not been started. Call start_trace() first.")

        self._trace.retrieved_chunks.append(
            RetrievedChunk(
                document_name=document_name,
                chunk_text=chunk_text,
                similarity_score=similarity_score,
                retrieval_rank=retrieval_rank,
            )
        )

    def log_prompt(self, *, prompt: str, metadata: dict[str, Any] | None = None) -> None:
        """Record the prompt text and any prompt-specific metadata."""
        if self._trace is None:
            raise RuntimeError("Trace has not been started. Call start_trace() first.")

        self._trace.prompt = prompt
        if metadata:
            self._trace.reasoning_metadata.update({"prompt_metadata": metadata})

    def log_llm_response(
        self,
        *,
        response: str,
        latency: float | None = None,
        total_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Record the LLM response and any attached generation metadata."""
        if self._trace is None:
            raise RuntimeError("Trace has not been started. Call start_trace() first.")

        self._trace.response = response
        self._trace.latency = latency
        self._trace.total_tokens = total_tokens
        if metadata:
            self._trace.reasoning_metadata.update({"llm_metadata": metadata})

    def log_output(self, *, response: str | None = None, metadata: dict[str, Any] | None = None) -> None:
        """Record the final output and any post-processing metadata."""
        if self._trace is None:
            raise RuntimeError("Trace has not been started. Call start_trace() first.")

        if response is not None:
            self._trace.response = response
        if metadata:
            self._trace.reasoning_metadata.update({"output_metadata": metadata})

    @property
    def trace(self) -> DecisionTrace:
        """Read-only access to the current DecisionTrace."""
        if self._trace is None:
            raise RuntimeError("Trace has not been started.")
        return self._trace

    def finish_trace(
        self,
        *,
        response: str | None = None,
        latency: float | None = None,
        total_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DecisionTrace:
        """Finalize the trace and return the structured DecisionTrace object."""
        if self._trace is None:
            self.start_trace()
        assert self._trace is not None

        self._completed_at = perf_counter()
        if response is not None:
            self._trace.response = response
        if latency is not None:
            self._trace.latency = latency
        elif self._started_at is not None and self._completed_at is not None:
            self._trace.latency = self._completed_at - self._started_at
        if total_tokens is not None:
            self._trace.total_tokens = total_tokens
        if metadata:
            self._trace.reasoning_metadata.update({"final_metadata": metadata})

        self._trace.reasoning_metadata.update(
            {
                "knowledge_base_version": self.knowledge_base_version,
                "session_id": self.session_id,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        return self._trace


__all__ = ["TraceCollector"]
