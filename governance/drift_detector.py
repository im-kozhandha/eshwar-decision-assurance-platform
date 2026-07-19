"""Detect drift in RAG retrieval and user interest patterns.

The detector compares recent interactions with a historical baseline to identify
potential topic drift, retrieval drift, and knowledge drift. It returns
DriftEvent objects and a dashboard-ready summary dictionary.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from governance.schemas import DriftEvent


class DriftDetector:
    """Detect drift in user topics and retrieval behavior for RAG systems."""

    def __init__(
        self,
        *,
        weak_similarity_threshold: float = 0.5,
        recent_window: int = 5,
        min_retrieval_drop: float = 0.15,
    ) -> None:
        self.weak_similarity_threshold = weak_similarity_threshold
        self.recent_window = recent_window
        self.min_retrieval_drop = min_retrieval_drop

    def detect_drift(
        self,
        historical_questions: Sequence[str],
        recent_questions: Sequence[str],
        historical_scores: Sequence[float] | None = None,
        recent_scores: Sequence[float] | None = None,
        historical_topics: Sequence[str] | None = None,
        recent_topics: Sequence[str] | None = None,
    ) -> tuple[list[DriftEvent], dict[str, Any]]:
        """Return drift events and dashboard-ready statistics."""
        if not historical_questions and not recent_questions:
            return [], self._empty_stats()

        hist_scores = list(historical_scores or [])
        recent_scores = list(recent_scores or [])
        hist_topics = list(historical_topics or [])
        recent_topics = list(recent_topics or [])

        if not hist_scores:
            hist_scores = [self.weak_similarity_threshold] * max(1, len(historical_questions))
        if not recent_scores:
            recent_scores = [self.weak_similarity_threshold] * max(1, len(recent_questions))
        if not hist_topics:
            hist_topics = [self._topic_from_question(question) for question in historical_questions]
        if not recent_topics:
            recent_topics = [self._topic_from_question(question) for question in recent_questions]

        historical_avg = self._mean(hist_scores[: len(historical_questions)])
        recent_avg = self._mean(recent_scores[: len(recent_questions)])
        score_drop = historical_avg - recent_avg

        topic_drift = self._detect_topic_drift(hist_topics, recent_topics)
        retrieval_drift = self._detect_retrieval_drift(score_drop)
        knowledge_drift = self._detect_knowledge_drift(historical_questions, recent_questions, hist_scores, recent_scores)

        events: list[DriftEvent] = []
        if topic_drift:
            events.append(
                DriftEvent(
                    event_type="topic_drift",
                    summary=topic_drift["summary"],
                    severity=topic_drift["severity"],
                    details=topic_drift["details"],
                    affected_components=["user_interests", "query_topics"],
                )
            )
        if retrieval_drift:
            events.append(
                DriftEvent(
                    event_type="retrieval_drift",
                    summary=retrieval_drift["summary"],
                    severity=retrieval_drift["severity"],
                    details=retrieval_drift["details"],
                    affected_components=["retriever", "similarity_scores"],
                )
            )
        if knowledge_drift:
            events.append(
                DriftEvent(
                    event_type="knowledge_drift",
                    summary=knowledge_drift["summary"],
                    severity=knowledge_drift["severity"],
                    details=knowledge_drift["details"],
                    affected_components=["knowledge_base", "retrieval_quality"],
                )
            )

        stats = {
            "historical_average_similarity": round(historical_avg, 3),
            "recent_average_similarity": round(recent_avg, 3),
            "similarity_drop": round(score_drop, 3),
            "topic_drift_detected": bool(topic_drift),
            "retrieval_drift_detected": bool(retrieval_drift),
            "knowledge_drift_detected": bool(knowledge_drift),
            "drift_event_count": len(events),
            "top_recent_topics": Counter(recent_topics).most_common(5),
        }
        return events, stats

    def _detect_topic_drift(self, historical_topics: Sequence[str], recent_topics: Sequence[str]) -> dict[str, Any] | None:
        if not historical_topics or not recent_topics:
            return None
        historical_counter = Counter(historical_topics)
        recent_counter = Counter(recent_topics)
        if not recent_counter:
            return None
        top_recent = recent_counter.most_common(1)[0]
        top_historical = historical_counter.most_common(1)[0] if historical_counter else ("unknown", 0)
        if top_recent[0] != top_historical[0]:
            return {
                "summary": f"User interest shifted from {top_historical[0]} to {top_recent[0]}",
                "severity": "medium",
                "details": {"historical_top_topic": top_historical[0], "recent_top_topic": top_recent[0]},
            }
        return None

    def _detect_retrieval_drift(self, score_drop: float) -> dict[str, Any] | None:
        if score_drop >= self.min_retrieval_drop:
            return {
                "summary": f"Similarity scores dropped by {score_drop:.2f}",
                "severity": "high" if score_drop >= 0.3 else "medium",
                "details": {"score_drop": round(score_drop, 3)},
            }
        return None

    def _detect_knowledge_drift(
        self,
        historical_questions: Sequence[str],
        recent_questions: Sequence[str],
        historical_scores: Sequence[float],
        recent_scores: Sequence[float],
    ) -> dict[str, Any] | None:
        if not historical_questions or not recent_questions:
            return None
        if self._mean(recent_scores) < self.weak_similarity_threshold:
            return {
                "summary": "Previously successful questions are now weakly retrievable",
                "severity": "high",
                "details": {
                    "historical_question_count": len(historical_questions),
                    "recent_question_count": len(recent_questions),
                    "recent_average_similarity": round(self._mean(recent_scores), 3),
                },
            }
        return None

    def _topic_from_question(self, question: str) -> str:
        words = [word for word in question.lower().replace("?", " ").split() if word not in {"why", "what", "how", "the", "is", "my", "a", "an"}]
        return words[0] if words else "general"

    def _mean(self, values: Sequence[float]) -> float:
        if not values:
            return 0.0
        return sum(values) / len(values)

    def _empty_stats(self) -> dict[str, Any]:
        return {
            "historical_average_similarity": 0.0,
            "recent_average_similarity": 0.0,
            "similarity_drop": 0.0,
            "topic_drift_detected": False,
            "retrieval_drift_detected": False,
            "knowledge_drift_detected": False,
            "drift_event_count": 0,
            "top_recent_topics": [],
        }


__all__ = ["DriftDetector"]
