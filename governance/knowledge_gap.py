"""Detect recurring knowledge gaps from historical RAG interactions.

The detector looks for frequently asked topics, weak retrieval patterns, repeated
unanswered intents, and clusters of similar missing questions. It returns a list
of structured KnowledgeGap objects with actionable recommendations.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Sequence

from governance.schemas import KnowledgeGap


class KnowledgeGapDetector:
    """Detect recurring gaps in knowledge coverage for RAG systems."""

    def __init__(
        self,
        *,
        weak_similarity_threshold: float = 0.5,
        min_frequency: int = 2,
        similarity_threshold: float = 0.35,
    ) -> None:
        self.weak_similarity_threshold = weak_similarity_threshold
        self.min_frequency = min_frequency
        self.similarity_threshold = similarity_threshold

    def detect_gaps(
        self,
        historical_questions: Sequence[str],
        retrieved_documents: Sequence[Sequence[str]] | None = None,
        similarity_scores: Sequence[Sequence[float]] | None = None,
    ) -> list[KnowledgeGap]:
        """Return KnowledgeGap objects for recurring retrieval and coverage issues."""
        questions = [question.strip() for question in historical_questions if str(question).strip()]
        if not questions:
            return []

        docs_by_question = self._coerce_documents(retrieved_documents, len(questions))
        scores_by_question = self._coerce_scores(similarity_scores, len(questions))

        weak_indices: list[int] = []
        for idx, question in enumerate(questions):
            scores = scores_by_question[idx]
            docs = docs_by_question[idx]
            if not docs or not scores or self._is_weak_retrieval(scores):
                weak_indices.append(idx)

        clusters = self._cluster_questions([questions[idx] for idx in weak_indices])
        gaps: list[KnowledgeGap] = []

        for cluster in clusters:
            if len(cluster["questions"]) < 1:
                continue
            topic = cluster["topic"]
            frequency = cluster["frequency"]
            weak_count = cluster["weak_count"]
            evidence = cluster["evidence"]
            severity = self._severity_for_cluster(weak_count, frequency)
            recommendations = [
                self._format_recommendation(topic, weak_count, frequency, severity)
            ]
            gaps.append(
                KnowledgeGap(
                    title=f"Knowledge gap: {topic}",
                    description=self._build_description(topic, weak_count, frequency),
                    severity=severity,
                    evidence=evidence,
                    recommendations=recommendations,
                )
            )

        if not gaps:
            return []
        return gaps

    def _cluster_questions(self, questions: Sequence[str]) -> list[dict[str, Any]]:
        """Group similar missing questions into clusters."""
        clusters: list[dict[str, Any]] = []
        for question in questions:
            normalized = self._normalize_text(question)
            if not normalized:
                continue
            topic = self._extract_topic(question)
            placed = False
            for cluster in clusters:
                if self._questions_are_similar(question, cluster["questions"][0]):
                    cluster["questions"].append(question)
                    cluster["evidence"].append(question)
                    cluster["frequency"] += 1
                    cluster["weak_count"] += 1
                    placed = True
                    break
            if not placed:
                clusters.append(
                    {
                        "topic": topic,
                        "questions": [question],
                        "evidence": [question],
                        "frequency": 1,
                        "weak_count": 1,
                    }
                )
        return clusters

    def _questions_are_similar(self, left: str, right: str) -> bool:
        left_tokens = set(self._normalize_text(left).split())
        right_tokens = set(self._normalize_text(right).split())
        if not left_tokens or not right_tokens:
            return False
        overlap = len(left_tokens & right_tokens)
        union = len(left_tokens | right_tokens)
        return overlap >= 2 or (overlap / union if union else 0.0) >= self.similarity_threshold

    def _is_weak_retrieval(self, scores: Sequence[float]) -> bool:
        if not scores:
            return True
        if max(scores) < self.weak_similarity_threshold:
            return True
        if not scores:
            return True
        return sum(scores) / len(scores) < self.weak_similarity_threshold

    def _normalize_text(self, text: str) -> str:
        lowered = text.lower()
        lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
        tokens = [token for token in lowered.split() if token not in self._stop_words()]
        return " ".join(tokens)

    def _extract_topic(self, question: str) -> str:
        normalized = self._normalize_text(question)
        tokens = normalized.split()
        if not tokens:
            return "general assistance"
        return " ".join(tokens[:3])

    def _build_description(self, topic: str, weak_count: int, frequency: int) -> str:
        return (
            f"Users repeatedly asked about '{topic}' and retrieval was weak for {weak_count} of {frequency} related asks."
        )

    def _severity_for_cluster(self, weak_count: int, frequency: int) -> str:
        if weak_count >= 2 and frequency >= 2:
            return "high"
        if weak_count >= 1 or frequency >= 2:
            return "medium"
        return "low"

    def _format_recommendation(self, topic: str, weak_count: int, frequency: int, severity: str) -> str:
        priority = "high" if severity == "high" else "medium" if severity == "medium" else "low"
        suggested_doc = f"{topic.replace(' ', '-')}.md"
        reason = (
            f"Add or expand a document for '{topic}' because {weak_count} of {frequency} related questions "
            f"had weak retrieval."
        )
        return f"Suggested document: {suggested_doc} | Reason: {reason} | Priority: {priority}"

    def _coerce_documents(self, documents: Sequence[Sequence[str]] | None, expected_len: int) -> list[list[str]]:
        if documents is None:
            return [[] for _ in range(expected_len)]
        if len(documents) != expected_len:
            return [list(item) for item in documents[:expected_len]]
        return [list(item) for item in documents]

    def _coerce_scores(self, scores: Sequence[Sequence[float]] | None, expected_len: int) -> list[list[float]]:
        if scores is None:
            return [[] for _ in range(expected_len)]
        if len(scores) != expected_len:
            return [list(item) for item in scores[:expected_len]]
        return [list(item) for item in scores]

    def _stop_words(self) -> set[str]:
        return {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "but",
            "by",
            "for",
            "from",
            "how",
            "in",
            "is",
            "it",
            "my",
            "of",
            "on",
            "or",
            "that",
            "the",
            "this",
            "to",
            "was",
            "what",
            "when",
            "where",
            "which",
            "why",
            "with",
            "will",
            "would",
        }


__all__ = ["KnowledgeGapDetector"]
