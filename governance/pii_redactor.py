"""Redact sensitive information from governance payloads before persistence."""

from __future__ import annotations

import re
from typing import Any

from governance.schemas import DecisionTrace


class PIIRedactor:
    """Redact common personal and sensitive information from text or payloads."""

    def __init__(self, patterns: list[tuple[str, str]] | None = None) -> None:
        self.patterns = patterns or [
            ("email", r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
            ("phone", r"\b(?:\+?\d[\d\s().-]{7,}\d)\b"),
            ("ip_address", r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
            ("address", r"\b(?:\d+\s+)?(?:[A-Za-z]+\s+){1,3}(Street|St|Road|Rd|Lane|Ln|Avenue|Ave|Drive|Dr|Boulevard|Blvd)\b"),
            ("government_id", r"\b(?:A|B|C|D|E|F|G|H|J|K|L|M|N|P|Q|R|S|T|U|V|W|X|Y|Z){1,2}\d{6,9}\b"),
            ("api_key", r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
            ("token", r"\b(?:sk|ghp|github_pat)_[A-Za-z0-9]{16,}\b"),
        ]
        self._compiled_patterns = [
            (name, re.compile(pattern, re.IGNORECASE))
            for name, pattern in self.patterns
        ]

    def redact_text(self, text: str | None) -> str:
        """Return a redacted version of the supplied text."""
        if not text:
            return ""

        redacted = text
        for _, pattern in self._compiled_patterns:
            redacted = pattern.sub("[REDACTED]", redacted)
        return redacted

    def redact_trace(self, trace: DecisionTrace) -> DecisionTrace:
        """Return a sanitized copy of the supplied decision trace."""
        sanitized = trace.to_dict()
        redacted_payload = self.process(sanitized)
        return DecisionTrace.model_validate(redacted_payload)  # type: ignore[attr-defined]

    def process(self, payload: Any) -> Any:
        """Recursively redact sensitive values from strings, mappings, and lists."""
        if isinstance(payload, str):
            return self.redact_text(payload)
        if isinstance(payload, dict):
            return {key: self.process(value) for key, value in payload.items()}
        if isinstance(payload, list):
            return [self.process(item) for item in payload]
        return payload


__all__ = ["PIIRedactor"]
