"""Reusable utility helpers for the governance package.

These helpers are intentionally generic so they can support sessions,
auditing, drift detection, reporting, and other governance workflows without
being tied to a specific domain model.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from functools import wraps
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def generate_uuid() -> str:
    """Return a new RFC4122-compliant UUID string."""
    return str(uuid.uuid4())


def current_utc_timestamp() -> datetime:
    """Return the current UTC timestamp as a timezone-aware datetime."""
    return datetime.now(timezone.utc)


def execution_timer(func: F) -> F:
    """Measure the execution time of a function and log it.

    The wrapped function is executed normally. The elapsed time is recorded in
    the logger under the ``execution_timer`` name.
    """

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        started_at = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed_ms = (time.perf_counter() - started_at) * 1000
            logger.debug("%s completed in %.2f ms", func.__name__, elapsed_ms)

    return wrapper  # type: ignore[return-value]


def serialize_json(data: Any, *, indent: int = 2) -> str:
    """Serialize arbitrary data to a JSON string.

    Parameters
    ----------
    data:
        Any JSON-serializable object.
    indent:
        Number of spaces to use for pretty-printing.
    """

    return json.dumps(data, indent=indent, default=str, sort_keys=True)


def hash_value(value: Any, *, algorithm: str = "sha256") -> str:
    """Return a deterministic hash for a value.

    The input is first converted to a canonical JSON string to ensure stable
    hashing across equivalent Python objects.
    """

    payload = serialize_json(value, indent=None)
    hasher = hashlib.new(algorithm)
    hasher.update(payload.encode("utf-8"))
    return hasher.hexdigest()


def clean_dict(data: Mapping[str, Any] | None, *, remove_empty: bool = True) -> dict[str, Any]:
    """Return a shallow copy of a mapping with empty values removed.

    Parameters
    ----------
    data:
        Source mapping to normalize.
    remove_empty:
        When ``True``, remove empty strings, empty lists, empty dictionaries,
        and ``None`` values.
    """

    if not data:
        return {}

    cleaned: dict[str, Any] = {}
    for key, value in data.items():
        if value is None:
            continue
        if remove_empty and value in ("", [], {}, set()):
            continue
        cleaned[key] = value
    return cleaned


def format_duration(seconds: float | int | None) -> str:
    """Format a duration in seconds as a human-readable string."""
    if seconds is None:
        return "unknown"

    total_seconds = max(float(seconds), 0.0)
    if total_seconds < 1:
        return f"{int(total_seconds * 1000)}ms"
    if total_seconds < 60:
        return f"{total_seconds:.2f}s"
    minutes, remainder = divmod(int(total_seconds), 60)
    if minutes < 60:
        return f"{minutes}m {remainder}s"

    hours, remainder = divmod(minutes, 60)
    return f"{hours}h {remainder}m"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a configured logger for governance components."""
    configured_name = name or __name__
    logger_instance = logging.getLogger(configured_name)
    if not logger_instance.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger_instance.addHandler(handler)
    logger_instance.setLevel(logging.INFO)
    logger_instance.propagate = False
    return logger_instance


def get_version() -> str:
    """Return a generic version string for the governance package."""
    return "0.1.0"


def error_wrapper(func: F) -> F:
    """Wrap a function with error handling and consistent logging.

    Any exception raised by the wrapped function is logged and re-raised.
    """

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # pragma: no cover - defensive wrapper
            logger.exception("Unhandled exception in %s: %s", func.__name__, exc)
            raise

    return wrapper  # type: ignore[return-value]


__all__ = [
    "clean_dict",
    "current_utc_timestamp",
    "error_wrapper",
    "execution_timer",
    "format_duration",
    "generate_uuid",
    "get_logger",
    "get_version",
    "hash_value",
    "serialize_json",
]
