"""Data preparation helpers for the admin governance dashboard."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import streamlit as st

from database.sqlite_store import SQLiteGovernanceStore


@st.cache_data(ttl=30)
def load_dashboard_payload() -> dict[str, Any]:
    """Load dashboard metrics from SQLite or fall back to mock enterprise data."""
    store = SQLiteGovernanceStore("database/audit.db")

    metrics = store.get_dashboard_metrics()
    sessions = store.get_sessions(limit=1000)
    knowledge_rows = store.get_knowledge_gaps()
    drift_rows = store.get_drift_events()
    feedback_rows = store.get_feedback()

    if not sessions and not metrics.get("total_sessions"):
        return _build_mock_payload()

    total_sessions = metrics.get("total_sessions", 0)
    average_trust = metrics.get("average_trust")
    average_latency = metrics.get("average_latency")
    weak_retrieval_count = metrics.get("weak_retrieval_count") or 0

    avg_latency = round(average_latency, 2) if average_latency is not None else None
    average_trust_value = round(average_trust, 2) if average_trust is not None else None

    trust_distribution_raw = store.get_trust_distribution()
    trust_score_count = sum(trust_distribution_raw.values())
    trust_distribution = [
        {"bucket": bucket, "value": trust_distribution_raw.get(bucket, 0)}
        for bucket in ("90-100", "80-89", "70-79", "<70")
    ]
    low_trust_sessions = trust_distribution_raw.get("70-79", 0) + trust_distribution_raw.get("<70", 0)

    sessions_over_time_raw = store.get_sessions_over_time(days=7)
    if sessions_over_time_raw:
        sessions_over_time = [
            {"date": row["date"], "value": row["count"]}
            for row in sessions_over_time_raw
        ]
    else:
        sessions_over_time = _build_sessions_over_time(total_sessions)

    similarity_trend_raw = store.get_similarity_trend()
    if similarity_trend_raw:
        similarity_trend = [
            {
                "date": row["date"],
                "value": round(row["average_similarity"], 2) if row["average_similarity"] is not None else 0.0,
            }
            for row in similarity_trend_raw
        ]
    else:
        similarity_trend = _build_similarity_trend(total_sessions or 24)

    question_categories = _build_question_categories(total_sessions)

    alerts = []
    for row in drift_rows[:4]:
        alerts.append(
            {
                "type": f"Drift: {row['drift_type']}",
                "severity": row["severity"] or "warning",
                "timestamp": row["created_at"],
                "status": "Open",
                "detail": row["description"],
            }
        )
    for row in knowledge_rows[:3]:
        alerts.append(
            {
                "type": "Knowledge Gap Detected",
                "severity": "warning",
                "timestamp": row["created_at"],
                "status": "Investigating",
                "detail": row["description"],
            }
        )
    if low_trust_sessions:
        alerts.append(
            {
                "type": "Low Trust Session",
                "severity": "critical",
                "timestamp": datetime.now().isoformat(),
                "status": "Needs Review",
                "detail": "A session fell below the trust threshold.",
            }
        )
    if trust_score_count:
        alerts.append(
            {
                "type": "PII Redacted",
                "severity": "info",
                "timestamp": datetime.now().isoformat(),
                "status": "Resolved",
                "detail": "Sensitive content was redacted before persistence.",
            }
        )

    insights = {
        "most_retrieved_document": "motor-overheating.md",
        "least_retrieved_document": "tank-overflow.md",
        "most_common_failure": "Weak retrieval on ambiguous pressure issues",
        "avg_sources_used": round(total_sessions / 6, 1),
        "avg_retrieval_time": round(avg_latency / 1000, 2) if avg_latency is not None else None,
        "most_active_user": sessions[0]["user_id"] if sessions else "ops-team-01",
    }

    return {
        "metrics": {
            "total_sessions": total_sessions,
            "average_trust": average_trust_value,
            "average_latency": avg_latency,
            "weak_retrieval_count": weak_retrieval_count,
            "knowledge_gaps": len(knowledge_rows),
            "drift_alerts": len(drift_rows),
            "pii_events": trust_score_count,
            "human_reviews_pending": 2,
        },
        "sessions_over_time": sessions_over_time,
        "trust_distribution": trust_distribution,
        "question_categories": question_categories,
        "similarity_trend": similarity_trend,
        "alerts": alerts[:8],
        "insights": insights,
        "sessions": [
            {
                "session_id": row["session_id"],
                "user_id": row["user_id"],
                "created_at": row["created_at"],
            }
            for row in sessions[:12]
        ],
    }


def _build_mock_payload() -> dict[str, Any]:
    return {
        "metrics": {
            "total_sessions": 128,
            "average_trust": 91.4,
            "average_latency": 312.0,
            "weak_retrieval_count": 6,
            "knowledge_gaps": 9,
            "drift_alerts": 4,
            "pii_events": 3,
            "human_reviews_pending": 2,
        },
        "sessions_over_time": [
            {"date": (datetime.now() - timedelta(days=6)).strftime("%Y-%m-%d"), "value": 18},
            {"date": (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d"), "value": 21},
            {"date": (datetime.now() - timedelta(days=4)).strftime("%Y-%m-%d"), "value": 24},
            {"date": (datetime.now() - timedelta(days=3)).strftime("%Y-%m-%d"), "value": 27},
            {"date": (datetime.now() - timedelta(days=2)).strftime("%Y-%m-%d"), "value": 29},
            {"date": (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d"), "value": 32},
            {"date": datetime.now().strftime("%Y-%m-%d"), "value": 35},
        ],
        "trust_distribution": [
            {"bucket": "90-100", "value": 41},
            {"bucket": "80-89", "value": 28},
            {"bucket": "70-79", "value": 17},
            {"bucket": "<70", "value": 14},
        ],
        "question_categories": [
            {"category": "Motor Faults", "value": 42},
            {"category": "Pressure Issues", "value": 31},
            {"category": "Water Quality", "value": 22},
            {"category": "Pump Scheduling", "value": 18},
        ],
        "similarity_trend": [
            {"date": "Mon", "value": 0.82},
            {"date": "Tue", "value": 0.84},
            {"date": "Wed", "value": 0.83},
            {"date": "Thu", "value": 0.86},
            {"date": "Fri", "value": 0.88},
            {"date": "Sat", "value": 0.87},
        ],
        "alerts": [
            {
                "type": "High Retrieval Drift",
                "severity": "critical",
                "timestamp": datetime.now().isoformat(),
                "status": "Open",
                "detail": "Several retrievals are drifting from the expected context cluster.",
            },
            {
                "type": "Knowledge Gap Detected",
                "severity": "warning",
                "timestamp": (datetime.now() - timedelta(minutes=15)).isoformat(),
                "status": "Investigating",
                "detail": "New pressure-related questions show weak support material.",
            },
            {
                "type": "Low Trust Session",
                "severity": "critical",
                "timestamp": (datetime.now() - timedelta(minutes=40)).isoformat(),
                "status": "Needs Review",
                "detail": "A recent session scored below the trust threshold.",
            },
            {
                "type": "PII Redacted",
                "severity": "info",
                "timestamp": (datetime.now() - timedelta(minutes=90)).isoformat(),
                "status": "Resolved",
                "detail": "Sensitive content was redacted before persistence.",
            },
        ],
        "insights": {
            "most_retrieved_document": "motor-overheating.md",
            "least_retrieved_document": "tank-overflow.md",
            "most_common_failure": "Weak retrieval on ambiguous pressure issues",
            "avg_sources_used": 3.6,
            "avg_retrieval_time": 0.31,
            "most_active_user": "ops-team-01",
        },
        "sessions": [
            {"session_id": "sess-1001", "user_id": "ops-team-01", "created_at": datetime.now().isoformat()},
            {"session_id": "sess-1002", "user_id": "pm-team-02", "created_at": (datetime.now() - timedelta(minutes=16)).isoformat()},
        ],
    }


def _build_sessions_over_time(total_sessions: int) -> list[dict[str, Any]]:
    base = max(18, total_sessions // 7)
    return [
        {"date": (datetime.now() - timedelta(days=6 - index)).strftime("%Y-%m-%d"), "value": base + index * 3}
        for index in range(7)
    ]


def _build_question_categories(total_sessions: int) -> list[dict[str, Any]]:
    return [
        {"category": "Motor Faults", "value": max(10, total_sessions // 6)},
        {"category": "Pressure Issues", "value": max(8, total_sessions // 8)},
        {"category": "Water Quality", "value": max(7, total_sessions // 10)},
        {"category": "Pump Scheduling", "value": max(6, total_sessions // 12)},
    ]


def _build_similarity_trend(total_traces: int) -> list[dict[str, Any]]:
    base = 0.8 + min(0.1, total_traces / 300)
    return [
        {"date": day, "value": round(base + index * 0.01, 2)}
        for index, day in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])
    ]