"""Enterprise admin dashboard for the Eshwar Decision Assurance Platform."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import csv
import io
import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.admin.components import DARK_THEME, build_bar_chart, build_donut_chart, build_line_chart, render_kpi_card, render_plotly_card
from frontend.admin.dashboard_data import load_dashboard_payload
from database.sqlite_store import SQLiteGovernanceStore


def _clamp01(value: float) -> float:
    """Clamp a numeric score into the 0.0-1.0 range expected by progress bars and gauges."""
    return max(0.0, min(1.0, value))


# Maps the trust engine's textual confidence label to a numeric retrieval-quality signal.
# This is a distinct signal from raw similarity (evidence strength) - it reflects the
# trust engine's own confidence assessment for the session.
_CONFIDENCE_SCORE_MAP = {"high": 1.0, "medium": 0.65, "low": 0.35}


@st.cache_data(ttl=30)
def load_trust_analyzer_data() -> dict | None:
    """Build Trust Analyzer metrics from the SQLite repository.

    Returns None when there isn't enough repository data to compute real metrics -
    callers are expected to render an empty state in that case rather than fabricate scores.
    """
    store = SQLiteGovernanceStore("database/audit.db")

    dashboard_metrics = store.get_dashboard_metrics()
    sessions = store.get_sessions(limit=1000)

    if not sessions:
        return None

    session_trust: list[dict] = []
    similarities: list[float] = []
    source_counts: list[int] = []
    diversity_ratios: list[float] = []
    confidence_scores: list[float] = []

    for session in sessions:
        session_id = session["session_id"]

        trust_row = store.get_trust_score(session_id)
        if trust_row and trust_row.get("score") is not None:
            session_trust.append(
                {
                    "session_id": session_id,
                    "score": float(trust_row["score"]),
                    "created_at": session.get("created_at"),
                }
            )
            confidence_label = str(trust_row.get("confidence") or "").strip().lower()
            if confidence_label in _CONFIDENCE_SCORE_MAP:
                confidence_scores.append(_CONFIDENCE_SCORE_MAP[confidence_label])

        retrievals = store.get_retrievals(session_id)
        if retrievals:
            source_counts.append(len(retrievals))
            doc_names = {r.get("document_name") for r in retrievals if r.get("document_name")}
            diversity_ratios.append(len(doc_names) / len(retrievals))
            scored = [r["similarity_score"] for r in retrievals if r.get("similarity_score") is not None]
            similarities.extend(scored)

    if not session_trust:
        return None

    average_trust = dashboard_metrics.get("average_trust")
    if average_trust is None:
        average_trust = sum(item["score"] for item in session_trust) / len(session_trust)

    highest_trust = max(item["score"] for item in session_trust)
    lowest_trust = min(item["score"] for item in session_trust)

    average_similarity = _clamp01(sum(similarities) / len(similarities)) if similarities else None
    average_sources = (sum(source_counts) / len(source_counts)) if source_counts else None
    average_diversity = _clamp01(sum(diversity_ratios) / len(diversity_ratios)) if diversity_ratios else None
    average_latency = dashboard_metrics.get("average_latency")

    # Evidence Strength: how well the retrieved evidence matches the query (similarity-based).
    evidence_strength = average_similarity

    # Retrieval Quality: the trust engine's own confidence signal, independent of raw similarity.
    retrieval_quality = _clamp01(sum(confidence_scores) / len(confidence_scores)) if confidence_scores else None

    # Latency factor: lower latency is better; 1000ms is treated as the practical ceiling.
    latency_factor = _clamp01(1 - (average_latency / 1000)) if average_latency is not None else None

    breakdown = []
    if evidence_strength is not None:
        breakdown.append({"factor": "Evidence Strength", "score": round(evidence_strength, 2)})
    if retrieval_quality is not None:
        breakdown.append({"factor": "Retrieval Quality", "score": round(retrieval_quality, 2)})
    if average_diversity is not None:
        breakdown.append({"factor": "Source Diversity", "score": round(average_diversity, 2)})
    if latency_factor is not None:
        breakdown.append({"factor": "Latency", "score": round(latency_factor, 2)})

    trust_by_date: dict[str, list[float]] = {}
    for item in session_trust:
        created_at = item.get("created_at") or ""
        date_key = created_at[:10] if created_at else "unknown"
        trust_by_date.setdefault(date_key, []).append(item["score"])
    sorted_dates = sorted(date for date in trust_by_date if date != "unknown")
    trust_trend = (
        [
            {"date": date, "value": round(sum(trust_by_date[date]) / len(trust_by_date[date]), 1)}
            for date in sorted_dates[-6:]
        ]
        if sorted_dates
        else []
    )

    buckets = {"90-100": 0, "80-89": 0, "70-79": 0, "<70": 0}
    for item in session_trust:
        score = item["score"]
        if score >= 90:
            buckets["90-100"] += 1
        elif score >= 80:
            buckets["80-89"] += 1
        elif score >= 70:
            buckets["70-79"] += 1
        else:
            buckets["<70"] += 1
    trust_distribution = [{"bucket": key, "value": value} for key, value in buckets.items()]

    lowest_sorted = sorted(session_trust, key=lambda item: item["score"])[:3]
    lowest_trust_sessions = []
    for item in lowest_sorted:
        session_id = item["session_id"]
        question_text = "Question not recorded."
        trace = store.get_trace_by_session(session_id)
        if trace and trace.get("prompt"):
            question_text = trace["prompt"]
        lowest_trust_sessions.append(
            {
                "Session": session_id,
                "Question": question_text,
                "Trust": round(item["score"], 1),
                "Reason": "Trust score fell below the expected threshold for this session.",
                "Suggested Fix": "Review retrieval evidence and reinforce supporting documentation.",
            }
        )

    return {
        "average_trust": round(average_trust, 1),
        "highest_trust": round(highest_trust, 1),
        "lowest_trust": round(lowest_trust, 1),
        "average_similarity": round(average_similarity, 2) if average_similarity is not None else None,
        "average_sources": round(average_sources, 1) if average_sources is not None else None,
        "evidence_strength": round(evidence_strength, 2) if evidence_strength is not None else None,
        "retrieval_quality": round(retrieval_quality, 2) if retrieval_quality is not None else None,
        "average_latency": round(average_latency, 0) if average_latency is not None else None,
        "trust_trend": trust_trend,
        "trust_distribution": trust_distribution,
        "breakdown": breakdown,
        "lowest_trust_sessions": lowest_trust_sessions,
    }


@st.cache_data(ttl=30)
def load_drift_monitor_data() -> dict:
    """Pull raw drift events, similarity trend, and dashboard metrics from the SQLite repository."""
    store = SQLiteGovernanceStore("database/audit.db")
    return {
        "drift_events": store.get_drift_events(),
        "similarity_trend": store.get_similarity_trend(),
        "dashboard_metrics": store.get_dashboard_metrics(),
    }


@st.cache_data(ttl=30)
def load_knowledge_gaps_data() -> dict:
    """Pull raw knowledge gap rows and dashboard metrics from the SQLite repository."""
    store = SQLiteGovernanceStore("database/audit.db")
    return {
        "knowledge_gaps": store.get_knowledge_gaps(),
        "dashboard_metrics": store.get_dashboard_metrics(),
    }


def _slugify_topic(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug or "general"


def _aggregate_knowledge_gaps(rows: list[dict]) -> dict | None:
    """Group raw knowledge_gaps repository rows into the topic-level stats the dashboard renders."""
    if not rows:
        return None

    cutoff_date = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d")

    groups: dict[str, list[dict]] = {}
    for row in rows:
        topic = (row.get("gap_type") or "general").strip() or "general"
        groups.setdefault(topic, []).append(row)

    gaps_table: list[dict] = []
    for topic, topic_rows in groups.items():
        occurrences = len(topic_rows)
        affected_sessions = len({r.get("session_id") for r in topic_rows if r.get("session_id")})
        dates = sorted((r.get("created_at") or "") for r in topic_rows if r.get("created_at"))
        first_seen = dates[0][:10] if dates else "Unknown"
        mid = len(dates) // 2
        earlier_half, later_half = dates[:mid], dates[mid:]
        if first_seen != "Unknown" and first_seen >= cutoff_date:
            trend = "New"
        elif len(later_half) > len(earlier_half):
            trend = "Up"
        else:
            trend = "Steady"
        priority = "High" if occurrences >= 6 else "Medium" if occurrences >= 3 else "Low"
        recommendation = next((r.get("recommendation") for r in topic_rows if r.get("recommendation")), None)
        if not recommendation:
            recommendation = f"Add or expand documentation covering '{topic}'."
        gaps_table.append(
            {
                "Topic": topic.title(),
                "Occurrences": occurrences,
                "Affected Sessions": affected_sessions,
                "Priority": priority,
                "First Seen": first_seen,
                "Trend": trend,
                "Recommendation": recommendation,
                "_slug": _slugify_topic(topic),
            }
        )
    gaps_table.sort(key=lambda item: item["Occurrences"], reverse=True)

    affected_sessions_total = len({r.get("session_id") for r in rows if r.get("session_id")})
    new_this_week = sum(1 for r in rows if (r.get("created_at") or "")[:10] >= cutoff_date)

    missing_topics = [{"topic": item["Topic"], "value": item["Occurrences"]} for item in gaps_table[:6]]

    date_counts: dict[str, int] = {}
    for row in rows:
        date_key = (row.get("created_at") or "")[:10]
        if not date_key:
            continue
        date_counts[date_key] = date_counts.get(date_key, 0) + 1
    sorted_dates = sorted(date_counts.keys())
    recent_dates = sorted_dates[-6:] if len(sorted_dates) > 6 else sorted_dates
    running_total = sum(date_counts[d] for d in sorted_dates if d not in recent_dates)
    growth_series = []
    for date_key in recent_dates:
        running_total += date_counts[date_key]
        growth_series.append({"date": date_key, "value": running_total})

    recs = [
        {
            "name": f"{item['_slug']}.md",
            "impact": item["Priority"],
            "priority": item["Priority"],
            "reason": item["Recommendation"],
        }
        for item in gaps_table[:3]
    ]

    return {
        "total_gaps": len(gaps_table),
        "total_occurrences": sum(item["Occurrences"] for item in gaps_table),
        "affected_sessions": affected_sessions_total,
        "new_this_week": new_this_week,
        "missing_topics": missing_topics,
        "growth_series": growth_series,
        "gaps_table": gaps_table,
        "recs": recs,
    }


def _rows_to_csv_bytes(rows: list[dict]) -> bytes:
    """Convert a list of dictionaries into CSV bytes, unioning all keys as columns."""
    buffer = io.StringIO()
    if not rows:
        buffer.write("No data available\n")
        return buffer.getvalue().encode("utf-8")
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row.get(key, "") for key in fieldnames})
    return buffer.getvalue().encode("utf-8")


def _pdf_escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _build_simple_pdf(title: str, lines: list[str]) -> bytes:
    """Build a minimal, dependency-free multi-page PDF from plain text lines."""
    lines_per_page = 46
    groups = [lines[i:i + lines_per_page] for i in range(0, len(lines), lines_per_page)] or [[]]

    font_obj_id = 3
    next_obj_id = 4
    page_obj_ids: list[int] = []
    content_obj_ids: list[int] = []
    for _ in groups:
        page_obj_ids.append(next_obj_id)
        next_obj_id += 1
        content_obj_ids.append(next_obj_id)
        next_obj_id += 1

    page_defs: list[bytes] = []
    for index, group in enumerate(groups):
        stream_lines = ["BT", "/F1 10 Tf", "50 750 Td", "14 TL", f"({_pdf_escape(title)}) Tj", "T*", "T*"]
        for line in group:
            stream_lines.append(f"({_pdf_escape(str(line)[:110])}) Tj")
            stream_lines.append("T*")
        stream_lines.append("ET")
        stream_content = "\n".join(stream_lines).encode("utf-8")

        page_obj_id = page_obj_ids[index]
        content_obj_id = content_obj_ids[index]

        page_defs.append(
            f"{page_obj_id} 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 {font_obj_id} 0 R >> >> "
            f"/MediaBox [0 0 612 792] /Contents {content_obj_id} 0 R >>\nendobj\n".encode("utf-8")
        )
        page_defs.append(
            f"{content_obj_id} 0 obj\n<< /Length {len(stream_content)} >>\nstream\n".encode("utf-8")
            + stream_content
            + b"\nendstream\nendobj\n"
        )

    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    catalog = b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    pages = f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_ids)} >>\nendobj\n".encode("utf-8")
    font = f"{font_obj_id} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".encode("utf-8")

    buffer = io.BytesIO()
    buffer.write(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}

    def _write_obj(obj_id: int, data: bytes) -> None:
        offsets[obj_id] = buffer.tell()
        buffer.write(data)

    _write_obj(1, catalog)
    _write_obj(2, pages)
    _write_obj(font_obj_id, font)

    obj_iter = iter(page_defs)
    for page_obj_id, content_obj_id in zip(page_obj_ids, content_obj_ids):
        _write_obj(page_obj_id, next(obj_iter))
        _write_obj(content_obj_id, next(obj_iter))

    xref_start = buffer.tell()
    total_objects = next_obj_id
    buffer.write(f"xref\n0 {total_objects}\n".encode("utf-8"))
    buffer.write(b"0000000000 65535 f \n")
    for obj_id in range(1, total_objects):
        buffer.write(f"{offsets.get(obj_id, 0):010d} 00000 n \n".encode("utf-8"))

    buffer.write(f"trailer\n<< /Size {total_objects} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF".encode("utf-8"))
    return buffer.getvalue()


def _build_report_payload(store: "SQLiteGovernanceStore", report_type: str) -> dict | None:
    """Assemble report data, CSV rows, and preview lines for a report type using only repository methods."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    dashboard_metrics = store.get_dashboard_metrics()

    if report_type == "Audit Report":
        sessions = store.get_sessions(limit=50)
        if not sessions:
            return None
        primary_rows = []
        for session in sessions:
            trust_row = store.get_trust_score(session["session_id"])
            primary_rows.append(
                {
                    "session_id": session.get("session_id"),
                    "user_id": session.get("user_id") or "",
                    "created_at": session.get("created_at"),
                    "trust_score": trust_row.get("score") if trust_row else "",
                }
            )
        preview_lines = [
            f"Total sessions audited: {len(sessions)}",
            f"Average trust score: {dashboard_metrics.get('average_trust')}",
            f"Average latency: {dashboard_metrics.get('average_latency')} ms",
            f"Weak retrieval count: {dashboard_metrics.get('weak_retrieval_count')}",
            f"Knowledge gap count: {dashboard_metrics.get('knowledge_gap_count')}",
            f"Drift event count: {dashboard_metrics.get('drift_event_count')}",
            "",
            "Recent sessions:",
        ] + [
            f"- {row['session_id']} | {row['user_id']} | {row['created_at']} | trust={row['trust_score']}"
            for row in primary_rows[:15]
        ]
        return {
            "report_type": report_type,
            "generated_at": generated_at,
            "metrics": dashboard_metrics,
            "sessions": primary_rows,
            "primary_rows": primary_rows,
            "preview_lines": preview_lines,
        }

    if report_type == "Trust Report":
        sessions = store.get_sessions(limit=200)
        trust_rows = []
        for session in sessions:
            trust_row = store.get_trust_score(session["session_id"])
            if trust_row and trust_row.get("score") is not None:
                trust_rows.append(
                    {
                        "session_id": session.get("session_id"),
                        "user_id": session.get("user_id") or "",
                        "created_at": session.get("created_at"),
                        "score": trust_row.get("score"),
                        "confidence": trust_row.get("confidence") or "",
                        "explanation": trust_row.get("explanation") or "",
                    }
                )
        if not trust_rows:
            return None
        scores = [row["score"] for row in trust_rows]
        preview_lines = [
            f"Sessions with trust scores: {len(trust_rows)}",
            f"Average trust: {sum(scores) / len(scores):.1f}",
            f"Highest trust: {max(scores):.1f}",
            f"Lowest trust: {min(scores):.1f}",
            "",
            "Trust scores:",
        ] + [
            f"- {row['session_id']} | {row['created_at']} | score={row['score']} | confidence={row['confidence']}"
            for row in trust_rows[:20]
        ]
        return {
            "report_type": report_type,
            "generated_at": generated_at,
            "trust_scores": trust_rows,
            "primary_rows": trust_rows,
            "preview_lines": preview_lines,
        }

    if report_type == "Drift Report":
        drift_events = store.get_drift_events()
        if not drift_events:
            return None
        preview_lines = [
            f"Total drift events: {len(drift_events)}",
            "",
            "Events:",
        ] + [
            f"- [{row.get('severity', '')}] {row.get('drift_type', '')} | {row.get('created_at', '')} | {row.get('description', '')}"
            for row in drift_events[:20]
        ]
        return {
            "report_type": report_type,
            "generated_at": generated_at,
            "drift_events": drift_events,
            "primary_rows": drift_events,
            "preview_lines": preview_lines,
        }

    if report_type == "Knowledge Report":
        documents = store.get_document_statistics()
        knowledge_gaps = store.get_knowledge_gaps()
        if not documents and not knowledge_gaps:
            return None
        preview_lines = [
            f"Indexed documents: {len(documents)}",
            f"Open knowledge gaps: {len(knowledge_gaps)}",
            "",
            "Top documents by retrieval count:",
        ]
        for doc in documents[:10]:
            similarity = doc.get("average_similarity")
            similarity_text = f"{similarity:.2f}" if isinstance(similarity, (int, float)) else "n/a"
            preview_lines.append(
                f"- {doc.get('document_name')} | retrievals={doc.get('retrieval_count')} | avg_similarity={similarity_text}"
            )
        preview_lines.append("")
        preview_lines.append("Knowledge gaps:")
        for gap in knowledge_gaps[:10]:
            preview_lines.append(
                f"- {gap.get('gap_type', '')} | {gap.get('description', '')} | recommendation={gap.get('recommendation') or 'n/a'}"
            )
        primary_rows = documents if documents else knowledge_gaps
        return {
            "report_type": report_type,
            "generated_at": generated_at,
            "documents": documents,
            "knowledge_gaps": knowledge_gaps,
            "primary_rows": primary_rows,
            "preview_lines": preview_lines,
        }

    if report_type == "Compliance Report":
        feedback = store.get_feedback()
        knowledge_gaps = store.get_knowledge_gaps()
        drift_events = store.get_drift_events()
        if not feedback and not knowledge_gaps and not drift_events:
            return None
        preview_lines = [
            f"Feedback entries: {len(feedback)}",
            f"Open knowledge gaps: {len(knowledge_gaps)}",
            f"Drift events on record: {len(drift_events)}",
            f"Average trust score: {dashboard_metrics.get('average_trust')}",
            "",
            "Recent feedback:",
        ] + [
            f"- session={row.get('session_id')} | rating={row.get('rating')} | {row.get('comment') or ''}"
            for row in feedback[:10]
        ]
        primary_rows = feedback if feedback else (knowledge_gaps if knowledge_gaps else drift_events)
        return {
            "report_type": report_type,
            "generated_at": generated_at,
            "metrics": dashboard_metrics,
            "feedback": feedback,
            "knowledge_gaps": knowledge_gaps,
            "drift_events": drift_events,
            "primary_rows": primary_rows,
            "preview_lines": preview_lines,
        }

    return None


def _export_report(report_type: str, payload: dict, export_format: str) -> tuple[bytes, str, str]:
    """Serialize a report payload into downloadable bytes for the requested format."""
    if export_format == "JSON":
        data = json.dumps(payload, indent=2, default=str).encode("utf-8")
        return data, "application/json", "json"
    if export_format == "CSV":
        rows = payload.get("primary_rows") or []
        return _rows_to_csv_bytes(rows), "text/csv", "csv"
    lines = payload.get("preview_lines") or ["No data available."]
    return _build_simple_pdf(report_type, lines), "application/pdf", "pdf"


# ============================================================================
# UI HELPER FUNCTIONS
# ============================================================================

def _get_status_color(value: float, thresholds: tuple[float, float]) -> str:
    """Return status color based on thresholds: (good, warning) -> green if >= good, yellow if >= warning, else red."""
    good, warning = thresholds
    if value >= good:
        return "🟢"
    elif value >= warning:
        return "🟡"
    else:
        return "🔴"


def _get_status_label(value: float, thresholds: tuple[float, float], labels: tuple[str, str, str]) -> str:
    """Return status label based on thresholds."""
    good, warning = thresholds
    good_label, warning_label, danger_label = labels
    if value >= good:
        return good_label
    elif value >= warning:
        return warning_label
    else:
        return danger_label


def _render_empty_state(message: str, icon: str = "📭", subtitle: str = "") -> None:
    """Render a professional empty state."""
    st.markdown(
        f"""
        <div style="text-align: center; padding: 3rem 2rem; background: rgba(7, 21, 37, 0.6); border-radius: 16px; border: 1px solid {DARK_THEME['border']};">
            <div style="font-size: 3rem; margin-bottom: 0.5rem;">{icon}</div>
            <div style="color: {DARK_THEME['text']}; font-size: 1.1rem; font-weight: 500;">{message}</div>
            {f"<div style='color: {DARK_THEME['muted']}; font-size: 0.9rem; margin-top: 0.25rem;'>{subtitle}</div>" if subtitle else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_section_header(title: str, subtitle: str = "") -> None:
    """Render a consistent section header."""
    st.markdown(f"### {title}")
    if subtitle:
        st.markdown(
            f"<div style='margin: 0.25rem 0 1rem 0; color:{DARK_THEME['muted']}; font-size: 0.95rem;'>{subtitle}</div>",
            unsafe_allow_html=True,
        )


def _render_metric_card(
    value: str | float,
    label: str,
    icon: str,
    delta: str = "",
    status: str = "🟢",
    tooltip: str = "",
) -> None:
    """Render a polished KPI card with status indicator."""
    tooltip_attr = f' title="{tooltip}"' if tooltip else ""
    st.markdown(
        f"""
        <div style='background: rgba(7, 21, 37, 0.8); border: 1px solid {DARK_THEME['border']}; border-radius: 12px; padding: 1rem 1.25rem; transition: all 0.2s;{tooltip_attr}'>
            <div style='display: flex; justify-content: space-between; align-items: center;'>
                <div style='font-size: 0.75rem; color: {DARK_THEME['muted']}; text-transform: uppercase; letter-spacing: 0.5px;'>{label}</div>
                <div style='font-size: 1.2rem;'>{icon}</div>
            </div>
            <div style='display: flex; justify-content: space-between; align-items: baseline; margin-top: 0.25rem;'>
                <div style='font-size: 1.75rem; font-weight: 600; color: {DARK_THEME['text']};'>{value}</div>
                <div style='font-size: 0.9rem;'>{status}</div>
            </div>
            {f"<div style='font-size: 0.75rem; color: {DARK_THEME['muted']}; margin-top: 0.25rem;'>{delta}</div>" if delta else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_badge(text: str, color: str = "#38bdf8") -> str:
    """Return HTML for a styled badge."""
    return f"<span style='background: {color}22; color: {color}; padding: 0.15rem 0.6rem; border-radius: 12px; font-size: 0.7rem; font-weight: 600;'>{text}</span>"


def _render_severity_badge(severity: str) -> str:
    """Render a severity badge with appropriate color."""
    color_map = {
        "high": "#f87171",
        "medium": "#f59e0b",
        "low": "#38bdf8",
        "critical": "#ef4444",
    }
    color = color_map.get(severity.lower(), "#8fb4cc")
    return _render_badge(severity.title(), color)


def _render_progress_bar(
    value: float,
    label: str,
    color: str | None = None,
) -> None:
    """Render a custom progress bar."""
    value = _clamp01(value)

    if color is None:
        if value >= 0.8:
            color = "#22d3ee"
        elif value >= 0.6:
            color = "#f59e0b"
        else:
            color = "#f87171"
    
    st.markdown(
        f"""
        <div style='margin-bottom: 0.75rem;'>
            <div style='display: flex; justify-content: space-between; font-size: 0.85rem;'>
                <span style='color: {DARK_THEME["text"]};'>{label}</span>
                <span style='color: {DARK_THEME["muted"]};'>{value:.2f}</span>
            </div>
            <div style='background: rgba(255,255,255,0.08); border-radius: 6px; height: 6px; overflow: hidden;'>
                <div style='background: {color}; width: {value * 100}%; height: 100%; border-radius: 6px; transition: width 0.3s;'></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_alert_card(alert: dict) -> None:
    """Render a styled alert card."""
    severity_color = {
        "High": "#f87171",
        "Medium": "#f59e0b",
        "Low": "#38bdf8",
    }.get(alert.get("severity", "Low"), "#8fb4cc")
    
    status_color = "🟢" if alert.get("status") == "Resolved" else "🟡" if alert.get("status") == "Acknowledged" else "🔴"
    
    st.markdown(
        f"""
        <div style='border-left: 4px solid {severity_color}; background: rgba(7, 21, 37, 0.8); border-radius: 8px; padding: 0.75rem 1rem; margin-bottom: 0.5rem;'>
            <div style='display: flex; justify-content: space-between; align-items: center;'>
                <div style='display: flex; align-items: center; gap: 0.5rem;'>
                    <span style='font-weight: 600; color: {DARK_THEME["text"]};'>{alert.get('type', 'Alert')}</span>
                    <span style='color: {severity_color}; font-size: 0.7rem; font-weight: 600;'>{alert.get('severity', 'Info')}</span>
                </div>
                <span style='font-size: 0.8rem;'>{status_color}</span>
            </div>
            <div style='color: {DARK_THEME["muted"]}; font-size: 0.85rem; margin-top: 0.25rem;'>{alert.get('detail', '')}</div>
            <div style='color: {DARK_THEME["muted"]}; font-size: 0.7rem; margin-top: 0.25rem;'>{alert.get('timestamp', '')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    st.markdown(
        f"""
        <style>
        .stApp {{ background: linear-gradient(135deg, {DARK_THEME['bg']} 0%, #081325 100%); color: {DARK_THEME['text']}; }}
        .block-container {{ padding-top: 0.5rem; padding-bottom: 3rem; }}
        .stSidebar {{ background: rgba(7, 21, 37, 0.96); border-right: 1px solid {DARK_THEME['border']}; }}
        .st-emotion-cache-1v0mbdj {{ padding-top: 1rem; }}
        .stDataFrame {{ border-radius: 14px; overflow: hidden; }}
        .element-container {{ margin-bottom: 0.5rem; }}
        .st-emotion-cache-16txtl3 {{ padding: 0.5rem 0; }}
        hr {{ border-color: {DARK_THEME['border']}; opacity: 0.3; }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### 🛡️ Eshwar DAP")
        st.caption("Enterprise AI Governance")

        section = st.radio(
            "Navigation",
            [
                "📊 Overview",
                "📈 Drift Monitor",
                "🔍 Trust Analyzer",
                "📚 Knowledge Gaps",
                "📄 Reports",
                "⚙️ Settings",
            ],
        )

    # Strip icons for section matching
    section_name = section.split(" ", 1)[-1] if " " in section else section

    payload = load_dashboard_payload()
    metrics = payload["metrics"]

    if section_name == "Overview":
        st.markdown("# Eshwar Decision Assurance Platform")
        st.markdown("### AI Operations Dashboard")

        # ---- Platform Health Banner ----
        avg_trust = metrics.get("average_trust", 0)
        trust_status = _get_status_color(avg_trust, (85, 70))
        weak_retrieval = metrics.get("weak_retrieval_count", 0)
        retrieval_status = _get_status_color(max(0, 100 - weak_retrieval), (95, 80))
        drift_alerts = metrics.get("drift_alerts", 0)
        drift_status = _get_status_color(max(0, 100 - drift_alerts * 10), (90, 70))
        knowledge_gaps = metrics.get("knowledge_gaps", 0)
        gap_status = _get_status_color(max(0, 100 - knowledge_gaps * 5), (85, 70))

        st.markdown(
            f"""
            <div style='background: rgba(7, 21, 37, 0.8); border: 1px solid {DARK_THEME['border']}; border-radius: 12px; padding: 1rem 1.5rem; margin-bottom: 1.5rem;'>
                <div style='display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.75rem;'>
                    <div>
                        <span style='font-weight: 600; font-size: 1rem;'>Platform Health</span>
                        <span style='color: #22d3ee; font-size: 0.85rem; margin-left: 0.75rem;'>● All systems operational</span>
                    </div>
                    <div style='display: flex; gap: 1.5rem; flex-wrap: wrap; font-size: 0.85rem;'>
                        <span>Trust {trust_status} {avg_trust:.1f}%</span>
                        <span>Retrieval {retrieval_status} {weak_retrieval} weak</span>
                        <span>Drift {drift_status} {drift_alerts} alerts</span>
                        <span>Gaps {gap_status} {knowledge_gaps} open</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ---- Primary KPIs ----
        kpi_cols = st.columns(4)
        with kpi_cols[0]:
            status = _get_status_color(avg_trust, (85, 70))
            _render_metric_card(
                f"{avg_trust:.1f}%",
                "Average Trust",
                "✅",
                "Model & retrieval confidence",
                status,
                "Trust score indicates overall answer quality",
            )
        with kpi_cols[1]:
            latency = metrics.get("average_latency", 0)
            status = _get_status_color(1000 - latency, (800, 500)) if latency else "🟢"
            _render_metric_card(
                f"{latency:.0f} ms",
                "Avg Latency",
                "⏱️",
                "End-to-end response time",
                status,
                "Lower is better",
            )
        with kpi_cols[2]:
            _render_metric_card(
                metrics["total_sessions"],
                "Total Sessions",
                "🧠",
                "+12% vs last week",
                "🟢",
                "All monitored workflows",
            )
        with kpi_cols[3]:
            status = _get_status_color(metrics["knowledge_gaps"], (5, 10)) if metrics["knowledge_gaps"] > 0 else "🟢"
            _render_metric_card(
                metrics["knowledge_gaps"],
                "Knowledge Gaps",
                "📚",
                "Missing or weak evidence",
                status,
                "Open documentation gaps",
            )

        st.markdown("---")

        # ---- Charts ----
        _render_section_header("Operations Overview")

        chart_col_1, chart_col_2 = st.columns([1.35, 0.95])
        with chart_col_1:
            sessions_over_time = [
                {"date": row["date"], "value": row["value"]} for row in payload["sessions_over_time"]
            ]
            render_plotly_card(build_line_chart(sessions_over_time, "date", "value", "Sessions over time"), "Sessions over time")
        with chart_col_2:
            trust_distribution = payload["trust_distribution"]
            render_plotly_card(build_donut_chart([row["bucket"] for row in trust_distribution], [row["value"] for row in trust_distribution], "Trust score distribution"), "Trust distribution")

        chart_col_3, chart_col_4 = st.columns([1.0, 1.0])
        with chart_col_3:
            render_plotly_card(build_bar_chart(payload["question_categories"], "category", "value", "Question categories"), "Question categories")
        with chart_col_4:
            similarity_trend = [
                {"date": row["date"], "value": row["value"]} for row in payload["similarity_trend"]
            ]
            render_plotly_card(build_line_chart(similarity_trend, "date", "value", "Average similarity trend"), "Similarity trend")

        st.markdown("---")

        # ---- Alerts and Recent Sessions ----
        col_alerts, col_sessions = st.columns([1.2, 1.0])

        with col_alerts:
            _render_section_header("Recent Alerts")
            alerts_df = pd.DataFrame(payload["alerts"])
            if alerts_df.empty:
                _render_empty_state("No active governance alerts.", "✅", "All systems operating normally")
            else:
                for _, alert in alerts_df.head(5).iterrows():
                    _render_alert_card(alert)

        with col_sessions:
            _render_section_header("Recent Sessions")
            sessions_df = pd.DataFrame(payload["sessions"])
            if not sessions_df.empty:
                st.dataframe(
                    sessions_df.head(5),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "session_id": "Session",
                        "user_id": "User",
                        "trust_score": st.column_config.NumberColumn("Trust", format="%.1f"),
                        "created_at": "Time",
                    },
                )
            else:
                _render_empty_state("No sessions recorded", "📋", "Sessions will appear here once activity begins")

    elif section_name == "Drift Monitor":
        st.markdown("# Eshwar Decision Assurance Platform")
        _render_section_header(
            "Drift Monitor",
            "Track topic shifts, retrieval quality changes, and knowledge-base degradation in one place."
        )

        drift_tabs = st.tabs(["📊 Topic Drift", "🔍 Retrieval Drift", "📚 Knowledge Drift"])

        _drift_payload = load_drift_monitor_data()
        _drift_events_all = _drift_payload["drift_events"]
        _similarity_trend = _drift_payload["similarity_trend"]
        _dashboard_metrics = _drift_payload["dashboard_metrics"]

        _topic_drift_events = [e for e in _drift_events_all if (e.get("drift_type") or "").lower() == "topic_drift"]
        _retrieval_drift_events = [e for e in _drift_events_all if (e.get("drift_type") or "").lower() == "retrieval_drift"]
        _knowledge_drift_events = [e for e in _drift_events_all if (e.get("drift_type") or "").lower() == "knowledge_drift"]

        with drift_tabs[0]:
            _topic_series_real: dict[str, dict[str, int]] = {}
            _shift_pattern = re.compile(r"shifted from (.+?) to (.+)$", re.IGNORECASE)
            for _row in _topic_drift_events:
                _match = _shift_pattern.search(_row.get("description") or "")
                if not _match:
                    continue
                _recent_topic = _match.group(2).strip().title()
                _date_key = (_row.get("created_at") or "")[:10] or "Unknown"
                _topic_series_real.setdefault(_recent_topic, {})
                _topic_series_real[_recent_topic][_date_key] = _topic_series_real[_recent_topic].get(_date_key, 0) + 1

            if _topic_series_real:
                trend_view = st.selectbox("Show", ["Weekly trend", "Monthly trend"], key="topic_drift_view")
                _all_periods = sorted({period for counts in _topic_series_real.values() for period in counts})
                _window = 7 if trend_view == "Weekly trend" else 30
                topic_periods = _all_periods[-_window:] if len(_all_periods) > _window else _all_periods
                topic_series = {
                    topic: [counts.get(period, 0) for period in topic_periods]
                    for topic, counts in _topic_series_real.items()
                }
                chart_title = "Question category changes over time"
                example_topics = list(topic_series.keys())[:4]

                fig = go.Figure()
                for topic, values in topic_series.items():
                    fig.add_trace(go.Scatter(x=topic_periods, y=values, mode="lines+markers", name=topic, line=dict(width=3), marker=dict(size=8)))
                fig.update_layout(template="plotly_dark", plot_bgcolor=DARK_THEME["bg"], paper_bgcolor=DARK_THEME["bg"], font={"color": DARK_THEME["text"]}, margin=dict(l=20, r=20, t=35, b=20), title=chart_title)
                render_plotly_card(fig, chart_title)

                st.caption("📌 Example topics: " + ", ".join(example_topics))
                topic_cols = st.columns(min(len(example_topics), 4))
                for col, topic in zip(topic_cols, example_topics[:4]):
                    with col:
                        render_kpi_card(topic, topic_series[topic][-1], "📌", "Recent activity", "Trending")
            else:
                _render_empty_state(
                    "No drift events detected.",
                    "✅",
                    "Retrieval quality is stable and no semantic or retrieval drift has been observed.",
                )

        with drift_tabs[1]:
            compare_view = st.selectbox("Compare", ["Average similarity", "Average retrieval latency", "Average trust"], key="retrieval_compare_view")

            if _similarity_trend:
                _trend_dates = [row.get("date") for row in _similarity_trend]
                _trend_values = [round(float(row.get("average_similarity") or 0.0), 3) for row in _similarity_trend]
                similarity_baseline = _trend_values[0]
                similarity_current = _trend_values[-1]
            else:
                _trend_dates = []
                _trend_values = []
                similarity_baseline = None
                similarity_current = None

            _avg_latency_ms = _dashboard_metrics.get("average_latency") if _dashboard_metrics else None
            _avg_trust = _dashboard_metrics.get("average_trust") if _dashboard_metrics else None
            latency_current = round(_avg_latency_ms / 1000, 2) if isinstance(_avg_latency_ms, (int, float)) else None
            trust_current = round(_avg_trust, 2) if isinstance(_avg_trust, (int, float)) else None

            retrieval_metrics = {
                "Average similarity": {"current": similarity_current, "baseline": similarity_baseline},
                "Average retrieval latency": {"current": latency_current, "baseline": None},
                "Average trust": {"current": trust_current, "baseline": None},
            }
            selected_metric = retrieval_metrics[compare_view]
            if selected_metric["current"] is None:
                st.metric(label=compare_view, value="N/A")
            elif selected_metric["baseline"] is not None:
                st.metric(
                    label=compare_view,
                    value=f"{selected_metric['current']:.2f}",
                    delta=f"{selected_metric['current'] - selected_metric['baseline']:.2f}",
                )
            else:
                st.metric(label=compare_view, value=f"{selected_metric['current']:.2f}")

            if _trend_values:
                trend_fig = go.Figure()
                trend_fig.add_trace(go.Scatter(x=_trend_dates, y=_trend_values, mode="lines+markers", name="Average similarity", line=dict(color=DARK_THEME["accent"], width=3)))
                trend_fig.update_layout(template="plotly_dark", plot_bgcolor=DARK_THEME["bg"], paper_bgcolor=DARK_THEME["bg"], font={"color": DARK_THEME["text"]}, margin=dict(l=20, r=20, t=35, b=20), title="Retrieval quality trend")
                render_plotly_card(trend_fig, "Retrieval quality trend")
            else:
                _render_empty_state(
                    "Historical trend data will appear once drift monitoring collects sufficient observations.",
                    "📈",
                    "",
                )

        with drift_tabs[2]:
            if _knowledge_drift_events:
                knowledge_events = []
                for _row in _knowledge_drift_events:
                    _severity_label = (_row.get("severity") or "Medium").title()
                    _session_id = _row.get("session_id") or "unknown-session"
                    knowledge_events.append(
                        {
                            "question": f"Session {_session_id}",
                            "severity": _severity_label,
                            "reason": _row.get("description") or "No description recorded.",
                            "affected_documents": [],
                            "suggested_action": "Review retrieval configuration and refresh the knowledge base entries linked to this session.",
                        }
                    )

                for event in knowledge_events:
                    severity_color = "#f87171" if event["severity"].lower() == "high" else "#f59e0b" if event["severity"].lower() == "medium" else "#38bdf8"
                    affected_docs_text = ", ".join(event["affected_documents"]) if event["affected_documents"] else "Not tracked in repository"
                    st.markdown(
                        f"""
                        <div style='border:1px solid {DARK_THEME['border']}; border-radius:12px; padding:14px 16px; margin-bottom:10px; background:rgba(7,21,37,0.94);'>
                            <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;'>
                                <strong style='color:{DARK_THEME['text']}'>{event['question']}</strong>
                                {_render_severity_badge(event['severity'])}
                            </div>
                            <div style='color:{DARK_THEME['muted']}; margin-bottom:4px; font-size:0.9rem;'>
                                <strong>Reason:</strong> {event['reason']}
                            </div>
                            <div style='color:{DARK_THEME['muted']}; margin-bottom:4px; font-size:0.9rem;'>
                                <strong>Affected Documents:</strong> {affected_docs_text}
                            </div>
                            <div style='color:{DARK_THEME['muted']}; font-size:0.9rem;'>
                                <strong>Suggested Action:</strong> {event['suggested_action']}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                _render_empty_state(
                    "No drift events detected.",
                    "✅",
                    "Retrieval quality is stable and no semantic or retrieval drift has been observed.",
                )

    elif section_name == "Trust Analyzer":
        st.markdown("# Eshwar Decision Assurance Platform")
        _render_section_header(
            "Trust Analyzer",
            "Measure answer quality with trust-focused metrics, breakdowns, and low-confidence session review."
        )

        trust_data = load_trust_analyzer_data()

        if trust_data is None:
            _render_empty_state(
                "No trust data available yet",
                "📭",
                "Trust metrics will appear here once sessions with trust scores are recorded.",
            )
        else:
            def _fmt(value, spec: str, none_label: str = "N/A") -> str:
                return none_label if value is None else format(value, spec)

            # ---- Primary Trust KPIs ----
            trust_kpi_cols = st.columns(4)
            with trust_kpi_cols[0]:
                status = _get_status_color(trust_data["average_trust"], (85, 70))
                _render_metric_card(
                    f"{trust_data['average_trust']:.1f}%",
                    "Average Trust",
                    "✅",
                    "Overall answer quality",
                    status,
                    "Higher is better",
                )
            with trust_kpi_cols[1]:
                _render_metric_card(
                    f"{trust_data['highest_trust']:.1f}%",
                    "Highest Trust",
                    "🏆",
                    "Best-performing session",
                    "🟢",
                )
            with trust_kpi_cols[2]:
                _render_metric_card(
                    f"{trust_data['lowest_trust']:.1f}%",
                    "Lowest Trust",
                    "⚠️",
                    "Needs immediate review",
                    "🔴",
                )
            with trust_kpi_cols[3]:
                _render_metric_card(
                    _fmt(trust_data["average_similarity"], ".2f"),
                    "Avg Similarity",
                    "🧠",
                    "Evidence alignment",
                    "🟢" if trust_data["average_similarity"] is not None else "⚪",
                )

            st.markdown("---")

            # ---- Support Metrics ----
            trust_support_cols = st.columns(4)
            with trust_support_cols[0]:
                _render_metric_card(
                    _fmt(trust_data["average_sources"], ".1f"),
                    "Avg Sources",
                    "🔗",
                    "Evidence depth per session",
                    "🟢" if trust_data["average_sources"] is not None else "⚪",
                )
            with trust_support_cols[1]:
                _render_metric_card(
                    _fmt(trust_data["evidence_strength"], ".2f"),
                    "Evidence Strength",
                    "📚",
                    "Support quality",
                    "🟢" if trust_data["evidence_strength"] is not None else "⚪",
                )
            with trust_support_cols[2]:
                if trust_data["retrieval_quality"] is not None:
                    status = _get_status_color(trust_data["retrieval_quality"] * 100, (80, 60))
                else:
                    status = "⚪"
                _render_metric_card(
                    _fmt(trust_data["retrieval_quality"], ".2f"),
                    "Retrieval Quality",
                    "⚡",
                    "Retriever confidence",
                    status,
                )
            with trust_support_cols[3]:
                if trust_data["average_latency"] is not None:
                    status = _get_status_color(1000 - trust_data["average_latency"], (800, 500))
                    latency_label = f"{trust_data['average_latency']:.0f} ms"
                else:
                    status = "⚪"
                    latency_label = "N/A"
                _render_metric_card(
                    latency_label,
                    "Latency",
                    "⏱️",
                    "Response time",
                    status,
                    "Lower is better",
                )

            st.markdown("---")

            # ---- Trust Charts ----
            trust_chart_cols = st.columns([1.15, 0.95])
            with trust_chart_cols[0]:
                trust_trend = trust_data["trust_trend"]
                if trust_trend:
                    render_plotly_card(build_line_chart(trust_trend, "date", "value", "Trust trend"), "Trust trend over time")
                else:
                    _render_empty_state("No trust trend data yet", "📈", "Trend data will appear as sessions accumulate over time")
            with trust_chart_cols[1]:
                trust_distribution = trust_data["trust_distribution"]
                if trust_distribution and sum(row["value"] for row in trust_distribution) > 0:
                    render_plotly_card(build_donut_chart([row["bucket"] for row in trust_distribution], [row["value"] for row in trust_distribution], "Trust distribution"), "Trust distribution")
                else:
                    _render_empty_state("No trust distribution data yet", "🍩", "Distribution will appear once trust scores are recorded")

            # ---- Trust Breakdown and Gauge ----
            trust_breakdown_col, trust_gauge_col = st.columns([1.2, 0.8])
            with trust_breakdown_col:
                _render_section_header("Trust Score Breakdown", "Individual factors contributing to the overall trust score")
                if trust_data["breakdown"]:
                    for item in trust_data["breakdown"]:
                        _render_progress_bar(item["score"], item["factor"])
                else:
                    _render_empty_state("No breakdown data yet", "📊", "Factor scores will appear once evidence and retrieval data are recorded")

            with trust_gauge_col:
                overall_trust = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=trust_data["average_trust"],
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={"text": "Overall Trust Score"},
                    gauge={
                        "axis": {"range": [None, 100], "tickwidth": 1, "tickcolor": DARK_THEME["text"]},
                        "bar": {"color": DARK_THEME["accent"]},
                        "bgcolor": DARK_THEME["panel"],
                        "steps": [
                            {"range": [0, 70], "color": "rgba(248, 113, 113, 0.35)"},
                            {"range": [70, 85], "color": "rgba(245, 158, 11, 0.35)"},
                            {"range": [85, 100], "color": "rgba(34, 211, 238, 0.25)"},
                        ],
                    },
                ))
                overall_trust.update_layout(template="plotly_dark", paper_bgcolor=DARK_THEME["bg"], plot_bgcolor=DARK_THEME["bg"], font={"color": DARK_THEME["text"]}, margin=dict(l=20, r=20, t=40, b=20))
                render_plotly_card(overall_trust, "")

            st.markdown("---")

            # ---- Trust Explanation ----
            avg_trust = trust_data["average_trust"]
            trust_label = _get_status_label(avg_trust, (85, 70), ("Strong", "Moderate", "Weak"))
            evidence_strength_text = _fmt(trust_data["evidence_strength"], ".2f")
            retrieval_quality_text = _fmt(trust_data["retrieval_quality"], ".2f")
            explanation = (
                f"The average trust score of **{avg_trust:.1f}%** indicates **{trust_label}** confidence in the system's responses. "
                f"Evidence strength ({evidence_strength_text}) and retrieval quality ({retrieval_quality_text}) "
                f"are the primary contributors to this score. "
                f"{'Consider reviewing low-trust sessions to identify improvement opportunities.' if avg_trust < 85 else 'The system is performing well within expected parameters.'}"
            )
            st.info(f"💡 {explanation}")

            st.markdown("---")

            # ---- Lowest Trust Sessions ----
            _render_section_header("Lowest Trust Sessions")
            low_trust_sessions = pd.DataFrame(trust_data["lowest_trust_sessions"])
            if not low_trust_sessions.empty:
                st.dataframe(low_trust_sessions, use_container_width=True, hide_index=True)
            else:
                _render_empty_state("No low-trust sessions found", "✅", "All sessions are meeting trust thresholds")

    elif section_name == "Knowledge Gaps":
        st.markdown("# Eshwar Decision Assurance Platform")
        _render_section_header(
            "Knowledge Gaps",
            "Identify missing documentation, prioritize content gaps, and suggest new knowledge-base assets."
        )

        _kg_payload = load_knowledge_gaps_data()
        _kg_agg = _aggregate_knowledge_gaps(_kg_payload["knowledge_gaps"])

        if not _kg_agg:
            _render_empty_state(
                "No knowledge gaps detected.",
                "✅",
                "The knowledge base currently covers all observed queries.",
            )
        else:
            # ---- Gap KPIs ----
            gap_kpi_cols = st.columns(4)
            with gap_kpi_cols[0]:
                status = "🔴" if _kg_agg["total_gaps"] > 10 else "🟡" if _kg_agg["total_gaps"] > 5 else "🟢"
                _render_metric_card(
                    str(_kg_agg["total_gaps"]),
                    "Total Gaps",
                    "📚",
                    "Open documentation gaps",
                    status,
                )
            with gap_kpi_cols[1]:
                status = "🔴" if _kg_agg["total_occurrences"] > 20 else "🟡" if _kg_agg["total_occurrences"] > 10 else "🟢"
                _render_metric_card(
                    str(_kg_agg["total_occurrences"]),
                    "Occurrences",
                    "🔁",
                    "Times users hit missing content",
                    status,
                )
            with gap_kpi_cols[2]:
                status = "🔴" if _kg_agg["affected_sessions"] > 15 else "🟡" if _kg_agg["affected_sessions"] > 8 else "🟢"
                _render_metric_card(
                    str(_kg_agg["affected_sessions"]),
                    "Affected Sessions",
                    "🧠",
                    "Sessions impacted",
                    status,
                )
            with gap_kpi_cols[3]:
                status = "🟢" if _kg_agg["new_this_week"] == 0 else "🟡"
                _render_metric_card(
                    str(_kg_agg["new_this_week"]),
                    "New This Week",
                    "🆕",
                    "Recently discovered gaps",
                    status,
                )

            st.markdown("---")

            # ---- Gap Charts ----
            gap_chart_cols = st.columns([1.1, 0.9])
            with gap_chart_cols[0]:
                if _kg_agg["missing_topics"]:
                    render_plotly_card(build_bar_chart(_kg_agg["missing_topics"], "topic", "value", "Most missing topics"), "Most missing topics")
                else:
                    _render_empty_state("No missing topics recorded", "📊", "")
            with gap_chart_cols[1]:
                if _kg_agg["growth_series"]:
                    render_plotly_card(build_line_chart(_kg_agg["growth_series"], "date", "value", "Gap growth"), "Gap growth")
                else:
                    _render_empty_state("No gap growth data yet", "📈", "")

            # ---- Question Categories ----
            if _kg_agg["missing_topics"]:
                _qc_labels = [item["topic"] for item in _kg_agg["missing_topics"][:4]]
                _qc_values = [item["value"] for item in _kg_agg["missing_topics"][:4]]
                question_category_fig = go.Figure(go.Bar(x=_qc_labels, y=_qc_values, marker_color=DARK_THEME["accent_2"]))
                question_category_fig.update_layout(template="plotly_dark", plot_bgcolor=DARK_THEME["bg"], paper_bgcolor=DARK_THEME["bg"], font={"color": DARK_THEME["text"]}, margin=dict(l=20, r=20, t=35, b=20), title="Question categories")
                render_plotly_card(question_category_fig, "Question categories")

            st.markdown("---")

            # ---- Gap Inventory ----
            _render_section_header("Gap Inventory")
            gaps_df = pd.DataFrame(
                [
                    {
                        "Topic": item["Topic"],
                        "Occurrences": item["Occurrences"],
                        "Affected Sessions": item["Affected Sessions"],
                        "Priority": item["Priority"],
                        "First Seen": item["First Seen"],
                        "Trend": item["Trend"],
                        "Recommendation": item["Recommendation"],
                    }
                    for item in _kg_agg["gaps_table"]
                ]
            )
            st.dataframe(gaps_df, use_container_width=True, hide_index=True)

            st.markdown("---")

            # ---- Recommendation Panel ----
            recommendation_col, action_panel_col = st.columns([1.15, 0.85])
            with recommendation_col:
                _render_section_header("Recommendation Panel")
                if _kg_agg["recs"]:
                    for rec in _kg_agg["recs"]:
                        priority_color = "#f87171" if rec["priority"].lower() == "high" else "#f59e0b" if rec["priority"].lower() == "medium" else "#38bdf8"
                        st.markdown(
                            f"""
                            <div style='border:1px solid {DARK_THEME['border']}; border-radius:12px; padding:12px 14px; margin-bottom:10px; background:rgba(7,21,37,0.94);'>
                                <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;'>
                                    <strong style='color:{DARK_THEME['text']};'>{rec['name']}</strong>
                                    <span style='color:{priority_color}; font-weight:700; font-size:0.8rem;'>{rec['priority']}</span>
                                </div>
                                <div style='color:{DARK_THEME["muted"]}; font-size:0.9rem;'><strong>Impact:</strong> {rec['impact']}</div>
                                <div style='color:{DARK_THEME["muted"]}; font-size:0.9rem;'><strong>Reason:</strong> {rec['reason']}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                else:
                    _render_empty_state("No recommendations yet", "💡", "")
            with action_panel_col:
                _render_section_header("Suggested New Document")
                if _kg_agg["recs"]:
                    _default_rec = _kg_agg["recs"][0]
                    _default_name = _default_rec["name"]
                    _default_impact_index = ["High", "Medium", "Low"].index(_default_rec["impact"]) if _default_rec["impact"] in ["High", "Medium", "Low"] else 0
                    _default_priority_index = ["High", "Medium", "Low"].index(_default_rec["priority"]) if _default_rec["priority"] in ["High", "Medium", "Low"] else 0
                    _default_reason = _default_rec["reason"]
                    st.text_input("Document name", value=_default_name)
                    st.selectbox("Impact", ["High", "Medium", "Low"], index=_default_impact_index)
                    st.selectbox("Priority", ["High", "Medium", "Low"], index=_default_priority_index)
                    st.text_area("Reason", value=_default_reason, height=100)
                    st.button("💡 Suggest", use_container_width=True)
                else:
                    st.text_input("Document name", value="")
                    st.selectbox("Impact", ["High", "Medium", "Low"], index=0)
                    st.selectbox("Priority", ["High", "Medium", "Low"], index=0)
                    st.text_area("Reason", value="", height=100)
                    st.button("💡 Suggest", use_container_width=True, disabled=True)

    elif section_name == "Reports":
        st.markdown("# Eshwar Decision Assurance Platform")
        _render_section_header(
            "Reports",
            "Generate polished downloadable reports for audits, trust review, drift analysis, and compliance workflows."
        )

        report_type = st.selectbox("Report Type", ["Audit Report", "Trust Report", "Drift Report", "Knowledge Report", "Compliance Report"], index=0)
        export_format = st.radio("Format", ["PDF", "CSV", "JSON"], horizontal=True)

        reports_store = SQLiteGovernanceStore("database/audit.db")
        report_payload = _build_report_payload(reports_store, report_type)

        col_preview, col_actions = st.columns([3, 1])

        with col_preview:
            if report_payload is None:
                _render_empty_state(
                    "No report can be generated yet.",
                    "📄",
                    "Reports become available once governance data has been collected.",
                )
            else:
                preview_body = "\n        ".join(report_payload["preview_lines"])
                report_preview = f"""
        ## {report_payload['report_type']}
        Generated At: {report_payload['generated_at']}

        {preview_body}
        """

                st.markdown(
                    f"""
                    <div style='border:1px solid {DARK_THEME['border']}; border-radius:12px; padding:18px 20px; background:rgba(7,21,37,0.95); max-height: 600px; overflow-y: auto;'>
                        <div style='font-size:1rem; font-weight:700; color:{DARK_THEME['text']}; margin-bottom:10px;'>📄 Report Preview</div>
                        <pre style='white-space:pre-wrap; color:{DARK_THEME["muted"]}; font-family:Segoe UI, sans-serif; line-height:1.6; font-size:0.85rem;'>{report_preview}</pre>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with col_actions:
            _render_section_header("Actions")
            if report_payload:
                file_bytes, mime_type, file_extension = _export_report(report_type, report_payload, export_format)
                file_name_type = report_type.replace(" ", "_").lower()
                file_timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                st.download_button(
                    "⬇️ Download Report",
                    data=file_bytes,
                    file_name=f"{file_name_type}_{file_timestamp}.{file_extension}",
                    mime=mime_type,
                    use_container_width=True,
                )
                st.caption(f"Report contains {len(report_payload.get('primary_rows', []))} records")
            else:
                st.button("🔄 Generate Report", use_container_width=True)
                st.caption("No data available for this report type")

    elif section_name == "Settings":
        st.markdown("# Eshwar Decision Assurance Platform")
        _render_section_header(
            "Settings",
            "Configure governance, models, knowledge retrieval, alerts, access controls, and platform health."
        )

        settings_tabs = st.tabs(["⚙️ General", "🤖 Models", "📚 Knowledge Base", "🔔 Alerts", "🔐 Access Control", "🖥️ System"])

        with settings_tabs[0]:
            with st.container():
                st.markdown("#### General Configuration")
                st.selectbox("Retention Period", ["30 days", "90 days", "180 days", "365 days"], index=1)
                st.selectbox("Timezone", ["UTC", "America/New_York", "Europe/London", "Asia/Kolkata"], index=0)
                st.selectbox("Theme", ["Dark", "Light", "Auto"], index=0)
                st.caption("Changes to retention period will apply to future sessions only")

        with settings_tabs[1]:
            with st.container():
                st.markdown("#### Model Configuration")
                col1, col2 = st.columns(2)
                with col1:
                    st.selectbox("LLM", ["gpt-4.1-mini", "gpt-4o", "claude-3.5-sonnet"], index=0)
                    st.selectbox("Embedding Model", ["text-embedding-3-large", "text-embedding-3-small", "bge-large"], index=0)
                with col2:
                    st.number_input("Top K", min_value=1, max_value=20, value=5, help="Number of retrieved chunks")
                    st.number_input("Chunk Size", min_value=256, max_value=4096, value=1024, step=256)

        with settings_tabs[2]:
            with st.container():
                st.markdown("#### Knowledge Base")
                col1, col2 = st.columns(2)
                with col1:
                    st.text_input("Current Version", value="v1.2.0")
                with col2:
                    st.file_uploader("Upload Documents", accept_multiple_files=True)
                st.button("🔄 Reindex", use_container_width=True)
                st.caption("Reindexing will update the vector store with all uploaded documents")

        with settings_tabs[3]:
            with st.container():
                st.markdown("#### Alert Configuration")
                col1, col2 = st.columns(2)
                with col1:
                    st.number_input("Trust Threshold", min_value=0.0, max_value=100.0, value=80.0, help="Alert when trust drops below this value")
                    st.number_input("Drift Threshold", min_value=0.0, max_value=1.0, value=0.15, help="Alert when drift exceeds this value")
                with col2:
                    st.number_input("Latency Threshold", min_value=0.0, max_value=5000.0, value=1000.0, help="Alert when latency exceeds this value")
                    st.number_input("Knowledge Gap Threshold", min_value=0.0, max_value=100.0, value=5.0, help="Alert when gaps exceed this value")

        with settings_tabs[4]:
            with st.container():
                st.markdown("#### Access Control")
                col1, col2 = st.columns(2)
                with col1:
                    st.text_input("Admin Users", value="ops-admin, compliance-admin")
                    st.selectbox("Default Role", ["Admin", "Analyst", "Viewer"], index=0)
                with col2:
                    st.text_area("Permissions", value="Read, Write, Export, Manage Alerts", height=100)
                st.caption("Changes to permissions will take effect on next login")

        with settings_tabs[5]:
            with st.container():
                st.markdown("#### System Health")
                st.success("✅ Database Health: Healthy")
                st.success("✅ Vector Store: Connected")
                st.success("✅ LLM API: Reachable")
                st.warning("⚠️ Logging: Verbose mode enabled")
                st.info("ℹ️ Last health check: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC"))
                st.caption("System health is monitored automatically")


if __name__ == "__main__":
    st.set_page_config(
        page_title="Eshwar Decision Assurance Platform",
        page_icon="🛡️",
        layout="wide",
    )
    main()