"""FastAPI routes for governance and auditing workflows."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel

from database.sqlite_store import SQLiteGovernanceStore
from governance.auditor import DatabaseWriter, DecisionAuditor
from governance.drift_detector import DriftDetector
from governance.summary_generator import SummaryGenerator
from governance.timeline_builder import TimelineBuilder
from governance.trace_collector import TraceCollector
from governance.trust_engine import TrustEngine
from utils.config import get_settings

app = FastAPI(title="Eshwar DAP Governance API")


class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None
    user_id: str | None = None


class FeedbackRequest(BaseModel):
    session_id: str
    rating: int | None = None
    comment: str | None = None


@lru_cache()
def get_store() -> SQLiteGovernanceStore:
    return SQLiteGovernanceStore("database/audit.db")


@lru_cache()
def get_auditor() -> DecisionAuditor:
    settings = get_settings()
    store = get_store()
    return DecisionAuditor(
        settings=settings,
        prompt_version="v1",
        user_id=None,
        trace_collector=None,
        pii_redactor=None,
        trust_engine=TrustEngine(),
        summary_generator=SummaryGenerator(),
        database_writer=DatabaseWriter(store=store),
    )


@app.get("/dashboard")
def dashboard(store: SQLiteGovernanceStore = Depends(get_store)) -> dict[str, Any]:
    sessions = store.conn.execute("SELECT session_id, user_id, created_at FROM sessions ORDER BY created_at DESC LIMIT 20").fetchall()
    traces = store.conn.execute("SELECT COUNT(*) AS count FROM traces").fetchone()[0]
    return {"sessions": [dict(row) for row in sessions], "trace_count": traces}


@app.get("/sessions")
def list_sessions(store: SQLiteGovernanceStore = Depends(get_store)) -> list[dict[str, Any]]:
    rows = store.conn.execute("SELECT session_id, user_id, created_at, updated_at FROM sessions ORDER BY created_at DESC").fetchall()
    return [dict(row) for row in rows]


@app.get("/session/{session_id}")
def get_session(session_id: str, store: SQLiteGovernanceStore = Depends(get_store)) -> dict[str, Any]:
    session = store.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@app.get("/timeline/{session_id}")
def get_timeline(session_id: str, store: SQLiteGovernanceStore = Depends(get_store)) -> dict[str, Any]:
    trace_rows = store.conn.execute("SELECT * FROM traces WHERE session_id = ? ORDER BY created_at DESC LIMIT 1", (session_id,)).fetchall()
    if not trace_rows:
        raise HTTPException(status_code=404, detail="No trace found")
    trace_row = dict(trace_rows[0])
    timeline_builder = TimelineBuilder()
    timeline = []
    if trace_row.get("trace_data"):
        timeline = timeline_builder.build(None) if False else []
    return {"session_id": session_id, "timeline": timeline}


@app.get("/knowledge-gaps")
def get_knowledge_gaps(store: SQLiteGovernanceStore = Depends(get_store)) -> list[dict[str, Any]]:
    rows = store.conn.execute("SELECT * FROM knowledge_gaps ORDER BY created_at DESC").fetchall()
    return [dict(row) for row in rows]


@app.get("/drift")
def get_drift(store: SQLiteGovernanceStore = Depends(get_store)) -> dict[str, Any]:
    detector = DriftDetector()
    rows = store.conn.execute("SELECT * FROM drift_events ORDER BY created_at DESC").fetchall()
    events = [dict(row) for row in rows]
    return detector.build_dashboard_stats(events)


@app.get("/trust")
def get_trust(store: SQLiteGovernanceStore = Depends(get_store)) -> list[dict[str, Any]]:
    rows = store.conn.execute("SELECT * FROM trust_scores ORDER BY created_at DESC").fetchall()
    return [dict(row) for row in rows]


@app.get("/report/{session_id}")
def get_report(session_id: str, store: SQLiteGovernanceStore = Depends(get_store)) -> dict[str, Any]:
    row = store.conn.execute("SELECT * FROM reports WHERE session_id = ? ORDER BY created_at DESC LIMIT 1", (session_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Report not found")
    return dict(row)


@app.post("/chat")
def chat(payload: ChatRequest, auditor: DecisionAuditor = Depends(get_auditor)) -> dict[str, Any]:
    result = auditor.ask(payload.question, session_id=payload.session_id)
    return {"answer": result.get("answer", ""), "sources": result.get("sources", []), "session_id": payload.session_id}


@app.post("/report-feedback")
def report_feedback(payload: FeedbackRequest, store: SQLiteGovernanceStore = Depends(get_store)) -> dict[str, Any]:
    store.create_session(session_id=payload.session_id)
    feedback_id = store.conn.execute(
        "INSERT INTO feedback (session_id, rating, comment, created_at) VALUES (?, ?, ?, ?)",
        (payload.session_id, payload.rating, payload.comment, store._now()),
    ).lastrowid
    store.conn.commit()
    return {"feedback_id": feedback_id, "session_id": payload.session_id}


__all__ = ["app"]
