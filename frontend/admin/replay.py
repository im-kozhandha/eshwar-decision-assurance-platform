"""Decision replay page for the Eshwar Decision Assurance Platform."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from frontend.admin.components import DARK_THEME
from database.sqlite_store import SQLiteGovernanceStore

st.set_page_config(page_title="Eshwar DAP Replay", page_icon="🧭", layout="wide")

st.markdown(
    f"""
    <style>
    .stApp {{ background: linear-gradient(135deg, {DARK_THEME['bg']} 0%, #081325 100%); color: {DARK_THEME['text']}; }}
    .block-container {{ padding-top: 1rem; padding-bottom: 3rem; }}
    .stSidebar {{ background: rgba(7, 21, 37, 0.96); border-right: 1px solid {DARK_THEME['border']}; }}
    .timeline-card {{ border:1px solid rgba(56,189,248,0.18); border-radius:16px; padding:14px 16px; margin:8px 0; background:rgba(7,21,37,0.68); }}
    .timeline-badge {{ display:inline-block; padding:4px 8px; border-radius:999px; background:rgba(34,211,238,0.14); color:#7dd3fc; font-size:0.75rem; margin-bottom:6px; }}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 🛡️ Eshwar DAP")
    st.markdown("Decision Replay")
    st.sidebar.link_button("Overview", "frontend/admin/admin.py")
    st.sidebar.link_button("Sessions", "frontend/admin/sessions.py")
    st.sidebar.link_button("Decision Replay", "frontend/admin/replay.py")
    st.sidebar.link_button("Knowledge Health", "#")
    st.sidebar.link_button("Drift Monitor", "#")
    st.sidebar.link_button("Trust Analyzer", "#")
    st.sidebar.link_button("Knowledge Gaps", "#")
    st.sidebar.link_button("Reports", "#")
    st.sidebar.link_button("Settings", "#")

st.title("🧭 Decision Replay")
st.caption("Replay exactly how the AI produced its answer with evidence, prompt, response, and governance context")

session_id = st.text_input("Session ID", value="sess-1001")


@st.cache_data(ttl=30)
def load_replay_payload(sid: str) -> dict:
    """Load session, trace, retrievals, tool calls, and trust score for replay."""
    store = SQLiteGovernanceStore("database/audit.db")

    session = store.get_session(sid)
    trace = store.get_trace_by_session(sid)
    retrievals = store.get_retrievals(sid)
    tool_calls = store.get_tool_calls(sid)
    trust_row = store.get_trust_score(sid)

    return {
        "session": session,
        "trace": trace,
        "retrievals": retrievals,
        "tool_calls": tool_calls,
        "trust_row": trust_row,
    }


payload = load_replay_payload(session_id)
db_session = payload["session"]
db_trace = payload["trace"]
db_retrievals = payload["retrievals"]
db_tool_calls = payload["tool_calls"]
db_trust_row = payload["trust_row"]

has_real_data = db_session is not None

if has_real_data:
    trust_score_value = float(db_trust_row["score"]) if db_trust_row and db_trust_row.get("score") is not None else 0.0
    trace_data = db_trace.get("trace_data") if db_trace else None
    if not isinstance(trace_data, dict):
        trace_data = {}

    session_info = {
        "session_id": db_session.get("session_id", session_id),
        "timestamp": db_session.get("created_at", "—"),
        "user": db_session.get("user_id") or "—",
        "model_version": db_session.get("model_version") or "unknown",
        "embedding_version": db_session.get("embedding_model") or "unknown",
        "prompt_version": db_session.get("prompt_version") or "unknown",
        "knowledge_base_version": db_session.get("knowledge_base_version") or "unknown",
        "trust_score": trust_score_value,
    }

    prompt_text = db_trace.get("prompt") if db_trace else None
    response_text = db_trace.get("response") if db_trace else None

    rag_result = trace_data.get("rag_result") if isinstance(trace_data, dict) else None
    latency_ms = None
    if isinstance(rag_result, dict) and isinstance(rag_result.get("latency_ms"), (int, float)):
        latency_ms = rag_result["latency_ms"]

    retrieved_docs = [
        {
            "document": r.get("document_name") or "unknown",
            "similarity": float(r["similarity_score"]) if r.get("similarity_score") is not None else 0.0,
            "preview": r.get("chunk_text") or "",
        }
        for r in db_retrievals
    ]
else:
    session_info = {
        "session_id": session_id,
        "timestamp": "2026-07-13 09:12:00",
        "user": "ops-team-01",
        "model_version": "gemini-2.0-flash",
        "embedding_version": "text-embedding-3-large",
        "prompt_version": "v1",
        "knowledge_base_version": "kb-2026-07-10",
        "trust_score": 94.2,
    }
    prompt_text = "You are an expert troubleshooting assistant...\nQuestion: Why is my motor overheating?\nEvidence: motor-overheating.md"
    response_text = "The motor is likely overheating because of a combination of overload, poor ventilation, or restricted cooling. Check the current draw, inspect the fan and vents, and verify that the motor is not running beyond its rated load."
    latency_ms = 312
    retrieved_docs = [
        {"document": "motor-overheating.md", "similarity": 0.94, "preview": "Overheating typically occurs when the motor is overloaded or the cooling path is blocked."},
        {"document": "electricity-overconsumption.md", "similarity": 0.82, "preview": "High current draw can be a leading indicator of electrical stress or winding issues."},
    ]
    trace_data = {}

if not has_real_data:
    st.warning(f"No stored session found for '{session_id}'. Showing example replay data.")

st.markdown("### Session Information")
info_cols = st.columns(4)
with info_cols[0]:
    st.metric("Session ID", session_info["session_id"])
with info_cols[1]:
    st.metric("Timestamp", session_info["timestamp"])
with info_cols[2]:
    st.metric("User", session_info["user"])
with info_cols[3]:
    st.metric("Trust Score", f"{session_info['trust_score']:.1f}")

info_cols2 = st.columns(4)
with info_cols2[0]:
    st.metric("Model Version", session_info["model_version"])
with info_cols2[1]:
    st.metric("Embedding Version", session_info["embedding_version"])
with info_cols2[2]:
    st.metric("Prompt Version", session_info["prompt_version"])
with info_cols2[3]:
    st.metric("Knowledge Base", session_info["knowledge_base_version"])

left_col, right_col = st.columns([1.2, 0.8])

with left_col:
    st.markdown("### Decision Timeline")

    if has_real_data:
        first_question = None
        if isinstance(trace_data, dict):
            first_question = trace_data.get("question") or trace_data.get("prompt_input")
        if not first_question:
            first_question = prompt_text or "Question not recorded."

        timeline_events = [("User Question", f"The user asked: {first_question}")]

        if isinstance(trace_data, dict) and trace_data.get("embedding_model"):
            timeline_events.append(("Embedding Generated", f"The question was encoded using {trace_data.get('embedding_model')} for semantic retrieval."))
        else:
            timeline_events.append(("Embedding Generated", "The question was encoded into embeddings for semantic retrieval."))

        if retrieved_docs:
            timeline_events.append(("Vector Search", "The retrieval loop searched the vector index for related evidence."))
            timeline_events.append(("Retrieved Chunks", f"{len(retrieved_docs)} chunk(s) were ranked for use: " + ", ".join(d["document"] for d in retrieved_docs)))
            best = max(retrieved_docs, key=lambda d: d["similarity"])
            timeline_events.append(("Similarity Scores", f"Top similarity of {best['similarity']:.2f} was recorded against '{best['document']}'."))
        else:
            timeline_events.append(("Vector Search", "No retrieval evidence was recorded for this session."))

        for tool_call in db_tool_calls:
            timeline_events.append((f"Tool Call: {tool_call.get('tool_name', 'unknown')}", tool_call.get("output_payload") or "Tool executed with no summarized output."))

        if prompt_text:
            timeline_events.append(("Prompt Built", "A structured prompt was assembled with the retrieved evidence and the original question."))
        if response_text:
            timeline_events.append(("LLM Called", "The model generated a response from the prompt and evidence context."))
            timeline_events.append(("Response Generated", "An answer was produced with a diagnostic explanation."))

        if isinstance(trace_data, dict) and trace_data.get("pii_redacted"):
            timeline_events.append(("PII Redaction", "Sensitive user or contact details were redacted before persistence."))

        if db_trust_row:
            timeline_events.append(("Trust Analysis", f"A trust score of {trust_score_value:.1f} was computed for this session."))

        timeline_events.append(("Stored", "The trace, summary, trust analysis, and payload were stored."))
    else:
        timeline_events = [
            ("User Question", "The user asked: Why is my motor overheating?"),
            ("Embedding Generated", "The question was encoded into embeddings for semantic retrieval."),
            ("Vector Search", "The retrieval loop searched the vector index for related evidence."),
            ("Retrieved Chunks", "A small set of relevant chunks were ranked for use."),
            ("Similarity Scores", "Similarity scores confirmed strong overlap with known motor fault guidance."),
            ("Prompt Built", "A structured prompt was assembled with the retrieved evidence and the original question."),
            ("LLM Called", "The model generated a response from the prompt and evidence context."),
            ("Response Generated", "An answer was produced with a diagnostic explanation."),
            ("PII Redaction", "Sensitive user or contact details were redacted before persistence."),
            ("Summary Generated", "A plain-English audit summary was produced for reviewers."),
            ("Stored", "The trace, summary, trust analysis, and redacted payload were stored."),
        ]

    for step_name, detail in timeline_events:
        with st.expander(step_name, expanded=(step_name == "User Question")):
            st.markdown(f"<div class='timeline-card'><div class='timeline-badge'>{step_name}</div><div>{detail}</div></div>", unsafe_allow_html=True)

with right_col:
    st.markdown("### Evidence Panel")
    for item in retrieved_docs:
        with st.container():
            st.markdown(f"<div class='timeline-card'><strong>{item['document']}</strong><br/>Similarity: {item['similarity']:.2f}<br/>{item['preview']}</div>", unsafe_allow_html=True)
    if not retrieved_docs:
        st.markdown("<div class='timeline-card'>No retrieval evidence recorded for this session.</div>", unsafe_allow_html=True)

    st.markdown("### Prompt Viewer")
    with st.expander("View Prompt", expanded=False):
        st.code(prompt_text or "No prompt recorded for this session.", language="text")

    st.markdown("### LLM Response")
    st.markdown(response_text or "No response recorded for this session.")

    st.markdown("### Decision Summary")
    if has_real_data:
        summary_bits = []
        if retrieved_docs:
            summary_bits.append(f"{len(retrieved_docs)} evidence chunk(s) were used")
        if db_trust_row:
            summary_bits.append(f"trust score of {trust_score_value:.1f}")
        summary_text = (
            "The system relied on " + " and ".join(summary_bits) + " to produce this response."
            if summary_bits
            else "No governance summary is available for this session."
        )
    else:
        summary_text = "The system used strong evidence from the motor knowledge base and produced a high-confidence response with one minor retrieval consideration."
    st.info(summary_text)

    st.markdown("### Trust Score Card")
    if has_real_data and db_trust_row:
        trust_metrics = [
            ("Confidence Level", db_trust_row.get("confidence") or "—"),
            ("Latency", f"{latency_ms:.0f} ms" if latency_ms is not None else "—"),
            ("Overall Trust", f"{trust_score_value:.1f}"),
        ]
    else:
        trust_metrics = [
            ("Evidence Strength", "High"),
            ("Retrieval Quality", "Strong"),
            ("Source Diversity", "Good"),
            ("Latency", f"{latency_ms} ms" if latency_ms is not None else "312 ms"),
            ("Overall Trust", f"{session_info['trust_score']:.1f}"),
        ]
    for label, value in trust_metrics:
        st.metric(label, value)

st.markdown("### Actions")
action_cols = st.columns(4)
with action_cols[0]:
    st.button("Download Report")
with action_cols[1]:
    export_payload = trace_data if has_real_data else {"note": "No trace_data available; example session."}
    st.download_button(
        "Export JSON",
        data=json.dumps(export_payload, indent=2, default=str),
        file_name=f"{session_info['session_id']}_trace.json",
        mime="application/json",
    )
with action_cols[2]:
    st.button("Generate Regulatory Response")
with action_cols[3]:
    st.button("Replay Again")