"""Sessions management page for the Eshwar Decision Assurance Platform."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from frontend.admin.components import DARK_THEME

st.set_page_config(page_title="Eshwar DAP Sessions", page_icon="🧵", layout="wide")

st.markdown(
    f"""
    <style>
    .stApp {{ background: linear-gradient(135deg, {DARK_THEME['bg']} 0%, #081325 100%); color: {DARK_THEME['text']}; }}
    .block-container {{ padding-top: 1rem; padding-bottom: 3rem; }}
    .stSidebar {{ background: rgba(7, 21, 37, 0.96); border-right: 1px solid {DARK_THEME['border']}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 🛡️ Eshwar DAP")
    st.markdown("Sessions & Conversation Audit")
    st.sidebar.link_button("Overview", "frontend/admin/admin.py")
    st.sidebar.link_button("Sessions", "frontend/admin/sessions.py")
    st.sidebar.link_button("Decision Replay", "#")
    st.sidebar.link_button("Knowledge Health", "#")
    st.sidebar.link_button("Drift Monitor", "#")
    st.sidebar.link_button("Trust Analyzer", "#")
    st.sidebar.link_button("Knowledge Gaps", "#")
    st.sidebar.link_button("Reports", "#")
    st.sidebar.link_button("Settings", "#")

st.title("🧵 Sessions")
st.caption("Search, filter, and inspect every conversation with full audit context")

mock_rows = [
    {
        "session_id": "sess-1001",
        "timestamp": "2026-07-13 09:12:00",
        "question": "Why is my motor overheating?",
        "intent": "Motor Fault",
        "trust_score": 94.2,
        "latency": 312,
        "status": "Resolved",
        "knowledge_gap": "No",
        "pii": "Yes",
        "user_id": "ops-team-01",
        "document_used": "motor-overheating.md",
        "similarity": 0.91,
    },
    {
        "session_id": "sess-1002",
        "timestamp": "2026-07-13 08:40:00",
        "question": "Why is water pressure low after the pump startup?",
        "intent": "Pressure Issue",
        "trust_score": 81.4,
        "latency": 487,
        "status": "Needs Review",
        "knowledge_gap": "Yes",
        "pii": "No",
        "user_id": "pm-team-02",
        "document_used": "low-water-pressure.md",
        "similarity": 0.78,
    },
    {
        "session_id": "sess-1003",
        "timestamp": "2026-07-13 07:52:00",
        "question": "Is the borewell drying out?",
        "intent": "Borewell Health",
        "trust_score": 88.7,
        "latency": 264,
        "status": "Resolved",
        "knowledge_gap": "No",
        "pii": "No",
        "user_id": "ops-team-04",
        "document_used": "borewell-drying.md",
        "similarity": 0.87,
    },
    {
        "session_id": "sess-1004",
        "timestamp": "2026-07-13 07:08:00",
        "question": "Why does my tank overflow daily?",
        "intent": "Overflow",
        "trust_score": 76.3,
        "latency": 602,
        "status": "Escalated",
        "knowledge_gap": "Yes",
        "pii": "Yes",
        "user_id": "ops-team-07",
        "document_used": "tank-overflow.md",
        "similarity": 0.74,
    },
    {
        "session_id": "sess-1005",
        "timestamp": "2026-07-12 22:15:00",
        "question": "What should I do about muddy water?",
        "intent": "Water Quality",
        "trust_score": 92.6,
        "latency": 338,
        "status": "Resolved",
        "knowledge_gap": "No",
        "pii": "No",
        "user_id": "support-11",
        "document_used": "muddy-water.md",
        "similarity": 0.89,
    },
]

session_df = pd.DataFrame(mock_rows)

with st.expander("Top Filters", expanded=True):
    filter_col_1, filter_col_2, filter_col_3, filter_col_4 = st.columns(4)
    with filter_col_1:
        date_range = st.selectbox("Date Range", ["Last 24h", "Last 7 days", "Last 30 days", "All time"], index=1)
    with filter_col_2:
        intent = st.selectbox("Intent", ["All", "Motor Fault", "Pressure Issue", "Borewell Health", "Overflow", "Water Quality"], index=0)
    with filter_col_3:
        trust_score = st.selectbox("Trust Score", ["All", "High (>=90)", "Medium (80-89)", "Low (<80)"], index=0)
    with filter_col_4:
        status = st.selectbox("Status", ["All", "Resolved", "Needs Review", "Escalated"], index=0)

    filter_col_5, filter_col_6, filter_col_7 = st.columns(3)
    with filter_col_5:
        user_id = st.text_input("User ID")
    with filter_col_6:
        document_used = st.text_input("Document Used")
    with filter_col_7:
        similarity_range = st.slider("Similarity Range", 0.0, 1.0, (0.0, 1.0), 0.01)

search_query = st.text_input("Global Search", placeholder="Search question, session ID, user ID, source document")

filtered_df = session_df.copy()
if intent != "All":
    filtered_df = filtered_df[filtered_df["intent"] == intent]
if status != "All":
    filtered_df = filtered_df[filtered_df["status"] == status]
if user_id:
    filtered_df = filtered_df[filtered_df["user_id"].str.contains(user_id, case=False, na=False)]
if document_used:
    filtered_df = filtered_df[filtered_df["document_used"].str.contains(document_used, case=False, na=False)]
if trust_score == "High (>=90)":
    filtered_df = filtered_df[filtered_df["trust_score"] >= 90]
elif trust_score == "Medium (80-89)":
    filtered_df = filtered_df[(filtered_df["trust_score"] >= 80) & (filtered_df["trust_score"] < 90)]
elif trust_score == "Low (<80)":
    filtered_df = filtered_df[filtered_df["trust_score"] < 80]
filtered_df = filtered_df[(filtered_df["similarity"] >= similarity_range[0]) & (filtered_df["similarity"] <= similarity_range[1])]
if search_query:
    searchable = filtered_df.apply(lambda row: " ".join([str(row[col]) for col in ["question", "session_id", "user_id", "document_used"]]), axis=1)
    filtered_df = filtered_df[searchable.str.contains(search_query, case=False, na=False)]

filtered_df = filtered_df.sort_values(by=["trust_score", "latency"], ascending=[False, True]).reset_index(drop=True)

page_size = 50
page_number = st.number_input("Page", min_value=1, max_value=max(1, (len(filtered_df) - 1) // page_size + 1), value=1, step=1)
start_idx = (page_number - 1) * page_size
end_idx = start_idx + page_size
page_df = filtered_df.iloc[start_idx:end_idx]

st.markdown(f"Showing {len(page_df)} of {len(filtered_df)} sessions")

st.dataframe(
    page_df[["session_id", "timestamp", "question", "intent", "trust_score", "latency", "status", "knowledge_gap", "pii", "user_id", "document_used", "similarity"]],
    use_container_width=True,
    hide_index=True,
    column_config={
        "question": st.column_config.TextColumn("Question", width="large"),
        "trust_score": st.column_config.NumberColumn("Trust Score", format="%.1f"),
        "latency": st.column_config.NumberColumn("Latency", format="%.0f ms"),
        "similarity": st.column_config.NumberColumn("Similarity", format="%.2f"),
    },
)

st.caption("Enterprise-ready audit workflows for replay, export, and compliance review")
