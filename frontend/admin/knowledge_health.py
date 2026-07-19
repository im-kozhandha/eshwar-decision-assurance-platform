"""Knowledge health analytics page for the Eshwar Decision Assurance Platform."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from frontend.admin.components import DARK_THEME, build_bar_chart, build_donut_chart, build_line_chart, render_kpi_card, render_plotly_card
from database.sqlite_store import SQLiteGovernanceStore

st.set_page_config(page_title="Eshwar DAP Knowledge Health", page_icon="📚", layout="wide")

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
    st.markdown("Knowledge Health")
    st.sidebar.link_button("Overview", "frontend/admin/admin.py")
    st.sidebar.link_button("Sessions", "frontend/admin/sessions.py")
    st.sidebar.link_button("Decision Replay", "frontend/admin/replay.py")
    st.sidebar.link_button("Knowledge Health", "frontend/admin/knowledge_health.py")
    st.sidebar.link_button("Drift Monitor", "#")
    st.sidebar.link_button("Trust Analyzer", "#")
    st.sidebar.link_button("Knowledge Gaps", "#")
    st.sidebar.link_button("Reports", "#")
    st.sidebar.link_button("Settings", "#")

st.title("📚 Knowledge Health")
st.caption("Understand how healthy and well-utilized your knowledge base is")

MOCK_DOCUMENTS = [
    {"document": "motor-overheating.md", "category": "Motor Fault", "retrieval_count": 42, "average_similarity": 0.91, "average_trust": 94.2, "last_retrieved": "2026-07-13 09:12", "status": "Healthy", "health": "Healthy"},
    {"document": "low-water-pressure.md", "category": "Pressure", "retrieval_count": 31, "average_similarity": 0.87, "average_trust": 89.4, "last_retrieved": "2026-07-13 08:40", "status": "Active", "health": "Healthy"},
    {"document": "tank-overflow.md", "category": "Overflow", "retrieval_count": 18, "average_similarity": 0.76, "average_trust": 79.3, "last_retrieved": "2026-07-13 07:08", "status": "Warning", "health": "Warning"},
    {"document": "muddy-water.md", "category": "Water Quality", "retrieval_count": 12, "average_similarity": 0.74, "average_trust": 73.6, "last_retrieved": "2026-07-12 22:15", "status": "Poor", "health": "Poor"},
    {"document": "borewell-drying.md", "category": "Borewell", "retrieval_count": 24, "average_similarity": 0.84, "average_trust": 86.1, "last_retrieved": "2026-07-13 07:52", "status": "Active", "health": "Warning"},
]


def _status_for_similarity(similarity: float) -> str:
    if similarity >= 0.85:
        return "Healthy"
    if similarity >= 0.75:
        return "Active"
    return "Warning"


@st.cache_data(ttl=30)
def load_knowledge_documents() -> list[dict]:
    """Build knowledge health rows from the repository, falling back to mock data."""
    store = SQLiteGovernanceStore("database/audit.db")

    documents = store.get_document_statistics()
    if not documents:
        return MOCK_DOCUMENTS

    metrics = store.get_dashboard_metrics()
    average_trust = metrics.get("average_trust")
    average_trust_value = round(average_trust, 1) if average_trust is not None else 0.0

    rows: list[dict] = []
    for doc in documents:
        similarity = doc.get("average_similarity")
        similarity_value = float(similarity) if similarity is not None else 0.0
        status = _status_for_similarity(similarity_value)
        rows.append(
            {
                "document": doc.get("document_name") or "unknown",
                "category": "Unknown",
                "retrieval_count": int(doc.get("retrieval_count") or 0),
                "average_similarity": similarity_value,
                "average_trust": average_trust_value,
                "last_retrieved": doc.get("last_retrieved") or "",
                "status": status,
                "health": status,
            }
        )
    return rows


document_rows = load_knowledge_documents()
knowledge_df = pd.DataFrame(document_rows)

#store = SQLiteGovernanceStore("database/audit.db")
#dashboard_metrics = store.get_dashboard_metrics()

weak_documents = int((knowledge_df["average_similarity"] < 0.75).sum())
unused_documents = int((knowledge_df["retrieval_count"] == 0).sum())
most_retrieved_row = knowledge_df.sort_values("retrieval_count", ascending=False).iloc[0]
most_retrieved = most_retrieved_row["document"]
avg_retrieval_count = knowledge_df["retrieval_count"].mean()
avg_similarity = knowledge_df["average_similarity"].mean()

kpi_cols = st.columns(6)
with kpi_cols[0]:
    render_kpi_card("Total Documents", len(knowledge_df), "📄", "Indexed knowledge assets", "Stable")
with kpi_cols[1]:
    render_kpi_card("Avg Similarity", f"{avg_similarity:.2f}", "🎯", "Mean retrieval relevance", "Strong")
with kpi_cols[2]:
    render_kpi_card("Avg Retrieval Count", f"{avg_retrieval_count:.1f}", "🔁", "Average uses per document", "Balanced")
with kpi_cols[3]:
    render_kpi_card("Unused Documents", unused_documents, "🧹", "No recent retrievals", "Needs cleanup")
with kpi_cols[4]:
    render_kpi_card("Weak Documents", weak_documents, "⚠️", "Low similarity or trust", "Review")
with kpi_cols[5]:
    render_kpi_card("Most Retrieved", most_retrieved, "🔥", "Highest retrieval volume", "Top asset")

chart_left, chart_right = st.columns(2)
with chart_left:
    top_docs = knowledge_df.sort_values("retrieval_count", ascending=False)[["document", "retrieval_count"]].head(5)
    top_docs_rows = [{"document": row["document"], "value": int(row["retrieval_count"])} for _, row in top_docs.iterrows()]
    render_plotly_card(build_bar_chart(top_docs_rows, "document", "value", "Top retrieved documents"), "Top retrieved documents")
with chart_right:
    least_docs = knowledge_df.sort_values("retrieval_count", ascending=True)[["document", "retrieval_count"]].head(5)
    least_docs_rows = [{"document": row["document"], "value": int(row["retrieval_count"])} for _, row in least_docs.iterrows()]
    render_plotly_card(build_bar_chart(least_docs_rows, "document", "value", "Least retrieved documents"), "Least retrieved documents")

chart_bottom_left, chart_bottom_right = st.columns(2)
with chart_bottom_left:
    usage_distribution = knowledge_df[["document", "retrieval_count"]]
    usage_rows = [{"document": row["document"], "value": int(row["retrieval_count"])} for _, row in usage_distribution.iterrows()]
    render_plotly_card(build_donut_chart([row["document"] for row in usage_rows], [row["value"] for row in usage_rows], "Document usage distribution"), "Document usage distribution")
with chart_bottom_right:
    similarity_distribution = knowledge_df[["document", "average_similarity"]]
    similarity_rows = [{"document": row["document"], "value": float(row["average_similarity"])} for _, row in similarity_distribution.iterrows()]
    render_plotly_card(build_bar_chart(similarity_rows, "document", "value", "Similarity distribution"), "Similarity distribution")

st.markdown("### Knowledge Base Table")
st.dataframe(
    knowledge_df[["document", "category", "retrieval_count", "average_similarity", "average_trust", "last_retrieved", "status", "health"]],
    use_container_width=True,
    hide_index=True,
    column_config={
        "average_similarity": st.column_config.NumberColumn("Average Similarity", format="%.2f"),
        "average_trust": st.column_config.NumberColumn("Average Trust", format="%.1f"),
    },
)

st.markdown("### Recommendations")
rec_cols = st.columns(2)
with rec_cols[0]:
    st.info("• Merge overlapping documents such as motor-overheating and electricity-overconsumption into a clearer combined article.")
    st.info("• Split long documents into narrower topic-specific sections to improve retrieval precision.")
with rec_cols[1]:
    st.warning("• Delete unused documents that have not been retrieved in the past 7 days.")
    st.warning("• Create missing documents for recurring pressure and water quality issues.")