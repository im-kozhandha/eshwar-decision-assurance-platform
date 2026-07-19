"""Reusable UI components for the admin dashboard."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

DARK_THEME = {
    "bg": "#040b14",
    "panel": "#071525",
    "accent": "#22d3ee",
    "accent_2": "#4f8cff",
    "text": "#f8fbff",
    "muted": "#9bb4c8",
    "border": "rgba(56, 189, 248, 0.2)",
}


def render_kpi_card(title: str, value: str | int, icon: str, subtitle: str, badge: str | None = None) -> None:
    with st.container():
        st.markdown(
            f"""
            <div style="background:linear-gradient(135deg, rgba(7,21,37,0.96), rgba(9,29,49,0.9)); border:1px solid {DARK_THEME['border']}; border-radius:18px; padding:16px 18px; box-shadow:0 10px 30px rgba(0,0,0,0.25); margin-bottom:10px; min-height:112px;">
              <div style="display:flex; justify-content:space-between; align-items:center; color:{DARK_THEME['muted']}; font-size:0.85rem;">{icon} <span>{title}</span></div>
              <div style="font-size:1.8rem; font-weight:700; color:{DARK_THEME['text']}; margin-top:8px;">{value}</div>
              <div style="font-size:0.8rem; color:{DARK_THEME['muted']}; margin-top:8px;">{subtitle}</div>
              {f'<div style="margin-top:8px; color:{DARK_THEME["accent"]}; font-size:0.75rem;">{badge}</div>' if badge else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_plotly_card(fig: Any, title: str) -> None:
    st.markdown(
        f"<div style='padding:6px 2px 12px 2px;'><div style='font-size:1rem; font-weight:700; color:{DARK_THEME['text']}; margin-bottom:8px;'>{title}</div></div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def build_line_chart(data: list[dict[str, Any]], x_key: str, y_key: str, title: str) -> Any:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[row[x_key] for row in data], y=[row[y_key] for row in data], mode="lines+markers", line=dict(color=DARK_THEME["accent"], width=3), marker=dict(size=8, color=DARK_THEME["accent_2"])))
    fig.update_layout(template="plotly_dark", plot_bgcolor=DARK_THEME["bg"], paper_bgcolor=DARK_THEME["bg"], font={"color": DARK_THEME["text"]}, margin=dict(l=20, r=20, t=35, b=20), showlegend=False)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.08)")
    fig.update_layout(title=None)
    return fig


def build_donut_chart(labels: list[str], values: list[int], title: str) -> Any:
    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.6, marker_colors=[DARK_THEME["accent"], DARK_THEME["accent_2"], "#3b82f6", "#0f172a"], textinfo="percent+label")])
    fig.update_layout(template="plotly_dark", paper_bgcolor=DARK_THEME["bg"], plot_bgcolor=DARK_THEME["bg"], font={"color": DARK_THEME["text"]}, margin=dict(l=10, r=10, t=40, b=10), title=None)
    return fig


def build_bar_chart(data: list[dict[str, Any]], x_key: str, y_key: str, title: str) -> Any:
    fig = go.Figure(go.Bar(x=[row[x_key] for row in data], y=[row[y_key] for row in data], marker_color=DARK_THEME["accent_2"], text=[row[y_key] for row in data], textposition="outside"))
    fig.update_layout(template="plotly_dark", plot_bgcolor=DARK_THEME["bg"], paper_bgcolor=DARK_THEME["bg"], font={"color": DARK_THEME["text"]}, margin=dict(l=20, r=20, t=35, b=20), title=None)
    return fig
