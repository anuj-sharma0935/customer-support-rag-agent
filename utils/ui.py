"""
ui.py
-----
Reusable Streamlit rendering helpers so `app.py` stays focused on wiring,
not markup. Every function here renders directly (Streamlit's model) rather
than returning strings, except where a raw HTML snippet is composed for a
single `st.markdown(..., unsafe_allow_html=True)` call.
"""

from __future__ import annotations

from typing import List, Optional

import streamlit as st


def render_hero() -> None:
    st.markdown(
        """
        <div class="gc-hero">
            <h1>Giga &mdash; GigaCorp AI Support Agent</h1>
            <p>
                Ask about shipping, returns, business hours, membership tiers,
                and more. Every answer is grounded in GigaCorp's official
                knowledge base and cited at the source.
            </p>
            <div class="gc-badge-row">
                <span class="gc-badge">⚡ Groq · Llama 3.3 70B</span>
                <span class="gc-badge">🧠 LangGraph Memory</span>
                <span class="gc-badge">📚 FAISS Retrieval</span>
                <span class="gc-badge">🔗 Source-Cited</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_card(
    title: str, rows: List[tuple[str, str, str]]
) -> None:
    """
    Render a status card.

    Args:
        title: Card heading.
        rows: List of (label, value_text, dot_class) where dot_class is one
            of "ok", "warn", "err".
    """
    rows_html = "".join(
        f"""
        <div class="gc-status-row">
            <span class="gc-status-label">{label}</span>
            <span class="gc-status-value">
                <span class="gc-dot {dot_class}"></span>{value}
            </span>
        </div>
        """
        for label, value, dot_class in rows
    )
    st.markdown(
        f'<div class="gc-card"><h4>{title}</h4>{rows_html}</div>',
        unsafe_allow_html=True,
    )


def render_metric_grid(metrics: List[tuple[str, str]]) -> None:
    """Render up to 3 metric tiles in a row. metrics = [(value, label), ...]"""
    tiles = "".join(
        f'<div class="gc-metric"><div class="val">{value}</div>'
        f'<div class="lbl">{label}</div></div>'
        for value, label in metrics
    )
    st.markdown(f'<div class="gc-metric-grid">{tiles}</div>', unsafe_allow_html=True)


def render_user_bubble(text: str) -> None:
    st.markdown(
        f"""
        <div class="gc-bubble-row user">
            <div class="gc-bubble-user">{text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_assistant_bubble(text: str, citations: Optional[List[str]] = None) -> None:
    chips = ""
    if citations:
        chips = "<div>" + "".join(
            f'<span class="gc-citation-chip">📄 {c}</span>' for c in citations
        ) + "</div>"
    st.markdown(
        f"""
        <div class="gc-bubble-row assistant">
            <div class="gc-bubble-assistant">{text}{chips}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_typing_indicator() -> None:
    st.markdown(
        """
        <div class="gc-bubble-row assistant">
            <div class="gc-typing"><span></span><span></span><span></span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_alert(message: str, level: str = "info") -> None:
    """level: 'info' | 'warning' | 'error'"""
    icon = {"info": "ℹ️", "warning": "⚠️", "error": "🚫"}.get(level, "ℹ️")
    st.markdown(
        f'<div class="gc-alert {level}">{icon} {message}</div>',
        unsafe_allow_html=True,
    )


def render_divider() -> None:
    st.markdown('<hr class="gc-divider" />', unsafe_allow_html=True)


def citation_label(source: dict) -> str:
    return f"{source['source']} · p.{source['page']} · chunk {source['chunk_id']}"
