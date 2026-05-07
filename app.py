"""
AI Predictive Trend Intelligence System
Intelligent Market Forecasting and Opportunity Detection Platform
"""

import json
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from agents import (
    INDUSTRIES,
    MarketIntelligenceAgent,
    generate_comparison_pdf,
    generate_pdf_report,
)

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="📈 AI Trend Analyser",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CUSTOM CSS  (Light-skin, warm & friendly) ───────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Background ── */
.stApp {
    background: linear-gradient(135deg, #f0f4ff 0%, #fafbff 50%, #f5f0ff 100%);
    color: #1e293b;
}

/* ── Sidebar Main ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #f8faff 100%) !important;
    border-right: 1px solid #dde3f5;
    box-shadow: 2px 0 12px rgba(99,102,241,0.07);
}

/* Sidebar text only */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div {
    color: #374151 !important;
}

/* Selectbox dropdown main box */
[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 1px solid #d1d5db !important;
    border-radius: 12px !important;
    color: #111827 !important;
    padding-left: 32px !important;
    position: relative;
}

/* Blue dot indicator inside selected navigation box */
[data-testid="stSidebar"] div[data-baseweb="select"] > div::before {
    content: "";
    position: absolute;
    left: 12px;
    top: 50%;
    transform: translateY(-50%);
    width: 8px;
    height: 8px;
    background: #6366f1;
    border-radius: 50%;
    box-shadow: 0 0 8px rgba(99,102,241,0.35);
}

/* Selected text inside selectbox */
[data-testid="stSidebar"] div[data-baseweb="select"] span {
    color: #111827 !important;
    font-weight: 500;
}

/* Dropdown popup menu */
ul[role="listbox"] {
    background: #ffffff !important;
    border: 1px solid #e5e7eb !important;
    border-radius: 12px !important;
}

/* Dropdown options */
li[role="option"] {
    background: #ffffff !important;
    color: #111827 !important;
}

/* Hover effect */
li[role="option"]:hover {
    background: #eef2ff !important;
}

/* Placeholder text */
input::placeholder {
    color: #6b7280 !important;
    opacity: 1 !important;
}

/* Input field text */
input {
    color: #111827 !important;
    background: #ffffff !important;
}
/* ── Metric Cards ── */
.metric-card {
    background: #ffffff;
    border: 1px solid #e0e7ff;
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
    box-shadow: 0 2px 10px rgba(99,102,241,0.08);
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(99,102,241,0.15);
    border-color: #a5b4fc;
}
.metric-card .label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #9ca3af;
    margin-bottom: 8px;
}
.metric-card .value {
    font-size: 30px;
    font-weight: 700;
    color: #4f46e5;
    font-family: 'JetBrains Mono', monospace;
}
.metric-card .sub { font-size: 11px; color: #6b7280; margin-top: 4px; }
/* ── Remove ONLY Sidebar Scrollbar (keep scrolling working) ── */

/* actual sidebar scroll container */
[data-testid="stSidebar"] > div:first-child {
    overflow-y: auto !important;
    scrollbar-width: none !important;      /* Firefox */
    -ms-overflow-style: none !important;   /* IE + old Edge */
}

/* Chrome / Safari */
[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar {
    width: 0px !important;
    height: 0px !important;
    display: none !important;
}
/* ── Recommendation Badges ── */
.rec-invest {
    background: linear-gradient(135deg, #d1fae5, #a7f3d0);
    border: 1px solid #34d399;
    color: #065f46;
    border-radius: 10px;
    padding: 12px 24px;
    font-size: 18px;
    font-weight: 700;
    text-align: center;
    letter-spacing: 2px;
    box-shadow: 0 2px 8px rgba(16,185,129,0.2);
}
.rec-watchlist {
    background: linear-gradient(135deg, #fef3c7, #fde68a);
    border: 1px solid #f59e0b;
    color: #78350f;
    border-radius: 10px;
    padding: 12px 24px;
    font-size: 18px;
    font-weight: 700;
    text-align: center;
    letter-spacing: 2px;
    box-shadow: 0 2px 8px rgba(245,158,11,0.2);
}
.rec-avoid {
    background: linear-gradient(135deg, #fee2e2, #fecaca);
    border: 1px solid #f87171;
    color: #7f1d1d;
    border-radius: 10px;
    padding: 12px 24px;
    font-size: 18px;
    font-weight: 700;
    text-align: center;
    letter-spacing: 2px;
    box-shadow: 0 2px 8px rgba(239,68,68,0.2);
}

/* ── Section Headers ── */
.section-header {
    font-size: 18px;
    font-weight: 700;
    color: #4338ca;
    border-bottom: 2px solid #e0e7ff;
    padding-bottom: 8px;
    margin-bottom: 16px;
    letter-spacing: 0.3px;
}

/* ── SWOT ── */
.swot-s {
    background: #f0fdf4;
    border: 1px solid #86efac;
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 2px 6px rgba(22,163,74,0.08);
}
.swot-w {
    background: #fff1f2;
    border: 1px solid #fca5a5;
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 2px 6px rgba(239,68,68,0.08);
}
.swot-o {
    background: #eff6ff;
    border: 1px solid #93c5fd;
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 2px 6px rgba(59,130,246,0.08);
}
.swot-t {
    background: #fffbeb;
    border: 1px solid #fcd34d;
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 2px 6px rgba(245,158,11,0.08);
}
.swot-title {
    font-weight: 700;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 10px;
}
.swot-item {
    font-size: 13px;
    color: #374151;
    padding: 4px 0;
    border-bottom: 1px solid rgba(0,0,0,0.05);
}

/* ── Info Cards ── */
.info-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
    font-size: 13px;
    line-height: 1.7;
    color: #374151;
    box-shadow: 0 1px 6px rgba(0,0,0,0.05);
}
.info-card strong { color: #4338ca; }

/* ── Bullet Items ── */
.bullet-item {
    background: #f8faff;
    border-left: 3px solid #6366f1;
    padding: 8px 14px;
    margin: 6px 0;
    border-radius: 0 8px 8px 0;
    font-size: 13px;
    color: #374151;
    box-shadow: 0 1px 4px rgba(99,102,241,0.06);
}

/* ── Inputs ── */
.stTextInput input,
.stSelectbox select,
.stTextArea textarea {
    background: #ffffff !important;
    border: 1px solid #d1d5db !important;
    border-radius: 10px !important;
    color: #1e293b !important;
    font-family: 'Inter', sans-serif !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04) !important;
}
.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.12) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #4f46e5) !important;
    border: none !important;
    border-radius: 10px !important;
    color: white !important;
    font-weight: 600 !important;
    letter-spacing: 0.4px !important;
    transition: all 0.2s !important;
    font-family: 'Inter', sans-serif !important;
    box-shadow: 0 2px 8px rgba(99,102,241,0.25) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #4f46e5, #4338ca) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.35) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #f1f5f9;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
    border: 1px solid #e2e8f0;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #6b7280;
    border-radius: 9px;
    font-size: 13px;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: #ffffff !important;
    color: #4338ca !important;
    box-shadow: 0 1px 6px rgba(99,102,241,0.15) !important;
    font-weight: 600 !important;
}

/* ── Hero Banner ── */
.hero-banner {
    background: linear-gradient(135deg, #eef2ff 0%, #f5f3ff 50%, #fdf4ff 100%);
    border: 1px solid #e0e7ff;
    border-radius: 18px;
    padding: 36px 32px;
    margin-bottom: 28px;
    text-align: center;
    box-shadow: 0 4px 24px rgba(99,102,241,0.1);
}
.hero-title {
    font-size: 34px;
    font-weight: 800;
    color: #1e1b4b;
    letter-spacing: -0.5px;
    margin-bottom: 8px;
}
.hero-subtitle {
    font-size: 14px;
    color: #6b7280;
    letter-spacing: 2px;
    text-transform: uppercase;
}
.hero-tag {
    display: inline-block;
    background: #ffffff;
    border: 1px solid #c7d2fe;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 11px;
    color: #4338ca;
    margin: 4px;
    letter-spacing: 1px;
    font-weight: 600;
    box-shadow: 0 1px 4px rgba(99,102,241,0.1);
}

/* ── Progress Bars ── */
.score-bar-container { margin: 8px 0; }
.score-bar-label {
    font-size: 12px;
    color: #6b7280;
    display: flex;
    justify-content: space-between;
    margin-bottom: 4px;
}
.score-bar-bg {
    background: #f1f5f9;
    border-radius: 6px;
    height: 8px;
    overflow: hidden;
    border: 1px solid #e2e8f0;
}
.score-bar-fill { height: 100%; border-radius: 6px; transition: width 0.4s ease; }

/* ── Comparison Table ── */
.comp-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.comp-table th {
    background: #eef2ff;
    color: #4338ca;
    padding: 10px 14px;
    text-align: left;
    border-bottom: 2px solid #c7d2fe;
    font-weight: 600;
}
.comp-table td {
    padding: 10px 14px;
    border-bottom: 1px solid #f1f5f9;
    color: #374151;
}
.comp-table tr:hover td { background: #f8faff; }

/* ── Misc ── */
.stSpinner > div { color: #6366f1 !important; }
div[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.05);
}
hr { border-color: #e5e7eb !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #f1f5f9; }
::-webkit-scrollbar-thumb { background: #c7d2fe; border-radius: 6px; }
::-webkit-scrollbar-thumb:hover { background: #818cf8; }
</style>
""",
    unsafe_allow_html=True,
)

# ─── SESSION STATE ────────────────────────────────────────────────────────────
if "agent" not in st.session_state:
    st.session_state.agent = MarketIntelligenceAgent()
if "company_data" not in st.session_state:
    st.session_state.company_data = None
if "comparison_data" not in st.session_state:
    st.session_state.comparison_data = None
if "portfolio_data" not in st.session_state:
    st.session_state.portfolio_data = None
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Company Analysis"

agent: MarketIntelligenceAgent = st.session_state.agent

# ─── HELPER FUNCTIONS ─────────────────────────────────────────────────────────

def _score_color(score: int) -> str:
    if score >= 70:
        return "#16a34a"
    elif score >= 45:
        return "#d97706"
    return "#dc2626"


def _risk_color(score: int) -> str:
    if score >= 65:
        return "#dc2626"
    elif score >= 40:
        return "#d97706"
    return "#16a34a"


def render_score_bar(label: str, value: int, is_risk: bool = False) -> None:
    color = _risk_color(value) if is_risk else _score_color(value)
    st.markdown(
        f"""
<div class="score-bar-container">
    <div class="score-bar-label"><span>{label}</span><span style="color:{color};font-weight:700">{value}/100</span></div>
    <div class="score-bar-bg"><div class="score-bar-fill" style="width:{value}%;background:{color};"></div></div>
</div>""",
        unsafe_allow_html=True,
    )


def render_bullet(text: str, color: str = "#6366f1") -> None:
    st.markdown(
        f'<div class="bullet-item" style="border-left-color:{color};">{text}</div>',
        unsafe_allow_html=True,
    )


def render_rec_badge(rec: str) -> None:
    icons = {"INVEST": "🟢", "WATCHLIST": "🟡", "AVOID": "🔴"}
    css_class = f"rec-{rec.lower()}"
    st.markdown(
        f'<div class="{css_class}">{icons.get(rec,"⚪")} {rec}</div>',
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, sub: str = "", color: str = "#4f46e5") -> None:
    st.markdown(
        f"""
<div class="metric-card">
    <div class="label">{label}</div>
    <div class="value" style="color:{color};">{value}</div>
    <div class="sub">{sub}</div>
</div>""",
        unsafe_allow_html=True,
    )


def radar_chart(scores: Dict, title: str = "Score Radar") -> go.Figure:
    labels = list(scores.keys())
    values = [scores[k] for k in labels]
    labels_fmt = [l.replace("_", " ").title() for l in labels]
    fig = go.Figure(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=labels_fmt + [labels_fmt[0]],
            fill="toself",
            fillcolor="rgba(99,102,241,0.12)",
            line=dict(color="#6366f1", width=2),
            marker=dict(color="#4f46e5", size=6),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color="#1e1b4b", size=14)),
        polar=dict(
            bgcolor="rgba(238,242,255,0.8)",
            radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(color="#9ca3af", size=9), gridcolor="rgba(99,102,241,0.1)"),
            angularaxis=dict(tickfont=dict(color="#6b7280", size=10), gridcolor="rgba(99,102,241,0.1)"),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=50, b=20, l=30, r=30),
        height=320,
    )
    return fig


def gauge_chart(value: int, title: str, color: str = "#6366f1") -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": title, "font": {"color": "#6b7280", "size": 12}},
            number={"font": {"color": "#1e1b4b", "size": 28}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#d1d5db", "tickfont": {"color": "#9ca3af", "size": 9}},
                "bar": {"color": color},
                "bgcolor": "#f8faff",
                "borderwidth": 1,
                "bordercolor": "#e0e7ff",
                "steps": [
                    {"range": [0, 40], "color": "rgba(239,68,68,0.08)"},
                    {"range": [40, 70], "color": "rgba(245,158,11,0.08)"},
                    {"range": [70, 100], "color": "rgba(22,163,74,0.08)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=30, b=10, l=15, r=15),
        height=220,
        font=dict(color="#6b7280"),
    )
    return fig


def bar_comparison_chart(comp_data: Dict) -> go.Figure:
    scores_a = comp_data.get("scores", {}).get("company_a", {})
    scores_b = comp_data.get("scores", {}).get("company_b", {})
    co_a = comp_data.get("company_a", "Company A")
    co_b = comp_data.get("company_b", "Company B")
    metrics = ["trend_score", "risk_score", "market_strength_score", "opportunity_score", "innovation_score", "esg_score"]
    labels = [m.replace("_", " ").title() for m in metrics]
    vals_a = [scores_a.get(m, 0) for m in metrics]
    vals_b = [scores_b.get(m, 0) for m in metrics]
    fig = go.Figure()
    fig.add_trace(go.Bar(name=co_a, x=labels, y=vals_a, marker_color="#6366f1", marker_line_color="rgba(0,0,0,0)", opacity=0.85))
    fig.add_trace(go.Bar(name=co_b, x=labels, y=vals_b, marker_color="#10b981", marker_line_color="rgba(0,0,0,0)", opacity=0.85))
    fig.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,255,0.8)",
        font=dict(color="#6b7280", size=11),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#374151")),
        xaxis=dict(gridcolor="rgba(99,102,241,0.06)", tickfont=dict(size=10)),
        yaxis=dict(range=[0, 110], gridcolor="rgba(99,102,241,0.08)"),
        margin=dict(t=20, b=20, l=20, r=20),
        height=320,
    )
    return fig


def sentiment_pie(label: str, confidence: int) -> go.Figure:
    sent_colors = {"Positive": "#16a34a", "Neutral": "#d97706", "Negative": "#dc2626"}
    color = sent_colors.get(label, "#6b7280")
    fig = go.Figure(
        go.Pie(
            labels=[label, "Remaining"],
            values=[confidence, 100 - confidence],
            hole=0.72,
            marker=dict(colors=[color, "rgba(241,245,249,0.9)"], line=dict(width=0)),
            textinfo="none",
            hoverinfo="none",
        )
    )
    fig.add_annotation(
        text=f"<b>{label}</b>",
        x=0.5, y=0.55, showarrow=False,
        font=dict(color=color, size=14),
    )
    fig.add_annotation(
        text=f"{confidence}%",
        x=0.5, y=0.38, showarrow=False,
        font=dict(color="#1e293b", size=20, family="JetBrains Mono"),
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(t=10, b=10, l=10, r=10),
        height=220,
    )
    return fig


def waterfall_scores(scores: Dict, title: str = "Score Breakdown") -> go.Figure:
    labels = [k.replace("_", " ").title() for k in scores.keys()]
    values = list(scores.values())
    colors = [_score_color(v) for v in values]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            marker_line_color="rgba(0,0,0,0)",
            text=[f"{v}" for v in values],
            textposition="outside",
            textfont=dict(color="#374151", size=11),
            opacity=0.85,
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color="#6b7280", size=13)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,255,0.8)",
        font=dict(color="#6b7280"),
        yaxis=dict(range=[0, 115], gridcolor="rgba(99,102,241,0.08)"),
        xaxis=dict(gridcolor="rgba(99,102,241,0.05)"),
        margin=dict(t=40, b=20, l=20, r=20),
        height=280,
    )
    return fig


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        """
<div style="text-align:center;padding:16px 0 8px 0;">
    <div style="font-size:32px;margin-bottom:6px;">📈</div>
    <div style="font-size:15px;font-weight:700;color:#4338ca;letter-spacing:0.5px;">AI Trend Intelligence</div>
    <div style="font-size:10px;color:#9ca3af;letter-spacing:1.5px;text-transform:uppercase;margin-top:4px;">Market Intelligence Platform</div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.divider()

    nav_options = [
        "🏠 Overview",
        "🔍 Company Analysis",
        "⚔️ Competitor Comparison",
        "💼 Portfolio Analyzer",
        "📰 Market Brief",
        "📄 Report Generator",
    ]
    selected_nav = st.selectbox("Navigation", nav_options, label_visibility="collapsed")

    st.divider()

    # API status
    if agent.configured:
        st.markdown(
            '<div style="background:#f0fdf4;border:1px solid #86efac;border-radius:10px;padding:10px;text-align:center;font-size:12px;color:#166534;">🟢 Groq API Connected</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="background:#fff1f2;border:1px solid #fca5a5;border-radius:10px;padding:10px;text-align:center;font-size:12px;color:#991b1b;">🔴 API Key Missing</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div style="font-size:11px;color:#9ca3af;text-align:center;margin-top:6px;">Add GROQ_API_KEY to .env</div>',
            unsafe_allow_html=True,
        )


# ─── HERO HEADER ─────────────────────────────────────────────────────────────

st.markdown(
    """
<div class="hero-banner">
    <div class="hero-title">📈 AI Predictive Trend Analysis System</div>
    <div class="hero-subtitle">Intelligent Market Forecasting and Opportunity Detection Platform</div>
    <div style="margin-top:14px;">
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1: OVERVIEW DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

if "Overview" in selected_nav:
    st.markdown('<div class="section-header">📊 Platform Overview</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("🏢 Companies Analyzed", str(len([x for x in [st.session_state.company_data, st.session_state.comparison_data] if x])), "Sessions", "#6366f1")
    with col2:
        render_metric_card("👾 AI Model", "LLaMA 3.3", "70B Parameters", "#7c3aed")
    with col3:
        render_metric_card("🏭 Industries", "7", "Sectors Covered", "#0891b2")
    with col4:
        render_metric_card("🔬 Analysis Modes", "5", "Intelligence Types", "#d97706")

    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.markdown('<div class="section-header">⚡ Platform Capabilities</div>', unsafe_allow_html=True)
        capabilities = [
            ("🔍", "Company Research Engine", "Deep-dive company intelligence with market position, trends, and business signals"),
            ("📰", "News Intelligence", "AI-synthesized market news, movement insights, and strategic business updates"),
            ("🧠", "Sentiment Analysis", "Positive/Neutral/Negative classification with investor confidence scoring"),
            ("📊", "SWOT Generator", "Dynamic AI-powered Strengths, Weaknesses, Opportunities, Threats analysis"),
            ("📈", "Trend Score Engine", "Composite scoring using sentiment, growth indicators, and market signals"),
            ("⚠️", "Risk Assessment", "Investment safety scoring and business risk quantification"),
            ("🎯", "Strategic Finder", "INVEST / WATCHLIST / AVOID recommendations with AI reasoning"),
            ("👾", "Explainable AI", "Transparent decision rationale and key factor breakdown"),
        ]
        for icon, title, desc in capabilities:
            st.markdown(
                f'<div class="info-card"><strong>{icon} {title}</strong><br><span style="color:#9ca3af;font-size:12px;">{desc}</span></div>',
                unsafe_allow_html=True,
            )

    with col_b:
        st.markdown('<div class="section-header">🚀 Quick Start</div>', unsafe_allow_html=True)
        st.markdown(
            """
<div class="info-card">
<strong>🎉 Getting Started</strong><br><br>
1️⃣ Select a module from the sidebar navigation<br>
2️⃣ Enter a company name or select an industry<br>
3️⃣ Click Analyze to run the AI intelligence engine<br>
4️⃣ Explore scores, charts, SWOT, and recommendations<br>
5️⃣ Download professional PDF reports for presentations<br><br>
<strong>🛠️ Supported Analyses:</strong><br>
Company deep-dives • Competitor battles • Portfolio analysis • Market briefs
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-header">🏭 Supported Industries</div>', unsafe_allow_html=True)
        for ind in INDUSTRIES:
            st.markdown(f'<div class="bullet-item">🏷️ {ind}</div>', unsafe_allow_html=True)

        if st.session_state.company_data:
            cd = st.session_state.company_data
            st.markdown('<div class="section-header" style="margin-top:16px;">📌 Last Analysis Snapshot</div>', unsafe_allow_html=True)
            render_rec_badge(cd.get("recommendation", "WATCHLIST"))
            st.markdown(f'<div class="info-card"><strong>{cd.get("company","")}</strong> — {cd.get("industry","")}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2: COMPANY ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

elif "Company Analysis" in selected_nav:
    st.markdown('<div class="section-header">🔍 Company Research Engine</div>', unsafe_allow_html=True)

    with st.container():
        col1, col2, col3 = st.columns([2, 1.5, 1])
        with col1:
            company_input = st.text_input("🏢 Company Name", placeholder="e.g. Tesla, Apple, TCS, Reliance...", key="company_input")
        with col2:
            industry_hint = st.selectbox("🏭 Industry Hint (Optional)", ["Auto-Detect"] + INDUSTRIES, key="industry_hint")
        with col3:
            st.markdown("<br>", unsafe_allow_html=True)
            analyze_btn = st.button("🔍 Analyze Company", use_container_width=True)

    if analyze_btn and company_input:
        if not agent.configured:
            st.error("⚠️ Groq API key missing. Please add GROQ_API_KEY to your .env file.")
        else:
            with st.spinner(f"🧠 Running intelligence analysis for **{company_input}**..."):
                hint = "" if industry_hint == "Auto-Detect" else industry_hint
                st.session_state.company_data = agent.analyze_company(company_input, hint)

    cd = st.session_state.company_data
    if cd:
        company_name = cd.get("company", company_input if 'company_input' in dir() else "Company")
        scores = cd.get("scores", {})
        sentiment = cd.get("sentiment", {})
        swot = cd.get("swot", {})

        # ── ROW 1: Key Metrics ──
        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1:
            render_metric_card("📈 Trend Score", str(scores.get("trend_score", 0)), "out of 100", _score_color(scores.get("trend_score", 0)))
        with c2:
            render_metric_card("⚠️ Risk Score", str(scores.get("risk_score", 0)), "out of 100", _risk_color(scores.get("risk_score", 0)))
        with c3:
            render_metric_card("🛡️ Safety Score", str(scores.get("investment_safety_score", 0)), "out of 100", _score_color(scores.get("investment_safety_score", 0)))
        with c4:
            render_metric_card("🌱 Growth Score", str(scores.get("growth_score", 0)), "out of 100", _score_color(scores.get("growth_score", 0)))
        with c5:
            render_metric_card("💪 Mkt Strength", str(scores.get("market_strength_score", 0)), "out of 100", _score_color(scores.get("market_strength_score", 0)))
        with c6:
            render_metric_card("💡 Innovation", str(cd.get("innovation_index", 0)), "out of 100", "#7c3aed")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── ROW 2: Recommendation + Sentiment + Gauge ──
        col_rec, col_sent, col_gauge = st.columns([1, 1, 1])
        with col_rec:
            st.markdown('<div class="section-header">🎯 Recommendation</div>', unsafe_allow_html=True)
            render_rec_badge(cd.get("recommendation", "WATCHLIST"))
            st.markdown("<br>", unsafe_allow_html=True)
            render_score_bar("📈 Trend Score", scores.get("trend_score", 0))
            render_score_bar("⚠️ Risk Score", scores.get("risk_score", 0), is_risk=True)
            render_score_bar("🛡️ Safety Score", scores.get("investment_safety_score", 0))
            render_score_bar("🌱 Growth Score", scores.get("growth_score", 0))
            render_score_bar("💪 Market Strength", scores.get("market_strength_score", 0))

        with col_sent:
            st.markdown('<div class="section-header">🧠 Sentiment Analysis</div>', unsafe_allow_html=True)
            st.plotly_chart(
                sentiment_pie(sentiment.get("label", "Neutral"), sentiment.get("confidence", 50)),
                use_container_width=True, config={"displayModeBar": False},
            )
            st.markdown(
                f'<div class="info-card" style="text-align:center;"><strong>👥 Investor Confidence:</strong> {sentiment.get("investor_confidence", 0)}%<br><span style="font-size:12px;color:#9ca3af;">{sentiment.get("explanation","")[:120]}</span></div>',
                unsafe_allow_html=True,
            )

        with col_gauge:
            st.markdown('<div class="section-header">📊 Score Radar</div>', unsafe_allow_html=True)
            st.plotly_chart(
                radar_chart(scores, f"{company_name} Scores"),
                use_container_width=True, config={"displayModeBar": False},
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── TABS FOR DETAILED SECTIONS ──
        tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
            "📋 Overview", "📰 Market Intel", "📊 SWOT", "📈 Growth & Risk",
            "💡 Opportunities", "👾 Explainable AI", "💰 Financials", "🌐 More Intel"
        ])

        # TAB 1: OVERVIEW
        with tab1:
            st.markdown('<div class="section-header">🏢 Company Overview</div>', unsafe_allow_html=True)
            col_a, col_b = st.columns([3, 2])
            with col_a:
                st.markdown(f'<div class="info-card">{cd.get("overview","")}</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-header" style="font-size:15px;">📍 Market Position</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{cd.get("market_position","")}</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-header" style="font-size:15px;">💬 Public Perception</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{cd.get("public_perception","")}</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-header" style="font-size:15px;">⚔️ Competitive Landscape</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{cd.get("competitive_landscape","")}</div>', unsafe_allow_html=True)
            with col_b:
                st.markdown('<div class="section-header" style="font-size:15px;">📝 Executive Summary</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{cd.get("executive_summary","")}</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-header" style="font-size:15px;">📏 Key Metrics</div>', unsafe_allow_html=True)
                st.markdown(
                    f"""<div class="info-card">
<strong>🏦 Market Cap Tier:</strong> {cd.get("market_cap_tier","")}<br>
<strong>🏭 Industry:</strong> {cd.get("industry","")}<br>
<strong>🌿 ESG Score:</strong> {cd.get("esg_score",0)}/100<br>
<strong>💡 Innovation Index:</strong> {cd.get("innovation_index",0)}/100<br>
<strong>👥 Analyst Consensus:</strong> {cd.get("analyst_consensus","")}<br>
<strong>🎯 Price Target Outlook:</strong> {cd.get("price_target_outlook","")}</div>""",
                    unsafe_allow_html=True,
                )

        # TAB 2: MARKET INTEL
        with tab2:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="section-header">📰 News Intelligence</div>', unsafe_allow_html=True)
                for item in cd.get("news_intelligence", []):
                    render_bullet(item, "#7c3aed")
            with col_b:
                st.markdown('<div class="section-header">📈 Business Trends</div>', unsafe_allow_html=True)
                for item in cd.get("business_trends", []):
                    render_bullet(item, "#0891b2")

        # TAB 3: SWOT
        with tab3:
            st.markdown('<div class="section-header">📊 SWOT Analysis</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<div class="swot-s"><div class="swot-title" style="color:#15803d;">✅ Strengths</div>', unsafe_allow_html=True)
                for s in swot.get("strengths", []):
                    st.markdown(f'<div class="swot-item">• {s}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="swot-o"><div class="swot-title" style="color:#1d4ed8;">🎯 Opportunities</div>', unsafe_allow_html=True)
                for s in swot.get("opportunities", []):
                    st.markdown(f'<div class="swot-item">• {s}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
            with c2:
                st.markdown('<div class="swot-w"><div class="swot-title" style="color:#b91c1c;">⚠️ Weaknesses</div>', unsafe_allow_html=True)
                for s in swot.get("weaknesses", []):
                    st.markdown(f'<div class="swot-item">• {s}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="swot-t"><div class="swot-title" style="color:#b45309;">🔥 Threats</div>', unsafe_allow_html=True)
                for s in swot.get("threats", []):
                    st.markdown(f'<div class="swot-item">• {s}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        # TAB 4: GROWTH & RISK
        with tab4:
            st.plotly_chart(waterfall_scores(scores, "📊 Score Breakdown"), use_container_width=True, config={"displayModeBar": False})
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="section-header">🌱 Growth Indicators</div>', unsafe_allow_html=True)
                for item in cd.get("growth_indicators", []):
                    render_bullet(item, "#16a34a")
            with col_b:
                st.markdown('<div class="section-header">⚠️ Key Risks</div>', unsafe_allow_html=True)
                for item in cd.get("risks", []):
                    render_bullet(item, "#dc2626")

        # TAB 5: OPPORTUNITIES
        with tab5:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="section-header">💡 Strategic Opportunities</div>', unsafe_allow_html=True)
                for item in cd.get("strategic_opportunities", []):
                    render_bullet(item, "#d97706")
            with col_b:
                st.markdown('<div class="section-header">🚀 Key Catalysts</div>', unsafe_allow_html=True)
                for item in cd.get("catalysts", []):
                    render_bullet(item, "#7c3aed")
                st.markdown('<div class="section-header">💨 Key Headwinds</div>', unsafe_allow_html=True)
                for item in cd.get("headwinds", []):
                    render_bullet(item, "#6b7280")

        # TAB 6: EXPLAINABLE AI
        with tab6:
            st.markdown('<div class="section-header">👾 Explainable AI Decision Engine</div>', unsafe_allow_html=True)
            xai = cd.get("explainable_ai", {})
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="section-header" style="font-size:15px;">📝 Recommendation Rationale</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{xai.get("recommendation_reason","")}</div>', unsafe_allow_html=True)
            with col_b:
                st.markdown('<div class="section-header" style="font-size:15px;">⚠️ Risk Analysis Rationale</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{xai.get("risk_reason","")}</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-header" style="font-size:15px;">🔑 Key Decision Factors</div>', unsafe_allow_html=True)
            for factor in xai.get("key_factors", []):
                render_bullet(factor, "#6366f1")

        # TAB 7: FINANCIALS
        with tab7:
            st.markdown('<div class="section-header">💰 Financial Outlook</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card">{cd.get("financial_outlook","")}</div>', unsafe_allow_html=True)
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.plotly_chart(gauge_chart(scores.get("growth_score", 0), "🌱 Growth Score", "#16a34a"), use_container_width=True, config={"displayModeBar": False})
            with col_b:
                st.plotly_chart(gauge_chart(scores.get("investment_safety_score", 0), "🛡️ Safety Score", "#6366f1"), use_container_width=True, config={"displayModeBar": False})
            with col_c:
                st.plotly_chart(gauge_chart(scores.get("risk_score", 0), "⚠️ Risk Score", "#dc2626"), use_container_width=True, config={"displayModeBar": False})

        # TAB 8: ADDITIONAL INTEL
        with tab8:
            st.markdown('<div class="section-header">🌐 Additional Intelligence Signals</div>', unsafe_allow_html=True)
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(
                    f"""<div class="info-card">
<strong>🏦 Market Cap Tier:</strong> {cd.get("market_cap_tier","")}<br>
<strong>🌿 ESG Score:</strong> {cd.get("esg_score",0)}/100<br>
<strong>💡 Innovation Index:</strong> {cd.get("innovation_index",0)}/100<br>
<strong>👥 Analyst Consensus:</strong> {cd.get("analyst_consensus","")}<br>
<strong>🎯 Price Target Outlook:</strong> {cd.get("price_target_outlook","")}
</div>""",
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="section-header" style="font-size:15px;">💬 Sentiment Explanation</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{sentiment.get("explanation","")}</div>', unsafe_allow_html=True)
            with col_b:
                extra_scores = {
                    "ESG Score": cd.get("esg_score", 0),
                    "Innovation Index": cd.get("innovation_index", 0),
                    "Investor Confidence": sentiment.get("investor_confidence", 0),
                    "Sentiment Confidence": sentiment.get("confidence", 0),
                }
                st.plotly_chart(waterfall_scores(extra_scores, "🔬 Extended Intelligence Scores"), use_container_width=True, config={"displayModeBar": False})


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3: COMPETITOR COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

elif "Competitor Comparison" in selected_nav:
    st.markdown('<div class="section-header">⚔️ Competitive Intelligence Engine</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        comp_a = st.text_input("🏢 Company A", placeholder="e.g. Tesla, Apple, Amazon...")
    with col2:
        comp_b = st.text_input("🏢 Company B", placeholder="e.g. BYD, Samsung, Walmart...")
    with col3:
        st.markdown("<br>", unsafe_allow_html=True)
        comp_btn = st.button("⚔️ Compare Now", use_container_width=True)

    st.markdown('<div style="font-size:12px;color:#9ca3af;margin:8px 0 4px 0;">⚡ Quick Presets:</div>', unsafe_allow_html=True)
    preset_col = st.columns(5)
    presets = [("Tesla vs BYD", "Tesla", "BYD"), ("Apple vs Samsung", "Apple", "Samsung"),
               ("Amazon vs Walmart", "Amazon", "Walmart"), ("Google vs Microsoft", "Google", "Microsoft"),
               ("Nvidia vs AMD", "Nvidia", "AMD")]
    for i, (label, a, b) in enumerate(presets):
        with preset_col[i]:
            if st.button(label, key=f"preset_{i}", use_container_width=True):
                st.session_state["comp_a_prefill"] = a
                st.session_state["comp_b_prefill"] = b

    if comp_btn and comp_a and comp_b:
        if not agent.configured:
            st.error("⚠️ Groq API key missing.")
        else:
            with st.spinner(f"⚔️ Comparing {comp_a} vs {comp_b}..."):
                st.session_state.comparison_data = agent.compare_companies(comp_a, comp_b)

    comp = st.session_state.comparison_data
    if comp:
        co_a = comp.get("company_a", "Company A")
        co_b = comp.get("company_b", "Company B")
        scores_a = comp.get("scores", {}).get("company_a", {})
        scores_b = comp.get("scores", {}).get("company_b", {})

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div style="text-align:center;font-size:22px;font-weight:700;color:#1e1b4b;margin-bottom:16px;">🏆 {co_a} <span style="color:#9ca3af">vs</span> {co_b}</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns([2, 1, 2])
        with c1:
            render_metric_card("📈 Trend Score", str(scores_a.get("trend_score", 0)), co_a, _score_color(scores_a.get("trend_score", 0)))
            st.markdown("<br>", unsafe_allow_html=True)
            render_metric_card("💪 Market Strength", str(scores_a.get("market_strength_score", 0)), co_a, _score_color(scores_a.get("market_strength_score", 0)))
        with c2:
            st.markdown('<div style="text-align:center;font-size:26px;font-weight:700;color:#9ca3af;padding-top:30px;">⚔️</div>', unsafe_allow_html=True)
        with c3:
            render_metric_card("📈 Trend Score", str(scores_b.get("trend_score", 0)), co_b, _score_color(scores_b.get("trend_score", 0)))
            st.markdown("<br>", unsafe_allow_html=True)
            render_metric_card("💪 Market Strength", str(scores_b.get("market_strength_score", 0)), co_b, _score_color(scores_b.get("market_strength_score", 0)))

        st.markdown("<br>", unsafe_allow_html=True)
        st.plotly_chart(bar_comparison_chart(comp), use_container_width=True, config={"displayModeBar": False})

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📋 Summary", "🏆 Winners", "📊 SWOT Diff", "🎯 Recommendations", "📄 Full Details"
        ])

        with tab1:
            st.markdown(f'<div class="info-card">{comp.get("summary","")}</div>', unsafe_allow_html=True)
            col_a_col, col_b_col = st.columns(2)
            with col_a_col:
                st.plotly_chart(radar_chart(scores_a, co_a), use_container_width=True, config={"displayModeBar": False})
            with col_b_col:
                st.plotly_chart(radar_chart(scores_b, co_b), use_container_width=True, config={"displayModeBar": False})

        with tab2:
            st.markdown('<div class="section-header">🏆 Winners by Category</div>', unsafe_allow_html=True)
            winners = comp.get("winner_by_category", [])
            if winners:
                win_cols = st.columns(2)
                for i, w in enumerate(winners):
                    if isinstance(w, dict):
                        winner = w.get("winner", "")
                        color = "#16a34a" if winner == co_a else "#6366f1"
                        with win_cols[i % 2]:
                            st.markdown(
                                f'<div class="info-card"><strong style="color:#6b7280;">{w.get("category","")}</strong><br><span style="color:{color};font-weight:700;">🏆 {winner}</span></div>',
                                unsafe_allow_html=True,
                            )

        with tab3:
            st.markdown('<div class="section-header">📊 SWOT Differences</div>', unsafe_allow_html=True)
            for item in comp.get("swot_differences", []):
                render_bullet(item)
            col_a_col, col_b_col = st.columns(2)
            with col_a_col:
                st.markdown(f'<div class="section-header" style="font-size:14px;">🎯 Opportunities: {co_a}</div>', unsafe_allow_html=True)
                opps = comp.get("strategic_opportunities", [])
                for item in opps[:len(opps)//2 + 1]:
                    render_bullet(item, "#16a34a")
            with col_b_col:
                st.markdown(f'<div class="section-header" style="font-size:14px;">🎯 Opportunities: {co_b}</div>', unsafe_allow_html=True)
                for item in opps[len(opps)//2 + 1:]:
                    render_bullet(item, "#6366f1")

        with tab4:
            col_a_col, col_b_col = st.columns(2)
            with col_a_col:
                st.markdown(f'<div class="section-header">{co_a} Recommendation</div>', unsafe_allow_html=True)
                render_rec_badge(comp.get("recommendation_a", "WATCHLIST"))
            with col_b_col:
                st.markdown(f'<div class="section-header">{co_b} Recommendation</div>', unsafe_allow_html=True)
                render_rec_badge(comp.get("recommendation_b", "WATCHLIST"))
            st.markdown('<div class="section-header" style="margin-top:16px;">🎯 Head-to-Head Verdict</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card">{comp.get("head_to_head_verdict","")}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card"><strong>👥 Investor Preference:</strong> {comp.get("investor_preference","")}</div>', unsafe_allow_html=True)

        with tab5:
            st.markdown('<div class="section-header">📝 Final Analyst View</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card">{comp.get("final_view","")}</div>', unsafe_allow_html=True)

            comp_table = comp.get("comparison_table", [])
            if comp_table:
                st.markdown('<div class="section-header" style="margin-top:16px;">📋 Detailed Comparison Table</div>', unsafe_allow_html=True)
                table_html = f'<table class="comp-table"><thead><tr><th>Metric</th><th>{co_a}</th><th>{co_b}</th></tr></thead><tbody>'
                for row in comp_table:
                    if isinstance(row, dict):
                        table_html += f'<tr><td><strong>{row.get("metric","")}</strong></td><td>{row.get("company_a","")}</td><td>{row.get("company_b","")}</td></tr>'
                table_html += '</tbody></table>'
                st.markdown(table_html, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4: PORTFOLIO ANALYZER
# ═══════════════════════════════════════════════════════════════════════════════

elif "Portfolio Analyzer" in selected_nav:
    st.markdown('<div class="section-header">💼 Portfolio Intelligence Analyzer</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col1:
        portfolio_input = st.text_input(
            "🏢 Enter companies (comma-separated)",
            placeholder="e.g. Apple, Tesla, Amazon, Microsoft, Google",
        )
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        port_btn = st.button("💼 Analyze Portfolio", use_container_width=True)

    if port_btn and portfolio_input:
        companies = [c.strip() for c in portfolio_input.split(",") if c.strip()]
        if len(companies) < 2:
            st.warning("⚠️ Please enter at least 2 companies.")
        elif len(companies) > 8:
            st.warning("⚠️ Maximum 8 companies supported.")
        elif not agent.configured:
            st.error("⚠️ Groq API key missing.")
        else:
            with st.spinner("📊 Analyzing portfolio..."):
                st.session_state.portfolio_data = agent.analyze_portfolio(companies)

    port = st.session_state.portfolio_data
    if port:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_metric_card("🔀 Diversification", str(port.get("diversification_score", 0)), "Score", _score_color(port.get("diversification_score", 0)))
        with c2:
            render_metric_card("⚠️ Overall Risk", port.get("overall_risk", ""), "Level", "#dc2626")
        with c3:
            render_metric_card("🏆 Top Pick", port.get("top_pick", ""), "Best Company", "#16a34a")
        with c4:
            render_metric_card("💬 Sentiment", port.get("portfolio_sentiment", ""), "Market View", "#d97706")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div class="info-card">{port.get("portfolio_summary","")}</div>', unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('<div class="section-header">📊 Sector Allocation</div>', unsafe_allow_html=True)
            allocation = port.get("sector_allocation", [])
            if allocation:
                try:
                    sectors = [a.get("sector", "") for a in allocation if isinstance(a, dict)]
                    pcts = [float(str(a.get("percentage", 0)).replace("%", "")) for a in allocation if isinstance(a, dict)]
                    if sectors and pcts:
                        fig = px.pie(
                            values=pcts, names=sectors,
                            color_discrete_sequence=px.colors.sequential.Blues_r,
                            hole=0.4,
                        )
                        fig.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#374151"), height=280, showlegend=True,
                            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#374151")),
                        )
                        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                except Exception:
                    for a in allocation:
                        if isinstance(a, dict):
                            render_bullet(f"{a.get('sector','')}: {a.get('percentage','')} — {a.get('companies','')}")

        with col_b:
            st.markdown('<div class="section-header">🔄 Rebalancing Suggestions</div>', unsafe_allow_html=True)
            for item in port.get("rebalancing_suggestions", []):
                render_bullet(item, "#d97706")
            st.markdown(f'<div class="info-card"><strong>📈 Return Potential:</strong> {port.get("overall_return_potential","")}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card"><strong>⚠️ Weakest Link:</strong> {port.get("weakest_link","")}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5: MARKET BRIEF
# ═══════════════════════════════════════════════════════════════════════════════

elif "Market Brief" in selected_nav:
    st.markdown('<div class="section-header">📰 AI Market Intelligence Brief Generator</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col1:
        brief_topic = st.text_input("🔍 Topic or Company", placeholder="e.g. AI semiconductor supply chain, EV adoption trends, Infosys Q4 results...")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        brief_btn = st.button("📰 Generate Brief", use_container_width=True)

    st.markdown('<div style="font-size:12px;color:#9ca3af;margin:8px 0 4px 0;">⚡ Quick Topics:</div>', unsafe_allow_html=True)
    topic_cols = st.columns(4)
    quick_topics = ["AI in Healthcare", "EV Battery Technology", "Fed Interest Rates", "Indian IT Sector", "Semiconductor Shortage", "Fintech Disruption", "Retail E-commerce Wars", "ESG Investing Trends"]
    for i, topic in enumerate(quick_topics):
        with topic_cols[i % 4]:
            if st.button(topic, key=f"topic_{i}", use_container_width=True):
                if agent.configured:
                    with st.spinner(f"📰 Generating brief on {topic}..."):
                        brief = agent.generate_market_brief(topic)
                    st.markdown(f'<div class="info-card" style="margin-top:16px;"><strong>📰 Market Brief: {topic}</strong><br><br>{brief}</div>', unsafe_allow_html=True)

    if brief_btn and brief_topic:
        if not agent.configured:
            st.error("⚠️ Groq API key missing.")
        else:
            with st.spinner(f"📰 Generating market brief on: {brief_topic}..."):
                brief = agent.generate_market_brief(brief_topic)
            st.markdown(f'<div class="info-card" style="margin-top:16px;"><strong>📰 AI Market Intelligence Brief: {brief_topic}</strong><br><br>{brief}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6: REPORT GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

elif "Report Generator" in selected_nav:
    st.markdown('<div class="section-header">📄 Professional Report Generator</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header" style="font-size:16px;">📋 Company Intelligence Report</div>', unsafe_allow_html=True)
        if st.session_state.company_data:
            cd = st.session_state.company_data
            st.markdown(
                f'<div class="info-card"><strong>🏢 Last Analyzed:</strong> {cd.get("company","")}<br> </div>',
                unsafe_allow_html=True,
            )
            if st.button("📄 Generate Company PDF", use_container_width=True):
                with st.spinner("📝 Generating comprehensive report..."):
                    pdf_bytes = generate_pdf_report(cd)
                    company_safe = cd.get("company", "company").replace(" ", "_")
                    st.download_button(
                        label=f"⬇️ Download {cd.get('company','')} Report",
                        data=pdf_bytes,
                        file_name=f"{company_safe}_Intelligence_Report.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
        else:
            st.markdown('<div class="info-card" style="color:#9ca3af;">ℹ️ No company analysis found. Please run a Company Analysis first.</div>', unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="section-header" style="font-size:16px;">⚔️ Competitor Comparison Report</div>', unsafe_allow_html=True)
        if st.session_state.comparison_data:
            comp = st.session_state.comparison_data
            st.markdown(
                f'<div class="info-card"><strong>⚔️ Last Compared:</strong> {comp.get("company_a","")} vs {comp.get("company_b","")}</div>',
                unsafe_allow_html=True,
            )
            if st.button("📄 Generate Comparison PDF", use_container_width=True):
                with st.spinner("📝 Generating comparison report..."):
                    pdf_bytes = generate_comparison_pdf(comp)
                    st.download_button(
                        label=f"⬇️ Download {comp.get('company_a','')} vs {comp.get('company_b','')} Report",
                        data=pdf_bytes,
                        file_name=f"{comp.get('company_a','A')}_vs_{comp.get('company_b','B')}_Report.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
        else:
            st.markdown('<div class="info-card" style="color:#9ca3af;">ℹ️ No comparison data found. Please run a Competitor Comparison first.</div>', unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="section-header">✨ Report Features</div>', unsafe_allow_html=True)
    feat_cols = st.columns(3)
    features = [
        ("📊", "Executive Summary", "AI-generated boardroom-ready summary with key insights"),
        ("🎯", "Investment Recommendation", "Clear INVEST/WATCHLIST/AVOID with rationale"),
        ("📈", "Score Dashboard", "Visual score bars for trend, risk, growth, safety"),
        ("📋", "Full SWOT Analysis", "4-quadrant SWOT with color-coded sections"),
        ("👾", "Explainable AI Section", "Transparent AI decision factors and reasoning"),
        ("💰", "Financial Outlook", "AI-synthesized financial assessment and catalysts"),
    ]
    for i, (icon, title, desc) in enumerate(features):
        with feat_cols[i % 3]:
            st.markdown(f'<div class="info-card"><strong>{icon} {title}</strong><br><span style="font-size:12px;color:#9ca3af;">{desc}</span></div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="info-card" style="text-align:center;color:#9ca3af;font-size:12px;margin-top:16px;">⚠️ All reports are AI-generated for educational and demonstration purposes only. Not financial advice.</div>',
        unsafe_allow_html=True,
    )