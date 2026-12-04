# dashboard/app_v3.py

import html as html_lib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="SmartPower | Electricity Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

CLEAN_DATA = OUTPUTS / "AEP_cleaned_hourly.csv"
FEATURE_DATA = OUTPUTS / "AEP_features.csv"
MODEL_COMPARISON = OUTPUTS / "FINAL_model_comparison.csv"
ANOMALIES = OUTPUTS / "anomalies.csv"


# ============================================================
# HTML RENDER HELPER  (THE FIX)
# ------------------------------------------------------------
# Markdown turns any line indented 4+ spaces (after a blank
# line) into a code block. So: strip every line and drop blank
# lines -> the whole thing stays ONE raw HTML block.
# ============================================================

def render_html(content: str) -> None:
    html = "\n".join(
        line.strip()
        for line in content.splitlines()
        if line.strip()
    )
    st.markdown(html, unsafe_allow_html=True)


def section(title: str, subtitle: str = "") -> None:
    sub = f'<div class="section-subtitle">{subtitle}</div>' if subtitle else ""
    render_html(f"""
    <div class="section-title">{title}</div>
    {sub}
    """)


def metric_card(label: str, value: str, sub: str, icon: str = "") -> None:
    render_html(f"""
    <div class="metric-card">
        <div class="metric-top">
            <div class="metric-label">{label}</div>
            <div class="metric-icon">{icon}</div>
        </div>
        <div class="metric-value">{value}</div>
        <div class="metric-sub">{sub}</div>
    </div>
    """)


def insight(title: str, text: str) -> None:
    render_html(f"""
    <div class="insight">
        <div class="insight-title">💡 {title}</div>
        <div class="insight-text">{text}</div>
    </div>
    """)


# ============================================================
# STYLED HTML TABLES
# ============================================================

def esc(value) -> str:
    return html_lib.escape(str(value))


def fmt_num(value, decimals: int = 2) -> str:
    return f"{float(value):,.{decimals}f}" if pd.notna(value) else "—"


def render_models_table(models_df: pd.DataFrame) -> None:
    m = models_df.sort_values("MAPE").reset_index(drop=True)
    has_freq = "Frequency" in m.columns
    max_mape = m["MAPE"].max() or 1

    head = "<th>Rank</th><th>Model</th>"
    if has_freq:
        head += "<th>Frequency</th>"
    head += '<th class="num">MAE (MW)</th><th class="num">RMSE (MW)</th><th class="num">MAPE</th>'

    rows = []
    for i, r in m.iterrows():
        rank = i + 1
        rank_cls = f"r{rank}" if rank <= 3 else ""
        mape = float(r["MAPE"])
        tier = "good" if mape < 5 else "mid" if mape < 15 else "bad"
        width = max(4, 100 * mape / max_mape)

        cells = f'<td><span class="rank {rank_cls}">{rank}</span></td>'
        sub = '<div class="cell-muted">Best model</div>' if rank == 1 else ""
        cells += f'<td><div class="cell-strong">{esc(r["Model"])}</div>{sub}</td>'

        if has_freq:
            freq = str(r["Frequency"])
            freq_cls = freq.lower() if freq.lower() in ("hourly", "daily") else ""
            cells += f'<td><span class="chip {freq_cls}">{esc(freq)}</span></td>'

        cells += f'<td class="num">{fmt_num(r.get("MAE"))}</td>'
        cells += f'<td class="num">{fmt_num(r.get("RMSE"))}</td>'
        cells += (
            '<td class="num"><div class="bar-cell">'
            f'<div class="mini-bar"><span style="width:{width:.0f}%"></span></div>'
            f'<span class="pill {tier}">{mape:.2f}%</span>'
            '</div></td>'
        )

        row_cls = "best" if rank == 1 else ""
        rows.append(f'<tr class="{row_cls}">{cells}</tr>')

    render_html(
        '<div class="sp-table-wrap"><table class="sp-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody>"
        "</table></div>"
        '<div class="table-note">MAPE colour: green &lt; 5% · amber 5–15% · red &gt; 15%</div>'
    )


def render_anomaly_table(rows_df: pd.DataFrame, score_col, limit: int = 50) -> None:
    t = rows_df.copy()
    if score_col is not None:
        t = t.sort_values(score_col, ascending=False)
    t = t.head(limit).reset_index(drop=True)

    median_col = next(
        (c for c in t.columns if any(k in c.lower() for k in ("median", "expected", "rolling"))),
        None,
    )
    max_score = float(t[score_col].max()) if score_col is not None and not t.empty else 1.0
    max_score = max_score or 1.0

    head = "<th>#</th><th>Timestamp</th>"
    if "AEP_MW" in t.columns:
        head += '<th class="num">Demand (MW)</th>'
    if median_col and "AEP_MW" in t.columns:
        head += '<th class="num">Typical (MW)</th><th class="num">Deviation</th>'
    if score_col is not None:
        head += '<th class="num">Anomaly score</th>'

    rows = []
    for i, r in t.iterrows():
        cells = f'<td><span class="rank {"r1" if i == 0 else ""}">{i + 1}</span></td>'

        ts = r.get("Datetime")
        if pd.notna(ts) and hasattr(ts, "strftime"):
            cells += (
                f'<td><div class="cell-strong">{ts.strftime("%d %b %Y")}</div>'
                f'<div class="cell-muted">{ts.strftime("%A · %H:%M")}</div></td>'
            )
        else:
            cells += f"<td>{esc(ts)}</td>"

        if "AEP_MW" in t.columns:
            cells += f'<td class="num cell-strong">{fmt_num(r["AEP_MW"], 0)}</td>'

        if median_col and "AEP_MW" in t.columns:
            cells += f'<td class="num">{fmt_num(r[median_col], 0)}</td>'
            base = r[median_col]
            if pd.notna(base) and base:
                dev = 100 * (r["AEP_MW"] - base) / base
                cls = "delta-up" if dev >= 0 else "delta-down"
                arrow = "▲" if dev >= 0 else "▼"
                cells += f'<td class="num"><span class="{cls}">{arrow} {abs(dev):.1f}%</span></td>'
            else:
                cells += '<td class="num">—</td>'

        if score_col is not None:
            score = float(r[score_col]) if pd.notna(r[score_col]) else 0.0
            width = max(4, 100 * score / max_score)
            cells += (
                '<td class="num"><div class="bar-cell">'
                f'<div class="mini-bar hot"><span style="width:{width:.0f}%"></span></div>'
                f'<span class="pill bad">{score:.2f}</span>'
                '</div></td>'
            )

        rows.append(f"<tr>{cells}</tr>")

    render_html(
        '<div class="sp-table-wrap"><table class="sp-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


# ============================================================
# GLOBAL CSS
# ============================================================

render_html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 8% 0%, rgba(56, 97, 251, 0.20), transparent 32%),
        radial-gradient(circle at 92% 4%, rgba(139, 92, 246, 0.18), transparent 30%),
        radial-gradient(circle at 50% 100%, rgba(20, 184, 166, 0.08), transparent 40%),
        #060d1a;
    color: #e8eef7;
}

/* Hide default Streamlit chrome */
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}

.main .block-container, .block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a1628 0%, #070f1d 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}

h1, h2, h3, h4 {color: #f4f7fb !important; letter-spacing: -0.025em;}
p {color: #aebbd0;}

/* ---------- HERO ---------- */

.hero {
    position: relative;
    overflow: hidden;
    padding: 46px 50px;
    border-radius: 28px;
    margin-bottom: 30px;
    background: linear-gradient(125deg, rgba(25, 50, 100, 0.95), rgba(30, 22, 70, 0.95));
    border: 1px solid rgba(130, 160, 255, 0.18);
    box-shadow: 0 30px 80px rgba(0,0,0,0.35), inset 0 1px 0 rgba(255,255,255,0.06);
}

.hero::before {
    content: "";
    position: absolute;
    width: 480px; height: 480px;
    right: -150px; top: -240px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(139,92,246,0.35), transparent 65%);
}

.hero::after {
    content: "";
    position: absolute;
    width: 380px; height: 380px;
    left: 35%; bottom: -260px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(56,189,248,0.22), transparent 65%);
}

.hero > * {position: relative; z-index: 2;}

.hero-kicker {
    display: inline-block;
    color: #a5b8ff;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(120,140,255,0.10);
    border: 1px solid rgba(120,140,255,0.22);
    margin-bottom: 18px;
}

.hero-title {
    color: #ffffff;
    font-size: clamp(2.3rem, 4.8vw, 4.2rem);
    line-height: 1.02;
    font-weight: 800;
    letter-spacing: -0.045em;
    max-width: 950px;
}

.hero-title .grad {
    background: linear-gradient(90deg, #60a5fa, #a78bfa, #2dd4bf);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.hero-description {
    max-width: 780px;
    margin-top: 20px;
    color: #c0cce0;
    font-size: 1.03rem;
    line-height: 1.75;
}

.hero-tags {display: flex; flex-wrap: wrap; gap: 9px; margin-top: 26px;}

.hero-tag {
    padding: 7px 14px;
    border-radius: 999px;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(150,170,255,0.20);
    color: #d4def0;
    font-size: 0.78rem;
    font-weight: 500;
    transition: all .2s ease;
}

.hero-tag:hover {
    background: rgba(120,140,255,0.18);
    border-color: rgba(150,170,255,0.45);
}

/* ---------- KPI CARDS ---------- */

.metric-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(160deg, rgba(20, 35, 60, 0.92), rgba(13, 24, 44, 0.92));
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 20px;
    padding: 22px 24px;
    min-height: 132px;
    margin-bottom: 28px;
    box-shadow: 0 14px 40px rgba(0,0,0,0.22);
    transition: transform .2s ease, border-color .2s ease, box-shadow .2s ease;
}

.metric-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #3b82f6, #8b5cf6, #14b8a6);
}

.metric-card:hover {
    transform: translateY(-3px);
    border-color: rgba(139,92,246,0.35);
    box-shadow: 0 20px 50px rgba(59,130,246,0.15);
}

.metric-top {display: flex; justify-content: space-between; align-items: center;}

.metric-label {
    color: #8597b2;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-weight: 700;
}

.metric-icon {
    width: 34px; height: 34px;
    display: flex; align-items: center; justify-content: center;
    border-radius: 10px;
    background: rgba(99,102,241,0.14);
    font-size: 1rem;
}

.metric-value {
    color: #f5f8fc;
    font-size: 1.8rem;
    font-weight: 800;
    margin-top: 10px;
    letter-spacing: -0.02em;
}

.metric-sub {color: #7f90aa; font-size: 0.78rem; margin-top: 4px;}

/* ---------- SECTIONS ---------- */

.section-title {
    margin-top: 38px;
    margin-bottom: 4px;
    font-size: 1.45rem;
    font-weight: 750;
    color: #f4f7fb;
    display: flex;
    align-items: center;
    gap: 10px;
}

.section-title::before {
    content: "";
    width: 5px; height: 22px;
    border-radius: 4px;
    background: linear-gradient(180deg, #60a5fa, #8b5cf6);
}

.section-subtitle {margin-bottom: 18px; color: #7f8fa6; font-size: 0.9rem; padding-left: 15px;}

/* ---------- CHART CONTAINERS ---------- */

div[data-testid="stPlotlyChart"] {
    background: rgba(13, 24, 44, 0.65);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 18px;
    padding: 10px 8px 4px;
    margin-top: 10px;
    margin-bottom: 14px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.18);
}

/* breathing room around inputs (sliders, selects, radios) */
div[data-testid="stSlider"], div[data-testid="stSelectbox"], div[data-testid="stRadio"] {margin-bottom: 10px;}

/* ---------- INSIGHT ---------- */

.insight {
    background: linear-gradient(135deg, rgba(59, 90, 180, 0.20), rgba(88, 50, 160, 0.16));
    border: 1px solid rgba(130,150,240,0.18);
    border-left: 4px solid #8b5cf6;
    border-radius: 16px;
    padding: 20px 24px;
    margin-top: 20px;
}

.insight-title {color: #e2e9ff; font-weight: 700; margin-bottom: 7px; font-size: 1rem;}
.insight-text {color: #a8b5ca; line-height: 1.7; font-size: 0.92rem;}
.insight-text strong {color: #ffffff;}

/* ---------- PIPELINE STEPS ---------- */

.pipeline {display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin-top: 8px;}

.step {
    background: rgba(16, 29, 52, 0.85);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 16px;
    text-align: center;
    transition: all .2s ease;
}

.step:hover {border-color: rgba(96,165,250,0.4); transform: translateY(-2px);}
.step-num {color: #8b9cff; font-weight: 800; font-size: 0.8rem; letter-spacing: 0.1em;}
.step-icon {font-size: 1.5rem; margin: 6px 0;}
.step-name {color: #dbe4f3; font-size: 0.82rem; font-weight: 600;}

@media (max-width: 900px) {
    .pipeline {grid-template-columns: repeat(2, 1fr);}
    .hero {padding: 30px 26px;}
}

/* ---------- STATUS ---------- */

.status {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 7px 12px; border-radius: 999px;
    background: rgba(72,188,126,0.10);
    border: 1px solid rgba(72,188,126,0.22);
    color: #8fd7af; font-size: 0.78rem; font-weight: 650;
}

.status-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #61cf91;
    box-shadow: 0 0 0 0 rgba(97,207,145,0.7);
    animation: pulse 1.8s infinite;
}

@keyframes pulse {
    0% {box-shadow: 0 0 0 0 rgba(97,207,145,0.6);}
    70% {box-shadow: 0 0 0 8px rgba(97,207,145,0);}
    100% {box-shadow: 0 0 0 0 rgba(97,207,145,0);}
}

/* ---------- SIDEBAR ---------- */

.side-brand {display: flex; align-items: center; gap: 12px; padding: 4px 4px 20px;}

.side-logo {
    width: 42px; height: 42px; border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.3rem;
    background: linear-gradient(135deg, #3b82f6, #8b5cf6);
    box-shadow: 0 8px 20px rgba(99,102,241,0.35);
}

.side-brand-title {color: #f4f7fb; font-size: 1.2rem; font-weight: 800; letter-spacing: 0.04em;}
.side-brand-sub {color: #718198; font-size: 0.76rem; margin-top: 2px;}

.side-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 14px;
    padding: 14px 16px;
    margin-top: 8px;
}

.side-card-label {color: #6f7f96; font-size: 0.7rem; letter-spacing: 0.14em; font-weight: 700; text-transform: uppercase;}
.side-card-value {color: #e3eaf5; font-size: 1.05rem; font-weight: 700; margin-top: 4px;}
.side-card-sub {color: #8292a8; font-size: 0.78rem; margin-top: 2px;}

/* ---------- SIDEBAR NAVIGATION (bigger, pill style) ---------- */

section[data-testid="stSidebar"] div[role="radiogroup"] {gap: 6px; width: 100%;}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    width: 100%;
    padding: 12px 16px !important;
    margin: 0 !important;
    border-radius: 14px;
    border: 1px solid transparent;
    background: transparent;
    cursor: pointer;
    transition: all .18s ease;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {display: none;}

section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    font-size: 1.02rem !important;
    font-weight: 600 !important;
    color: #a9b7cc !important;
    letter-spacing: 0.005em;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(255,255,255,0.05);
    border-color: rgba(255,255,255,0.06);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover p {color: #ffffff !important;}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(59,130,246,0.26), rgba(139,92,246,0.18));
    border-color: rgba(139,92,246,0.45);
    box-shadow: 0 8px 22px rgba(59,130,246,0.18), inset 3px 0 0 #a78bfa;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {color: #ffffff !important;}

/* main-area radios (e.g. MAE / RMSE) */
div[data-testid="stRadio"] label p {font-weight: 600;}

/* ---------- TABLES ---------- */

.sp-table-wrap {
    overflow-x: auto;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.07);
    background: rgba(13, 24, 44, 0.78);
    box-shadow: 0 14px 40px rgba(0,0,0,0.22);
    margin-top: 6px;
}

.sp-table {
    width: 100%;
    display: table !important;
    border-collapse: collapse !important;
    margin: 0 !important;
    font-size: 0.92rem;
    font-variant-numeric: tabular-nums;
}

.sp-table th, .sp-table td {
    border: none !important;
    white-space: nowrap;
}

.sp-table thead th {
    text-align: left;
    padding: 15px 18px !important;
    background: linear-gradient(90deg, rgba(59,130,246,0.18), rgba(139,92,246,0.15)) !important;
    color: #b4c3dc !important;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    border-bottom: 1px solid rgba(255,255,255,0.08) !important;
}

.sp-table tbody td {
    padding: 14px 18px !important;
    color: #d7e0ee;
    border-bottom: 1px solid rgba(255,255,255,0.045) !important;
    vertical-align: middle;
}

.sp-table .num {text-align: right;}
.sp-table tbody tr {transition: background .15s ease;}
.sp-table tbody tr:nth-child(even) {background: rgba(255,255,255,0.018);}
.sp-table tbody tr:hover {background: rgba(96,165,250,0.09);}
.sp-table tbody tr:last-child td {border-bottom: none !important;}

.sp-table tr.best {background: linear-gradient(90deg, rgba(139,92,246,0.22), rgba(139,92,246,0.03)) !important;}
.sp-table tr.best td:first-child {box-shadow: inset 4px 0 0 #a78bfa;}

.rank {
    display: inline-flex; align-items: center; justify-content: center;
    width: 30px; height: 30px; border-radius: 9px;
    font-weight: 800; font-size: 0.8rem;
    background: rgba(255,255,255,0.06); color: #9fb0c8;
}
.rank.r1 {background: linear-gradient(135deg, #fde68a, #f59e0b); color: #2a1a00;}
.rank.r2 {background: linear-gradient(135deg, #f1f5f9, #94a3b8); color: #111827;}
.rank.r3 {background: linear-gradient(135deg, #fdba74, #c2410c); color: #2a1000;}

.cell-strong {font-weight: 700; color: #ffffff;}
.cell-muted {color: #7f90aa; font-size: 0.78rem; margin-top: 2px;}

.chip {
    display: inline-block; padding: 4px 11px; border-radius: 999px;
    font-size: 0.74rem; font-weight: 650;
    background: rgba(167,139,250,0.12); color: #c4b5fd; border: 1px solid rgba(167,139,250,0.25);
}
.chip.hourly {background: rgba(45,212,191,0.12); color: #5eead4; border-color: rgba(45,212,191,0.28);}
.chip.daily {background: rgba(96,165,250,0.12); color: #93c5fd; border-color: rgba(96,165,250,0.28);}

.pill {
    display: inline-block; min-width: 66px; text-align: center;
    padding: 4px 10px; border-radius: 8px;
    font-weight: 700; font-size: 0.82rem;
}
.pill.good {background: rgba(52,211,153,0.14); color: #6ee7b7; border: 1px solid rgba(52,211,153,0.25);}
.pill.mid {background: rgba(251,191,36,0.13); color: #fcd34d; border: 1px solid rgba(251,191,36,0.25);}
.pill.bad {background: rgba(248,113,113,0.13); color: #fca5a5; border: 1px solid rgba(248,113,113,0.25);}

.bar-cell {display: flex; align-items: center; justify-content: flex-end; gap: 12px;}
.mini-bar {width: 110px; height: 7px; border-radius: 99px; background: rgba(255,255,255,0.07); overflow: hidden;}
.mini-bar span {display: block; height: 100%; border-radius: 99px; background: linear-gradient(90deg, #60a5fa, #a78bfa);}
.mini-bar.hot span {background: linear-gradient(90deg, #fb923c, #f87171);}

.delta-up {color: #fca5a5; font-weight: 700;}
.delta-down {color: #6ee7b7; font-weight: 700;}

.table-note {color: #6f7f96; font-size: 0.78rem; margin-top: 10px; padding-left: 4px;}

/* ---------- FOOTER ---------- */

.footer {
    text-align: center;
    margin-top: 60px;
    padding-top: 22px;
    border-top: 1px solid rgba(255,255,255,0.06);
    color: #5f6e82;
    font-size: 0.76rem;
    line-height: 1.8;
}
</style>
""")


# ============================================================
# DATA
# ============================================================

@st.cache_data
def load_main_data():

    path = CLEAN_DATA if CLEAN_DATA.exists() else FEATURE_DATA

    if not path.exists():
        return pd.DataFrame()

    data = pd.read_csv(path)

    datetime_col = None
    for col in ["Datetime", "datetime", "ds"]:
        if col in data.columns:
            datetime_col = col
            break
    if datetime_col is None:
        datetime_col = data.columns[0]

    data[datetime_col] = pd.to_datetime(data[datetime_col], errors="coerce")
    data = data.dropna(subset=[datetime_col]).sort_values(datetime_col)

    if "AEP_MW" not in data.columns:
        candidates = [c for c in data.columns if "AEP" in c.upper() or "MW" in c.upper()]
        if candidates:
            data["AEP_MW"] = pd.to_numeric(data[candidates[0]], errors="coerce")

    data["AEP_MW"] = pd.to_numeric(data["AEP_MW"], errors="coerce")
    data = data.dropna(subset=["AEP_MW"])
    data = data.rename(columns={datetime_col: "Datetime"})

    return data


@st.cache_data
def load_models():

    if not MODEL_COMPARISON.exists():
        return pd.DataFrame()

    data = pd.read_csv(MODEL_COMPARISON)

    if "MAPE (%)" in data.columns:
        data["MAPE"] = data["MAPE (%)"]
    elif "MAPE" not in data.columns:
        for col in data.columns:
            if "MAPE" in col.upper():
                data["MAPE"] = data[col]
                break

    for col in ["MAE", "RMSE", "MAPE"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    return data


@st.cache_data
def load_anomaly_data():

    if not ANOMALIES.exists():
        return pd.DataFrame()

    data = pd.read_csv(ANOMALIES)

    if "Datetime" in data.columns:
        data["Datetime"] = pd.to_datetime(data["Datetime"], errors="coerce")

    return data


df = load_main_data()
models = load_models()
anomalies = load_anomaly_data()

if df.empty:
    st.error("SmartPower data could not be loaded. Please check the outputs folder.")
    st.stop()


# ============================================================
# PLOT STYLE
# ============================================================

BLUE = "#60a5fa"
VIOLET = "#a78bfa"
TEAL = "#2dd4bf"
RED = "#f87171"
COLORWAY = [BLUE, VIOLET, TEAL, "#f472b6", "#fbbf24", "#34d399"]

PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#aebbd0", family="Inter, sans-serif"),
    colorway=COLORWAY,
    margin=dict(l=20, r=20, t=60, b=20),
    hovermode="x unified",
    hoverlabel=dict(bgcolor="#111c33", bordercolor="#334", font=dict(color="#e8eef7")),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    xaxis=dict(showgrid=False, zeroline=False),
    yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.055)", zeroline=False),
)

TITLE_FONT = dict(size=17, color="#e9eef8")
PLOT_CONFIG = {"displaylogo": False}


def show(fig):
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)


# ============================================================
# HERO
# ============================================================

render_html("""
<div class="hero">
    <div class="hero-kicker">⚡ SmartPower · Electricity Intelligence</div>
    <div class="hero-title">
        Electricity intelligence,<br>
        <span class="grad">from demand to prediction.</span>
    </div>
    <div class="hero-description">
        SmartPower analyses historical electricity consumption,
        identifies temporal demand patterns, compares forecasting
        models, predicts future demand, and detects unusual
        consumption behaviour using machine learning.
    </div>
    <div class="hero-tags">
        <span class="hero-tag">📈 Time-Series Analytics</span>
        <span class="hero-tag">🔮 Forecasting</span>
        <span class="hero-tag">🤖 Machine Learning</span>
        <span class="hero-tag">🧩 Pattern Discovery</span>
        <span class="hero-tag">🚨 Anomaly Detection</span>
    </div>
</div>
""")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    render_html("""
    <div class="side-brand">
        <div class="side-logo">⚡</div>
        <div>
            <div class="side-brand-title">SMARTPOWER</div>
            <div class="side-brand-sub">Intelligent electricity analytics</div>
        </div>
    </div>
    <div class="status"><span class="status-dot"></span>Analytics system online</div>
    """)

    st.write("")

    page = st.radio(
        "Navigation",
        ["Overview", "Forecast Lab", "Model Performance", "Pattern Explorer", "Anomaly Monitor"],
        format_func=lambda p: {
            "Overview": "🏠  Overview",
            "Forecast Lab": "🔮  Forecast Lab",
            "Model Performance": "🏆  Model Performance",
            "Pattern Explorer": "🧩  Pattern Explorer",
            "Anomaly Monitor": "🚨  Anomaly Monitor",
        }[p],
        label_visibility="collapsed",
    )

    st.markdown("---")

    render_html(f"""
    <div class="side-card">
        <div class="side-card-label">Dataset</div>
        <div class="side-card-value">{len(df):,} observations</div>
        <div class="side-card-sub">
            {df['Datetime'].min().strftime('%d %b %Y')} → {df['Datetime'].max().strftime('%d %b %Y')}
        </div>
    </div>
    <div class="side-card">
        <div class="side-card-label">Region</div>
        <div class="side-card-value">AEP · Hourly load</div>
        <div class="side-card-sub">American Electric Power (MW)</div>
    </div>
    """)


# ============================================================
# GLOBAL METRICS
# ============================================================

observations = len(df)
average_demand = df["AEP_MW"].mean()
peak_demand = df["AEP_MW"].max()

best_model = "—"
best_mape = np.nan

if not models.empty and "MAPE" in models.columns:
    models = models.dropna(subset=["MAPE"])
    if not models.empty:
        best_row = models.loc[models["MAPE"].idxmin()]
        best_model = str(best_row["Model"])
        best_mape = float(best_row["MAPE"])


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    section("System overview", "A high-level view of electricity demand and the SmartPower analytics pipeline.")

    c1, c2, c3, c4 = st.columns(4)
    mape_text = f"{best_mape:.2f}%" if not np.isnan(best_mape) else "N/A"

    with c1:
        metric_card("Observations", f"{observations:,}", "Hourly demand records", "🗂️")
    with c2:
        metric_card("Average demand", f"{average_demand:,.0f} MW", "Long-term average load", "⚖️")
    with c3:
        metric_card("Peak demand", f"{peak_demand:,.0f} MW", "Maximum recorded demand", "🔺")
    with c4:
        metric_card("Best model", best_model, f"Lowest MAPE · {mape_text}", "🏆")

    section("Historical electricity demand", "Long-term demand behaviour across the complete AEP dataset.")

    daily = df.set_index("Datetime")["AEP_MW"].resample("D").mean().reset_index()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily["Datetime"],
            y=daily["AEP_MW"],
            mode="lines",
            name="Daily average",
            line=dict(width=1.4, color=BLUE),
            fill="tozeroy",
            fillcolor="rgba(96,165,250,0.10)",
            hovertemplate="%{x|%d %b %Y}<br>%{y:,.0f} MW<extra></extra>",
        )
    )
    fig.update_layout(**PLOT_LAYOUT, height=430, title="Daily electricity demand", title_font=TITLE_FONT)
    fig.update_yaxes(range=[daily["AEP_MW"].min() * 0.9, daily["AEP_MW"].max() * 1.05])
    fig.update_xaxes(
        rangeslider=dict(visible=True, bgcolor="rgba(255,255,255,0.03)", thickness=0.06),
        rangeselector=dict(
            buttons=[
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(count=3, label="3Y", step="year", stepmode="backward"),
                dict(step="all", label="All"),
            ],
            bgcolor="rgba(255,255,255,0.05)",
            activecolor="rgba(139,92,246,0.45)",
            font=dict(color="#dbe4f3"),
        ),
    )
    show(fig)

    col1, col2 = st.columns(2)

    with col1:
        fig_dist = px.histogram(df, x="AEP_MW", nbins=70, marginal="box", color_discrete_sequence=[VIOLET])
        fig_dist.update_layout(**PLOT_LAYOUT, height=370, showlegend=False,
                               title="Consumption distribution", title_font=TITLE_FONT)
        fig_dist.update_traces(marker_line_width=0, opacity=0.85)
        show(fig_dist)

    with col2:
        recent = df.tail(min(len(df), 24 * 60))
        fig_recent = px.line(recent, x="Datetime", y="AEP_MW", color_discrete_sequence=[TEAL])
        fig_recent.update_traces(line=dict(width=1.3))
        fig_recent.update_layout(**PLOT_LAYOUT, height=370, showlegend=False,
                                 title="Recent hourly demand · last 60 days", title_font=TITLE_FONT)
        show(fig_recent)

    section("SmartPower pipeline", "From raw electricity readings to intelligent decisions.")

    render_html("""
    <div class="pipeline">
        <div class="step"><div class="step-num">01</div><div class="step-icon">🧹</div><div class="step-name">Data preparation</div></div>
        <div class="step"><div class="step-num">02</div><div class="step-icon">🛠️</div><div class="step-name">Feature engineering</div></div>
        <div class="step"><div class="step-num">03</div><div class="step-icon">🔮</div><div class="step-name">Forecasting models</div></div>
        <div class="step"><div class="step-num">04</div><div class="step-icon">📊</div><div class="step-name">Model evaluation</div></div>
        <div class="step"><div class="step-num">05</div><div class="step-icon">🚨</div><div class="step-name">Anomaly detection</div></div>
        <div class="step"><div class="step-num">06</div><div class="step-icon">🖥️</div><div class="step-name">Interactive analytics</div></div>
    </div>
    """)

    insight(
        "From raw electricity readings to intelligent decisions",
        "SmartPower combines data preprocessing, temporal feature engineering, "
        "statistical forecasting, machine learning, deep learning and anomaly "
        "detection into one analytical workflow.",
    )


# ============================================================
# FORECAST LAB
# ============================================================

elif page == "Forecast Lab":

    section("Forecast Lab", "Explore demand behaviour and the temporal signals used for forecasting.")

    window = st.select_slider(
        "Historical window",
        options=[7, 14, 30, 90, 180, 365],
        value=30,
        format_func=lambda x: f"Last {x} days",
    )

    recent = df.tail(window * 24).copy()
    recent["Rolling 24h"] = recent["AEP_MW"].rolling(24, min_periods=1).mean()

    k1, k2, k3 = st.columns(3)
    with k1:
        metric_card("Window average", f"{recent['AEP_MW'].mean():,.0f} MW", f"Last {window} days", "📉")
    with k2:
        metric_card("Window peak", f"{recent['AEP_MW'].max():,.0f} MW",
                    recent.loc[recent["AEP_MW"].idxmax(), "Datetime"].strftime("%d %b %Y, %H:%M"), "🔺")
    with k3:
        metric_card("Window low", f"{recent['AEP_MW'].min():,.0f} MW",
                    recent.loc[recent["AEP_MW"].idxmin(), "Datetime"].strftime("%d %b %Y, %H:%M"), "🔻")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent["Datetime"], y=recent["AEP_MW"], mode="lines",
                             name="Actual demand", line=dict(width=1.2, color=BLUE), opacity=0.75))
    fig.add_trace(go.Scatter(x=recent["Datetime"], y=recent["Rolling 24h"], mode="lines",
                             name="24h rolling mean", line=dict(width=2.6, color=VIOLET)))
    fig.update_layout(**PLOT_LAYOUT, height=470, title=f"Demand behaviour · Last {window} days", title_font=TITLE_FONT)
    show(fig)

    section("Forecasting signals", "Explore the engineered temporal variables used by the forecasting models.")

    features = ["hour", "day_of_week", "day", "month", "year", "week_of_year",
                "lag_1", "lag_24", "lag_168", "rolling_mean_24", "rolling_mean_168"]
    available = [f for f in features if f in df.columns]

    if available:
        selected = st.selectbox("Select forecasting feature", available)

        feature_data = df[["Datetime", "AEP_MW", selected]].tail(min(len(df), 24 * 90))

        fig_feature = go.Figure()
        fig_feature.add_trace(go.Scatter(x=feature_data["Datetime"], y=feature_data["AEP_MW"],
                                         mode="lines", name="Demand", line=dict(color=BLUE, width=1.2),
                                         opacity=0.6))
        fig_feature.add_trace(go.Scatter(x=feature_data["Datetime"], y=feature_data[selected],
                                         mode="lines", name=selected, line=dict(width=2, color=TEAL),
                                         yaxis="y2"))
        fig_feature.update_layout(
            **PLOT_LAYOUT,
            height=420,
            title=f"Demand vs {selected}",
            title_font=TITLE_FONT,
            yaxis2=dict(title=selected, overlaying="y", side="right", showgrid=False),
        )
        show(fig_feature)
    else:
        st.info("Engineered feature columns were not found in the loaded dataset.")

    insight(
        "Why the forecasting stack matters",
        "SmartPower evaluates multiple forecasting families instead of depending on a "
        "single technique. Statistical models capture trend and seasonality, XGBoost "
        "learns nonlinear relationships from engineered temporal features, while LSTM "
        "learns sequential dependencies from historical demand.",
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    section("Model Performance",
            "Benchmarking statistical, machine-learning and deep-learning forecasting approaches.")

    if models.empty:
        st.warning("FINAL_model_comparison.csv was not found.")

    else:
        best = models.loc[models["MAPE"].idxmin()]

        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Top performer", best["Model"], "Lowest test MAPE", "🏆")
        with c2:
            metric_card("Best MAPE", f"{best['MAPE']:.2f}%", "Prediction error", "🎯")
        with c3:
            metric_card("Models evaluated", f"{len(models)}", "Forecasting approaches", "🧪")

        ranked = models.sort_values("MAPE", ascending=False)
        bar_colors = [VIOLET if m == best["Model"] else "rgba(96,165,250,0.55)" for m in ranked["Model"]]

        fig_mape = go.Figure(
            go.Bar(
                x=ranked["MAPE"], y=ranked["Model"], orientation="h",
                marker=dict(color=bar_colors),
                text=[f"{v:.2f}%" for v in ranked["MAPE"]], textposition="outside",
                hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
            )
        )
        fig_mape.update_layout(**PLOT_LAYOUT, height=420, title="Model accuracy · MAPE (lower is better)",
                               title_font=TITLE_FONT, xaxis_title="MAPE (%)", yaxis_title="")
        fig_mape.update_layout(hovermode="closest")
        show(fig_mape)

        metric = st.radio("Evaluation metric", ["MAE", "RMSE"], horizontal=True)

        if metric in models.columns:
            ranked_m = models.sort_values(metric, ascending=False)
            fig_metric = go.Figure(
                go.Bar(
                    x=ranked_m[metric], y=ranked_m["Model"], orientation="h",
                    marker=dict(color=ranked_m[metric], colorscale=[[0, TEAL], [1, "#3b82f6"]]),
                    text=[f"{v:,.0f}" for v in ranked_m[metric]], textposition="outside",
                    hovertemplate="%{y}: %{x:,.0f} MW<extra></extra>",
                )
            )
            fig_metric.update_layout(**PLOT_LAYOUT, height=400, title=f"Model comparison · {metric}",
                                     title_font=TITLE_FONT, xaxis_title=f"{metric} (MW)", yaxis_title="")
            fig_metric.update_layout(hovermode="closest")
            show(fig_metric)

        section("Benchmark results", "All models ranked by test MAPE — lower is better.")

        render_models_table(models)

        insight(
            "Model selection insight",
            f"<strong>{best['Model']}</strong> achieved the lowest benchmark MAPE of "
            f"<strong>{best['MAPE']:.2f}%</strong>. This highlights the effectiveness of "
            "combining temporal feature engineering with nonlinear machine learning for "
            "electricity-demand forecasting.",
        )


# ============================================================
# PATTERN EXPLORER
# ============================================================

elif page == "Pattern Explorer":

    section("Pattern Explorer", "Discover how electricity demand changes across hours, weekdays and seasons.")

    temp = df.copy()
    temp["Hour"] = temp["Datetime"].dt.hour
    temp["Weekday"] = temp["Datetime"].dt.day_name()
    temp["Month"] = temp["Datetime"].dt.month

    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    pattern = st.selectbox("Pattern dimension", ["Hour of day", "Day of week", "Month"])

    if pattern == "Hour of day":
        grouped = temp.groupby("Hour")["AEP_MW"].mean().reset_index()
        x_col, title = "Hour", "Average demand by hour"
    elif pattern == "Day of week":
        grouped = temp.groupby("Weekday")["AEP_MW"].mean().reindex(weekday_order).reset_index()
        x_col, title = "Weekday", "Average demand by weekday"
    else:
        grouped = temp.groupby("Month")["AEP_MW"].mean().reset_index()
        grouped["Month"] = grouped["Month"].apply(lambda m: month_names[int(m) - 1])
        x_col, title = "Month", "Average demand by month"

    fig_pattern = go.Figure(
        go.Bar(
            x=grouped[x_col], y=grouped["AEP_MW"],
            marker=dict(color=grouped["AEP_MW"], colorscale=[[0, "#1e3a8a"], [0.5, BLUE], [1, VIOLET]]),
            hovertemplate="%{x}: %{y:,.0f} MW<extra></extra>",
        )
    )
    fig_pattern.update_layout(**PLOT_LAYOUT, height=430, title=title, title_font=TITLE_FONT,
                              yaxis_title="Average demand (MW)")
    fig_pattern.update_yaxes(range=[grouped["AEP_MW"].min() * 0.9, grouped["AEP_MW"].max() * 1.03])
    show(fig_pattern)

    section("Demand intensity map", "Average electricity demand across every hour of the week.")

    heat = temp.pivot_table(index="Weekday", columns="Hour", values="AEP_MW", aggfunc="mean")
    heat = heat.reindex(weekday_order)

    fig_heat = go.Figure(
        data=go.Heatmap(
            z=heat.values,
            x=heat.columns,
            y=heat.index,
            colorscale=[[0, "#0b1530"], [0.35, "#1e40af"], [0.7, "#7c3aed"], [1, "#f0abfc"]],
            xgap=2,
            ygap=2,
            hovertemplate="Day: %{y}<br>Hour: %{x}:00<br>Average demand: %{z:,.0f} MW<extra></extra>",
            colorbar=dict(title="MW", outlinewidth=0),
        )
    )
    fig_heat.update_layout(**PLOT_LAYOUT, height=460, title="Average demand · hour × weekday",
                           title_font=TITLE_FONT, xaxis_title="Hour of day", yaxis_title="")
    fig_heat.update_layout(hovermode="closest")
    show(fig_heat)

    insight(
        "What the patterns reveal",
        "Electricity demand is strongly structured by time. Hourly, weekly and seasonal "
        "behaviour provides important information for forecasting models and helps "
        "distinguish normal demand cycles from unusual consumption behaviour.",
    )


# ============================================================
# ANOMALY MONITOR
# ============================================================

elif page == "Anomaly Monitor":

    section("Anomaly Monitor",
            "Identify unusual electricity-consumption behaviour and investigate irregular events.")

    if anomalies.empty:
        st.warning("anomalies.csv was not found.")

    else:
        score_col = next((c for c in anomalies.columns if "score" in c.lower()), None)
        flag_col = next(
            (c for c in anomalies.columns if "anomaly" in c.lower() and "score" not in c.lower()),
            None,
        )

        if flag_col is not None:
            try:
                anomaly_rows = anomalies[anomalies[flag_col].astype(bool)].copy()
            except Exception:
                anomaly_rows = anomalies.copy()
        else:
            anomaly_rows = anomalies.copy()

        anomaly_count = len(anomaly_rows)

        if score_col is not None and not anomaly_rows.empty:
            top_anomaly = anomaly_rows.loc[anomaly_rows[score_col].idxmax()]
            max_score = float(top_anomaly[score_col])
        else:
            top_anomaly = None
            max_score = np.nan

        if top_anomaly is not None:
            value = top_anomaly.get("AEP_MW", np.nan)
            value_text = f"{float(value):,.0f} MW" if pd.notna(value) else "N/A"
        else:
            value_text = "N/A"

        score_text = f"{max_score:.2f}" if not np.isnan(max_score) else "N/A"

        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Detected events", f"{anomaly_count:,}", "Flagged observations", "🚨")
        with c2:
            metric_card("Top anomaly demand", value_text, "Load at highest-score event", "⚡")
        with c3:
            metric_card("Peak anomaly score", score_text, "Detection intensity", "📡")

        if "Datetime" in anomaly_rows.columns and "AEP_MW" in anomaly_rows.columns:

            # anomalies.csv may contain only the flagged rows, so draw the
            # demand line from the full dataset and overlay the anomalies on it.
            focus_ts = None
            if top_anomaly is not None and pd.notna(top_anomaly.get("Datetime")):
                focus_ts = top_anomaly["Datetime"]
            elif not anomaly_rows.empty and pd.notna(anomaly_rows["Datetime"].iloc[0]):
                focus_ts = anomaly_rows["Datetime"].iloc[0]

            views = ["Around top anomaly", "Full history"] if focus_ts is not None else ["Full history"]
            view = st.radio("Timeline view", views, horizontal=True)

            if view == "Around top anomaly":
                lo, hi = focus_ts - pd.Timedelta(days=10), focus_ts + pd.Timedelta(days=10)
                base = df[(df["Datetime"] >= lo) & (df["Datetime"] <= hi)]
                marks = anomaly_rows[(anomaly_rows["Datetime"] >= lo) & (anomaly_rows["Datetime"] <= hi)]
                base_name = "Hourly demand"
            else:
                base = df.set_index("Datetime")["AEP_MW"].resample("D").mean().reset_index()
                marks = anomaly_rows
                base_name = "Daily average demand"

            fig_anomaly = go.Figure()
            fig_anomaly.add_trace(
                go.Scatter(x=base["Datetime"], y=base["AEP_MW"], mode="lines",
                           name=base_name, line=dict(width=1.2, color=BLUE),
                           fill="tozeroy", fillcolor="rgba(96,165,250,0.08)", opacity=0.85)
            )
            if focus_ts is not None:
                fig_anomaly.add_vline(x=focus_ts, line_width=1, line_dash="dot",
                                      line_color="rgba(248,113,113,0.6)")
            if not marks.empty:
                fig_anomaly.add_trace(
                    go.Scatter(
                        x=marks["Datetime"], y=marks["AEP_MW"], mode="markers",
                        name="Anomaly",
                        marker=dict(size=13, symbol="diamond", color=RED,
                                    line=dict(width=1.5, color="#fff5f5")),
                        hovertemplate="%{x|%d %b %Y %H:%M}<br>%{y:,.0f} MW<extra>Anomaly</extra>",
                    )
                )

            y_vals = pd.concat([base["AEP_MW"], marks["AEP_MW"]]).dropna()
            if not y_vals.empty:
                fig_anomaly.update_yaxes(range=[y_vals.min() * 0.9, y_vals.max() * 1.06])

            fig_anomaly.update_layout(**PLOT_LAYOUT, height=470, title=f"Anomaly timeline · {view.lower()}",
                                      title_font=TITLE_FONT, yaxis_title="Demand (MW)")
            show(fig_anomaly)

        section("Flagged observations", "Top 50 events, sorted by anomaly score.")

        render_anomaly_table(anomaly_rows, score_col)

        if top_anomaly is not None:
            if "Datetime" in top_anomaly.index and pd.notna(top_anomaly["Datetime"]):
                date_text = top_anomaly["Datetime"].strftime("%d %b %Y, %H:%M")
            else:
                date_text = "Unknown timestamp"

            insight(
                "Highest-priority anomaly",
                f"The strongest detected irregularity occurs around <strong>{date_text}</strong>. "
                f"The anomaly score reached <strong>{max_score:.2f}</strong>, indicating behaviour "
                "that substantially differs from the normal consumption pattern.",
            )


# ============================================================
# FOOTER
# ============================================================

render_html("""
<div class="footer">
    ⚡ SmartPower · Electricity Intelligence Platform<br>
    Forecasting · Pattern Discovery · Anomaly Detection · Machine Learning
</div>
""")