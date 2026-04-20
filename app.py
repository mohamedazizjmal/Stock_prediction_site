import streamlit as st
from textwrap import dedent
from datetime import datetime

st.set_page_config(
    page_title="TradeNova — AI Stock Intelligence",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

from components.sidebar import render_sidebar
from components.eda_dashboard import render_overview, render_eda
from components.prediction_dashboard import run_linear_regression, run_lstm, run_xgboost
from components.metrics_dashboard import render_model_comparison
from src.data_fetcher import fetch_stock_data, get_company_info, get_market_snapshots


def _pick_best_model(results: dict, metric_name: str) -> tuple[str | None, float | None]:
    """Pick the best model by a lower-is-better metric from available out-of-sample results."""
    scored = {
        model_name: payload["metrics"].get(metric_name)
        for model_name, payload in results.items()
        if payload and payload.get("metrics") and metric_name in payload["metrics"]
    }
    if not scored:
        return None, None

    winner = min(scored, key=scored.get)
    return winner, float(scored[winner])


def _render_next_day_summary(results: dict, preferred_model: str | None = None):
    """Render a clear summary of next-trading-day forecast outputs."""
    if not results:
        return

    rows = []
    for model_name, payload in results.items():
        if not payload:
            continue
        forecast = payload.get("next_day_forecast")
        forecast_date = payload.get("forecast_date")
        if forecast is None or forecast_date is None:
            continue
        rows.append(
            {
                "Model": model_name,
                "Forecast Date": forecast_date.strftime("%Y-%m-%d"),
                "Predicted Close": float(forecast),
            }
        )

    if not rows:
        st.info("No forward next-day forecast is available from the selected model(s).")
        return

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="winner-card fade-in">
        <div class="trophy">NEXT DAY</div>
        <h3>Clear Forecast Result</h3>
        <p>The values below are the model's forward prediction for the next trading day.</p>
    </div>
    """, unsafe_allow_html=True)

    summary_df = rows
    if preferred_model:
        preferred = [r for r in rows if r["Model"] == preferred_model]
        if preferred:
            top = preferred[0]
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Selected Model", top["Model"])
            with c2:
                st.metric("Forecast Date", top["Forecast Date"])
            with c3:
                st.metric("Predicted Close", f"${top['Predicted Close']:,.2f}")

            # Put selected model first in the table.
            non_selected = [r for r in rows if r["Model"] != preferred_model]
            summary_df = [top] + non_selected

    st.dataframe(
        [
            {
                "Model": r["Model"],
                "Forecast Date": r["Forecast Date"],
                "Predicted Close": f"${r['Predicted Close']:,.2f}",
            }
            for r in summary_df
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Forecast date is the next trading day (business day), not always the next calendar day."
    )


def inject_custom_css():
    """Inject ORACLE-inspired dark terminal aesthetic."""
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@400;500;600;700;800&family=Instrument+Serif:ital@0;1&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    :root {
        --bg: #080a0f;
        --surface: #0d1117;
        --surface2: #131820;
        --border: #1e2530;
        --border2: #252e3d;
        --green: #00e5a0;
        --green-dim: rgba(0, 229, 160, 0.13);
        --red: #ff4d6a;
        --red-dim: rgba(255, 77, 106, 0.1);
        --amber: #f5a623;
        --amber-dim: rgba(245, 166, 35, 0.1);
        --blue: #4da9ff;
        --blue-dim: rgba(77, 169, 255, 0.08);
        --text: #e8edf5;
        --text2: #8a95a8;
        --text3: #4a5568;
    }

    .stApp {
        font-family: 'DM Mono', monospace;
        font-size: 13px;
        background: var(--bg);
    }

    .stApp::before {
        content: '';
        position: fixed;
        inset: 0;
        background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noise'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noise)' opacity='0.03'/%3E%3C/svg%3E");
        pointer-events: none;
        z-index: 9999;
        opacity: 0.3;
    }

    .block-container {
        max-width: 1360px;
        padding-top: 2.3rem;
    }

    .oracle-ticker {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 12px;
        margin-bottom: 0.8rem;
        overflow: hidden;
    }
    .oracle-live {
        background: var(--green-dim);
        color: var(--green);
        border: 1px solid rgba(0,229,160,0.35);
        border-radius: 100px;
        padding: 4px 10px;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        flex-shrink: 0;
    }
    .oracle-track {
        color: var(--text2);
        font-size: 11px;
        white-space: nowrap;
        overflow: hidden;
        width: 100%;
    }
    .oracle-track span { margin-right: 14px; }

    .oracle-nav {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 12px 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 14px;
        margin-bottom: 0.8rem;
    }
    .oracle-logo {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 22px;
        font-family: 'Syne', sans-serif;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: var(--text);
    }
    .oracle-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: var(--green);
        display: flex;
        animation: pulse 1.8s ease-out infinite;
    }
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.4; }
        100% { opacity: 1; }
    }

    .oracle-nav-ticker {
        flex: 1;
        min-width: 0;
        overflow: hidden;
        background: var(--surface2);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 6px 0;
    }
    .oracle-nav-track {
        display: inline-flex;
        align-items: center;
        white-space: nowrap;
        gap: 18px;
        padding-left: 12px;
        animation: oracleScroll 22s linear infinite;
    }
    .oracle-nav-item {
        font-size: 11px;
        color: var(--text2);
    }
    .oracle-nav-item strong {
        color: var(--text);
        font-weight: 700;
        margin-right: 6px;
    }
    .oracle-nav-item .up { color: var(--green); }
    .oracle-nav-item .down { color: var(--red); }

    @keyframes oracleScroll {
        0% { transform: translateX(0); }
        100% { transform: translateX(-50%); }
    }

    .oracle-hero {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 22px;
        padding: 30px;
        margin-bottom: 1.1rem;
        box-shadow: 0 18px 42px rgba(0,0,0,0.25);
    }
    .hero-chip {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: var(--green-dim);
        border: 1px solid rgba(0,229,160,0.35);
        color: var(--green);
        font-size: 11px;
        font-weight: 700;
        padding: 6px 14px;
        border-radius: 100px;
        margin-bottom: 16px;
    }
    .hero-title {
        font-size: clamp(34px, 4.5vw, 62px);
        font-family: 'Syne', sans-serif;
        font-weight: 800;
        line-height: 1.02;
        letter-spacing: -0.03em;
        color: var(--text);
        margin: 0 0 0.7rem 0;
    }
    .hero-title em {
        font-family: 'Instrument Serif', serif;
        font-style: italic;
        color: var(--green);
        font-weight: 400;
    }
    .hero-subtitle {
        color: var(--text2);
        font-size: 15px;
        line-height: 1.75;
        max-width: 760px;
        margin-bottom: 16px;
    }
    .hero-stats {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
    }
    .metric-box {
        background: var(--surface2);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 14px 16px;
        min-width: 170px;
    }
    .stat-val {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 24px;
        font-weight: 700;
        color: var(--text);
        letter-spacing: -0.01em;
    }
    .stat-label {
        color: var(--text3);
        font-size: 10px;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        margin-top: 4px;
    }

    .oracle-section-label {
        font-size: 10px;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: var(--green);
        margin-bottom: 8px;
        font-weight: 700;
    }
    .oracle-section-label::before {
        content: '';
        width: 18px;
        height: 3px;
        display: inline-block;
        border-radius: 100px;
        margin-right: 8px;
        vertical-align: middle;
        background: var(--green);
    }
    .oracle-section-title {
        color: var(--text);
        font-size: 1.35rem;
        font-weight: 800;
        margin: 0 0 6px 0;
        letter-spacing: -0.02em;
    }
    .oracle-section-sub {
        color: var(--text2);
        font-size: 12px;
        line-height: 1.7;
        margin: 0;
    }

    .kpi-card,
    .glass-card,
    .status-box,
    .winner-card,
    .company-banner {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        color: var(--text);
    }
    .kpi-card {
        padding: 1rem 1.2rem;
        transition: all 0.22s;
    }
    .kpi-card:hover,
    .glass-card:hover,
    .company-banner:hover {
        border-color: var(--border2);
        transform: translateY(-2px);
    }
    .kpi-label {
        color: var(--text3);
        font-size: 9px;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--text);
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: -0.01em;
    }
    .kpi-value.positive { color: var(--green); }
    .kpi-value.negative { color: var(--red); }

    .company-avatar {
        width: 48px;
        height: 48px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: var(--green-dim);
        border: 1px solid rgba(0,229,160,0.35);
        color: var(--green);
        font-weight: 800;
    }
    .company-details h2 { color: var(--text); }
    .company-meta .tag { color: var(--text2); }

    .stTabs [data-baseweb="tab-list"] {
        border-bottom: none;
        gap: 10px;
        padding: 6px 0 6px;
        margin-top: 12px;
        justify-content: flex-start;
        overflow-x: auto;
        scrollbar-width: thin;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }
    .stTabs [data-baseweb="tab"] {
        color: #dbe5f3;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-size: 13px;
        font-weight: 800;
        border: 1px solid #2a3648;
        border-radius: 12px;
        background: #111a27;
        padding: 0.56rem 1.15rem !important;
        margin: 0;
        min-height: 42px;
    }
    .stTabs [data-baseweb="tab"]:hover {
        border-color: #3a4f69;
        background: #152133;
        color: #f1f6ff;
    }
    .stTabs [aria-selected="true"] {
        color: var(--green) !important;
        border: 1px solid rgba(0,229,160,0.58) !important;
        background: rgba(0,229,160,0.12) !important;
        box-shadow: inset 0 0 0 1px rgba(0,229,160,0.22), 0 0 0 1px rgba(0,229,160,0.06);
    }

    section[data-testid="stSidebar"] {
        background: var(--surface);
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] > div { background: transparent; }
    section[data-testid="stSidebar"] * { color: var(--text2); }

    [data-testid="stMetric"] {
        background: var(--surface2);
        border: 1px solid var(--border);
        border-radius: 12px;
    }
    [data-testid="stMetricLabel"] { color: var(--text3) !important; }
    [data-testid="stMetricValue"] {
        color: var(--text) !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }

    .stDataFrame {
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
    }
    .streamlit-expanderHeader {
        background: var(--surface2);
        border-radius: 8px;
        color: var(--text2);
    }

    .status-box { padding: 2.4rem; text-align: center; }
    .status-box h3 { color: var(--text); font-weight: 800; margin-bottom: 0.5rem; }
    .status-box p { color: var(--text2); }

    .winner-card {
        background: linear-gradient(135deg, var(--green-dim), transparent);
        border-color: rgba(0,229,160,0.25);
        padding: 1.4rem 1.8rem;
        text-align: center;
    }
    .winner-card h3 { color: var(--green); margin: 0.5rem 0 0.2rem 0; }
    .winner-card p { color: var(--text2); }

    .stButton > button[kind="primary"] {
        background: var(--green);
        border: none;
        color: #000;
        border-radius: 10px;
        font-weight: 700;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        filter: brightness(1.04);
    }

    .custom-divider {
        height: 1px;
        background: var(--border);
        margin: 1.2rem 0;
        border: none;
    }

    .oracle-badge.bull {
        background: var(--green-dim);
        border: 1px solid rgba(0,229,160,0.25);
        color: var(--green);
    }
    .oracle-badge.bear {
        background: var(--red-dim);
        border: 1px solid rgba(255,77,106,0.25);
        color: var(--red);
    }
    .oracle-badge.hold {
        background: var(--amber-dim);
        border: 1px solid rgba(245,166,35,0.25);
        color: var(--amber);
    }

    .top-picks-wrap {
        margin: 1rem 0 1.2rem;
    }
    .top-picks-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        gap: 14px;
        margin-bottom: 14px;
        flex-wrap: wrap;
    }
    .top-picks-title {
        font-family: 'Syne', sans-serif;
        font-size: clamp(34px, 3.2vw, 54px);
        line-height: 0.95;
        color: var(--text);
        letter-spacing: -0.03em;
        margin: 0;
    }
    .top-picks-filters {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
    }
    .tp-pill {
        background: var(--surface2);
        border: 1px solid var(--border);
        color: var(--text2);
        border-radius: 999px;
        font-size: 11px;
        padding: 6px 14px;
        font-weight: 600;
    }
    .tp-pill.active {
        border-color: rgba(0,229,160,0.6);
        color: var(--green);
        box-shadow: inset 0 0 0 1px rgba(0,229,160,0.22);
    }

    .tp-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 14px;
    }
    .tp-card {
        background: linear-gradient(160deg, #091120 0%, #070b14 100%);
        border: 1px solid #243244;
        border-radius: 14px;
        padding: 16px;
        box-shadow: inset 0 0 0 1px rgba(255,255,255,0.02);
    }
    .tp-card:hover {
        border-color: #334760;
    }
    .tp-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    .tp-symbol {
        color: #f2f6fd;
        font-size: 36px;
        font-family: 'Syne', sans-serif;
        letter-spacing: -0.02em;
        line-height: 0.95;
        margin: 0;
    }
    .tp-company {
        color: #586579;
        font-size: 11px;
        margin-top: 3px;
    }
    .tp-badge {
        border-radius: 7px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 5px 10px;
    }
    .tp-badge.buy {
        background: rgba(0,229,160,0.15);
        border: 1px solid rgba(0,229,160,0.24);
        color: var(--green);
    }
    .tp-badge.sell {
        background: rgba(255,77,106,0.14);
        border: 1px solid rgba(255,77,106,0.24);
        color: var(--red);
    }
    .tp-badge.hold {
        background: rgba(245,166,35,0.14);
        border: 1px solid rgba(245,166,35,0.24);
        color: var(--amber);
    }
    .tp-chart {
        width: 100%;
        height: 88px;
        margin: 8px 0 10px;
    }
    .tp-bottom {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        gap: 14px;
    }
    .tp-price {
        color: #e9f0fb;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 40px;
        font-weight: 700;
        line-height: 0.95;
    }
    .tp-change {
        font-size: 12px;
        margin-top: 6px;
        font-weight: 600;
    }
    .tp-change.up { color: var(--green); }
    .tp-change.down { color: var(--red); }
    .tp-target {
        text-align: right;
    }
    .tp-target-label {
        color: #5c6a80;
        font-size: 10px;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .tp-target-value {
        margin-top: 3px;
        font-size: 34px;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
    }
    .tp-target-value.buy { color: var(--amber); }
    .tp-target-value.sell { color: var(--red); }
    .tp-target-value.hold { color: var(--amber); }

    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .fade-in { animation: fadeInUp 0.5s ease forwards; }
    .fade-in-delay-1 { animation: fadeInUp 0.5s 0.12s ease both; }
    .fade-in-delay-2 { animation: fadeInUp 0.5s 0.24s ease both; }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: visible; background: transparent; }

    @media (max-width: 960px) {
        .oracle-nav { padding: 10px 12px; }
        .oracle-logo { font-size: 18px; }
        .oracle-nav-ticker { display: none; }
        .oracle-hero { padding: 20px; }
        .metric-box { min-width: 130px; }
        .tp-grid { grid-template-columns: 1fr; }
        .tp-symbol { font-size: 28px; }
        .tp-price { font-size: 32px; }
        .tp-target-value { font-size: 26px; }
        .top-picks-title { font-size: clamp(28px, 7vw, 42px); }
    }
    </style>
    """, unsafe_allow_html=True)


def render_hero():
    """Render ORACLE-style ticker, nav, and hero header."""
    st.markdown("""
    <div class="oracle-ticker">
        <div class="oracle-live">LIVE</div>
        <div class="oracle-track">
            <span>AAPL +2.14%</span>
            <span>NVDA +4.31%</span>
            <span>TSLA -1.87%</span>
            <span>MSFT +0.92%</span>
            <span>META +3.21%</span>
            <span>SPY -0.18%</span>
            <span>BTC +5.02%</span>
        </div>
    </div>

    <div class="oracle-nav fade-in">
        <div class="oracle-logo"><span class="oracle-dot"></span> TradeNova</div>
        <div class="oracle-nav-ticker">
            <div class="oracle-nav-track">
                <span class="oracle-nav-item"><strong>AAPL</strong><span class="up">+2.14%</span></span>
                <span class="oracle-nav-item"><strong>NVDA</strong><span class="up">+4.31%</span></span>
                <span class="oracle-nav-item"><strong>TSLA</strong><span class="down">-1.87%</span></span>
                <span class="oracle-nav-item"><strong>MSFT</strong><span class="up">+0.92%</span></span>
                <span class="oracle-nav-item"><strong>META</strong><span class="up">+3.21%</span></span>
                <span class="oracle-nav-item"><strong>AMZN</strong><span class="down">-0.44%</span></span>
                <span class="oracle-nav-item"><strong>BTC</strong><span class="up">+5.02%</span></span>
                <span class="oracle-nav-item"><strong>SPY</strong><span class="down">-0.18%</span></span>
                <span class="oracle-nav-item"><strong>AAPL</strong><span class="up">+2.14%</span></span>
                <span class="oracle-nav-item"><strong>NVDA</strong><span class="up">+4.31%</span></span>
                <span class="oracle-nav-item"><strong>TSLA</strong><span class="down">-1.87%</span></span>
                <span class="oracle-nav-item"><strong>MSFT</strong><span class="up">+0.92%</span></span>
                <span class="oracle-nav-item"><strong>META</strong><span class="up">+3.21%</span></span>
                <span class="oracle-nav-item"><strong>AMZN</strong><span class="down">-0.44%</span></span>
                <span class="oracle-nav-item"><strong>BTC</strong><span class="up">+5.02%</span></span>
                <span class="oracle-nav-item"><strong>SPY</strong><span class="down">-0.18%</span></span>
            </div>
        </div>
        <div style="font-size:11px;color:var(--text3);font-weight:700;letter-spacing:0.08em;text-transform:uppercase;white-space:nowrap;">AI Stock Intelligence</div>
    </div>

    <div class="oracle-hero fade-in">
        <div class="hero-chip">AI-Powered Market Intelligence</div>
        <h1 class="hero-title">Predict <em>Tomorrow's</em><br>Markets Today</h1>
        <p class="hero-subtitle">
            TradeNova combines feature engineering, robust regressors, and deep sequence learning
            to generate clear next-trading-day forecasts with transparent model comparison.
        </p>
        <div class="hero-stats">
            <div class="metric-box">
                <div class="stat-val">LR + LSTM</div>
                <div class="stat-label">Dual Model Engine</div>
            </div>
            <div class="metric-box">
                <div class="stat-val">XGBoost</div>
                <div class="stat-label">Tree Booster</div>
            </div>
            <div class="metric-box">
                <div class="stat-val">Next-Day</div>
                <div class="stat-label">Forecast Horizon</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_compact_overview_header(ticker: str):
    """Render a compact, practical header for the overview tab."""
    st.markdown(
        f"""
        <div class="glass-card" style="padding:14px 16px;margin-bottom:12px;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
                <div>
                    <div class="oracle-section-label" style="margin-bottom:4px;">Overview</div>
                    <div style="font-family:'Syne',sans-serif;font-size:24px;font-weight:800;color:var(--text);letter-spacing:-0.01em;">
                        {ticker} Dashboard
                    </div>
                </div>
                <div style="font-size:11px;color:var(--text2);letter-spacing:0.06em;text-transform:uppercase;">
                    Practical Mode
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_marketing_footer():
    """No-op footer section to match original ORACLE layout density."""
    return


def _sparkline_paths(values: list[float], width: int = 320, height: int = 88) -> tuple[str, str]:
    """Build SVG line and area paths for a compact sparkline."""
    if not values:
        return "M0,44 L320,44", "M0,44 L320,44 L320,88 L0,88 Z"

    lo = min(values)
    hi = max(values)
    spread = (hi - lo) if hi != lo else 1.0
    step = width / max(len(values) - 1, 1)

    points = []
    for idx, val in enumerate(values):
        x = idx * step
        y = 10 + ((hi - val) / spread) * (height - 20)
        points.append((x, y))

    line = " ".join(
        [f"M{points[0][0]:.1f},{points[0][1]:.1f}"]
        + [f"L{x:.1f},{y:.1f}" for x, y in points[1:]]
    )
    area = f"{line} L{width},{height} L0,{height} Z"
    return line, area


def _classify_signal(price: float, target_low, target_high, target_mean, pct_change: float) -> tuple[str, str]:
    """Classify badge from analyst target range relative to current price."""
    if price > 0:
        low = float(target_low) if isinstance(target_low, (int, float)) else None
        high = float(target_high) if isinstance(target_high, (int, float)) else None
        mean = float(target_mean) if isinstance(target_mean, (int, float)) else None

        if low is not None and high is not None:
            if low > high:
                low, high = high, low

            midpoint = (low + high) / 2.0
            upside_mid = (midpoint - price) / price
            uncertainty = (high - low) / midpoint if midpoint else 1.0

            # Price already above analyst high target -> overvalued.
            if price >= high * 1.03:
                return "Sell", "sell"
            # Strong Buy requires meaningful upside and a not-too-wide range.
            if upside_mid >= 0.18 and uncertainty <= 0.60:
                return "Strong Buy", "buy"
            if upside_mid >= 0.07:
                return "Buy", "buy"
            if upside_mid <= -0.05:
                return "Sell", "sell"
            return "Hold", "hold"

        if mean is not None:
            upside = (mean - price) / price
            if upside >= 0.18:
                return "Strong Buy", "buy"
            if upside >= 0.07:
                return "Buy", "buy"
            if upside <= -0.05:
                return "Sell", "sell"
            return "Hold", "hold"

    # Fallback when analyst targets are unavailable.
    if pct_change >= 1.5:
        return "Buy", "buy"
    if pct_change <= -1.5:
        return "Sell", "sell"
    return "Hold", "hold"


def _target_range_text(price: float, target_low, target_high, target_mean) -> str:
    """Format target range text with analyst values when available."""
    low = target_low if isinstance(target_low, (int, float)) else None
    high = target_high if isinstance(target_high, (int, float)) else None

    if low is not None and high is not None:
        a, b = sorted([float(low), float(high)])
        return f"${a:,.0f}-${b:,.0f}"

    if isinstance(target_mean, (int, float)):
        center = float(target_mean)
        a = center * 0.97
        b = center * 1.03
        return f"${a:,.0f}-${b:,.0f}"

    # Fallback when analyst targets are unavailable.
    a = price * 0.98
    b = price * 1.05
    return f"${a:,.0f}-${b:,.0f}"


def render_today_top_stocks():
    """Render top picks using live market snapshots instead of static placeholders."""
    tickers = ["NVDA", "META", "TSLA", "AAPL"]
    snapshots = get_market_snapshots(tickers)
    if not snapshots:
        st.info("Top picks are temporarily unavailable because live market data could not be fetched.")
        return

    today_label = datetime.now().strftime("%b %d")
    card_html = []

    for idx, symbol in enumerate(tickers, start=1):
        snap = snapshots.get(symbol)
        if not snap:
            continue

        price = float(snap["price"])
        pct = float(snap["pct_change"])
        signal_text, signal_class = _classify_signal(
            price,
            snap.get("target_low"),
            snap.get("target_high"),
            snap.get("target_mean"),
            pct,
        )
        line_path, area_path = _sparkline_paths(snap.get("history", []))

        history_values = snap.get("history", [])
        if len(history_values) >= 2:
            trend_pct = ((history_values[-1] - history_values[0]) / history_values[0]) * 100 if history_values[0] else 0.0
        else:
            trend_pct = pct

        # Chart color should reflect actual sparkline trend direction.
        if trend_pct < -0.1:
            color = "#ff4d6a"
        elif trend_pct > 0.1:
            color = "#00e5a0"
        else:
            color = "#f5a623"

        # Change direction styling must follow the actual daily return sign.
        if pct < 0:
            arrow = "▼"
            change_class = "down"
        else:
            arrow = "▲"
            change_class = "up"

        grad_id = f"tp_live_{idx}"
        change_prefix = "+" if pct >= 0 else ""

        card_html.append(f"""
<div class="tp-card">
    <div class="tp-top">
        <div>
            <h3 class="tp-symbol">{symbol}</h3>
            <div class="tp-company">{snap.get('company', symbol)}</div>
        </div>
        <span class="tp-badge {signal_class}">{signal_text}</span>
    </div>
    <svg class="tp-chart" viewBox="0 0 320 88" preserveAspectRatio="none">
        <defs>
            <linearGradient id="{grad_id}" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="{color}" stop-opacity="0.22"/>
                <stop offset="100%" stop-color="{color}" stop-opacity="0"/>
            </linearGradient>
        </defs>
        <path d="{area_path}" fill="url(#{grad_id})"/>
        <path d="{line_path}" fill="none" stroke="{color}" stroke-width="2"/>
    </svg>
    <div class="tp-bottom">
        <div>
            <div class="tp-price">${price:,.2f}</div>
            <div class="tp-change {change_class}">{arrow} {change_prefix}{pct:.2f}% today</div>
        </div>
    </div>
</div>
""")

    top_picks_html = "\n".join(
        line.lstrip()
        for line in dedent(f"""
<div class="top-picks-wrap fade-in">
    <div class="top-picks-head">
        <div>
            <div class="oracle-section-label">Today's Top Picks</div>
            <h2 class="top-picks-title">High-Conviction<br>Signals for {today_label}</h2>
        </div>
        <div class="top-picks-filters">
            <span class="tp-pill active">Live</span>
            <span class="tp-pill">US Equities</span>
        </div>
    </div>
    <div class="tp-grid">
        {''.join(card_html)}
    </div>
</div>
""").splitlines()
    )

    st.markdown(top_picks_html, unsafe_allow_html=True)
    st.caption("Values use latest Yahoo Finance market data and analyst target fields when available.")


def render_empty_state():
    """Render empty state."""
    st.markdown("""
    <div class="status-box fade-in">
        <div class="icon">◉</div>
        <h3>Select a Stock to Begin</h3>
        <p>Choose a ticker symbol and date range from the sidebar, then hit <strong>ANALYZE</strong>.</p>
    </div>
    """, unsafe_allow_html=True)


def render_prediction_empty_state():
    """Render empty state for prediction tab."""
    st.markdown("""
    <div class="status-box fade-in">
        <div class="icon">🤖</div>
        <h3>Ready to Predict</h3>
        <p>Click <strong>ANALYZE →</strong> in the sidebar to train models and generate price predictions.</p>
    </div>
    """, unsafe_allow_html=True)


def main():
    inject_custom_css()

    # --- Sidebar ---
    settings = render_sidebar()
    ticker = settings["ticker"]
    start_date = settings["start_date"]
    end_date = settings["end_date"]
    model_choice = settings["model_choice"]

    if not ticker:
        render_empty_state()
        return


    # --- Fetch data ---
    df = fetch_stock_data(ticker, start_date, end_date)

    if df.empty:
        st.markdown(f"""
        <div class="status-box fade-in">
            <div class="icon">⚠</div>
            <h3>No Data Found</h3>
            <p>Could not retrieve data for <strong>{ticker}</strong>. Verify the ticker symbol and try again.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    company_info = get_company_info(ticker)

    # --- Tabs ---
    tab_labels = ["OVERVIEW", "DEEP DIVE", "PREDICTIONS"]
    if model_choice in ["Both", "All", "Auto Select"]:
        tab_labels.append("COMPARE")

    tabs = st.tabs(tab_labels)

    # --- Tab 1: Overview ---
    with tabs[0]:
        render_compact_overview_header(ticker)
        render_today_top_stocks()
        render_overview(df, ticker, company_info)

    # --- Tab 2: EDA ---
    with tabs[1]:
        render_eda(df, ticker)

    # --- Tab 3: Predictions ---
    with tabs[2]:
        if not settings["run_analysis"]:
            render_prediction_empty_state()
        else:
            results = {}
            auto_selected_model = None
            if model_choice in ["Linear Regression", "Both", "All"]:
                lr_result = run_linear_regression(df, ticker)
                if lr_result:
                    results["Linear Regression"] = lr_result

            if model_choice in ["XGBoost", "All"]:
                xgb_result = run_xgboost(df, ticker, preset=settings["xgb_preset"])
                if xgb_result:
                    results["XGBoost"] = xgb_result

            if model_choice in ["LSTM", "Both", "All"]:
                lstm_result = run_lstm(
                    df, ticker,
                    epochs=settings["lstm_epochs"],
                    lookback=settings["lstm_lookback"],
                )
                if lstm_result:
                    results["LSTM"] = lstm_result

            if model_choice == "Auto Select":
                # Auto mode evaluates multiple models and chooses the lowest selected metric.
                lr_result = run_linear_regression(df, ticker)
                if lr_result:
                    results["Linear Regression"] = lr_result

                xgb_result = run_xgboost(df, ticker, preset=settings["xgb_preset"])
                if xgb_result:
                    results["XGBoost"] = xgb_result

                if settings["auto_include_lstm"]:
                    lstm_result = run_lstm(
                        df, ticker,
                        epochs=settings["lstm_epochs"],
                        lookback=settings["lstm_lookback"],
                    )
                    if lstm_result:
                        results["LSTM"] = lstm_result

                metric_name = settings["auto_metric"]
                winner_name, winner_score = _pick_best_model(results, metric_name)
                if winner_name is not None:
                    st.markdown("""
                    <div class="winner-card fade-in">
                        <div class="trophy">AUTO</div>
                        <h3>Auto-Selected Model</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    st.success(
                        f"Selected: {winner_name} | {metric_name} = {winner_score:.4f} "
                        "(lower is better, out-of-sample)."
                    )
                    auto_selected_model = winner_name
                    st.session_state["auto_selected_model"] = winner_name
                    st.session_state["auto_selected_metric"] = metric_name
                else:
                    st.warning("Auto selection could not determine a winner from available model results.")

            if results:
                st.session_state["model_results"] = results
                _render_next_day_summary(results, preferred_model=auto_selected_model)

    # --- Tab 4: Model Comparison ---
    if model_choice in ["Both", "All", "Auto Select"] and len(tabs) > 3:
        with tabs[3]:
            stored = st.session_state.get("model_results", {})
            render_model_comparison(stored, ticker)

    render_marketing_footer()


if __name__ == "__main__":
    main()
