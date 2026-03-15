import streamlit as st
from src.eda import (
    summary_statistics,
    plot_price_history,
    plot_candlestick,
    plot_volume,
    plot_daily_returns,
    plot_correlation_matrix,
    plot_volatility,
    plot_returns_distribution,
    plot_moving_averages,
)
from src.utils import format_market_cap, format_number


def _render_kpi_card(label: str, value: str, delta: str = "", delta_positive: bool = True):
    """Render an ORACLE-style KPI card."""
    delta_html = ""
    if delta:
        delta_class = "positive" if delta_positive else "negative"
        arrow = "+" if delta_positive else "-"
        delta_html = f'<div class="kpi-delta {delta_class}">{arrow} {delta}</div>'

    st.markdown(f"""
    <div class="kpi-card fade-in">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)


def _render_section_header(title: str, subtitle: str = ""):
    """Render an ORACLE-style section header with // prefix."""
    sub_html = f'<p class="oracle-section-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(f"""
    <div style="margin: 1.5rem 0 1rem 0;" class="fade-in">
        <div class="oracle-section-label">{title}</div>
        {sub_html}
    </div>
    """, unsafe_allow_html=True)


def render_overview(df, ticker, company_info):
    """Render the Overview tab with ORACLE styling."""

    # --- Company banner ---
    initials = ticker[:2]
    cap_str = format_market_cap(company_info["market_cap"])
    st.markdown(f"""
    <div class="company-banner fade-in">
        <div class="company-avatar">{initials}</div>
        <div class="company-details">
            <h2>{company_info['name']}</h2>
            <div class="company-meta">
                <span class="tag"><span class="dot green"></span> {ticker}</span>
                <span class="tag"><span class="dot blue"></span> {company_info['sector']}</span>
                <span class="tag"><span class="dot amber"></span> {cap_str}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --- KPI cards ---
    stats = summary_statistics(df)
    total_return = stats["Total Return (%)"]
    sharpe = stats["Sharpe Ratio (approx)"]

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    with kpi1:
        _render_kpi_card("CURRENT PRICE", f"${format_number(stats['Current Price'])}")
    with kpi2:
        _render_kpi_card("PERIOD HIGH", f"${format_number(stats['Period High'])}")
    with kpi3:
        _render_kpi_card("PERIOD LOW", f"${format_number(stats['Period Low'])}")
    with kpi4:
        _render_kpi_card(
            "TOTAL RETURN",
            f"{total_return:.2f}%",
            delta=f"{abs(total_return):.2f}%",
            delta_positive=total_return >= 0,
        )
    with kpi5:
        _render_kpi_card(
            "SHARPE RATIO",
            f"{sharpe:.2f}",
            delta="risk-adjusted",
            delta_positive=sharpe >= 1,
        )

    st.markdown("")

    # --- Price history chart ---
    _render_section_header("PRICE ACTION", "Close price with moving averages")
    st.plotly_chart(plot_price_history(df, ticker), use_container_width=True)

    # --- Quick stats row ---
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    _render_section_header("KEY STATISTICS")

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Mean Price", f"${format_number(stats['Mean Price'])}")
    s2.metric("Std Deviation", f"${format_number(stats['Std Dev'])}")
    s3.metric("Avg Daily Return", f"{stats['Avg Daily Return (%)']:.4f}%")
    s4.metric("Daily Volatility", f"{stats['Daily Volatility (%)']:.4f}%")
    s5.metric("Annual Volatility", f"{stats['Annualized Volatility (%)']:.2f}%")


def render_eda(df, ticker):
    """Render the EDA Deep Dive tab with ORACLE layout."""

    # --- Section 1: Price analysis ---
    _render_section_header("PRICE ANALYSIS", "Candlestick patterns & moving average signals")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_candlestick(df, ticker), use_container_width=True)
    with col2:
        st.plotly_chart(plot_moving_averages(df, ticker), use_container_width=True)

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # --- Section 2: Returns & Volume ---
    _render_section_header("RETURNS & VOLUME", "Distribution of returns and trading volume")
    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(plot_daily_returns(df, ticker), use_container_width=True)
    with col4:
        st.plotly_chart(plot_volume(df, ticker), use_container_width=True)

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # --- Section 3: Risk & Correlation ---
    _render_section_header("RISK ANALYSIS", "Volatility surface & correlation matrix")
    col5, col6 = st.columns(2)
    with col5:
        st.plotly_chart(plot_volatility(df, ticker), use_container_width=True)
    with col6:
        st.plotly_chart(plot_correlation_matrix(df), use_container_width=True)

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # --- Section 4: Distribution analysis ---
    _render_section_header("DISTRIBUTION", "Return distribution & outlier analysis")
    st.plotly_chart(plot_returns_distribution(df, ticker), use_container_width=True)

    # --- Summary statistics table ---
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    _render_section_header("FULL STATISTICS")
    stats = summary_statistics(df)
    stat_cols = st.columns(5)
    for i, (key, val) in enumerate(stats.items()):
        with stat_cols[i % 5]:
            st.metric(key, f"{val:.4f}")
