import streamlit as st
from datetime import datetime, timedelta
from src.utils import POPULAR_TICKERS, TICKER_DISPLAY_NAMES


def render_sidebar() -> dict:
    """Render the TradeNova-styled sidebar."""

    # --- Brand header ---
    st.sidebar.markdown("""
    <div style="text-align:center; padding: 0.5rem 0 1rem 0;">
        <div style="font-family: 'Syne', sans-serif; font-size: 1.3rem; font-weight: 800;
               color: #e8edf5; letter-spacing: -0.02em;">TradeNova</div>
        <div style="font-size: 9px; color: #4a5568;
             text-transform: uppercase; letter-spacing: 0.15em; margin-top: 4px;">
             // AI Stock Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown('<div style="height:1px; background:#1e2530; margin: 0.5rem 0 1rem 0;"></div>', unsafe_allow_html=True)

    # --- Ticker selection ---
    st.sidebar.markdown('<div style="font-size:9px; color:#4a5568; text-transform:uppercase; letter-spacing:0.15em; margin-bottom:6px;">// SELECT TICKER</div>', unsafe_allow_html=True)
    st.sidebar.caption("Choose a company from the list or enter a custom symbol.")

    ticker = st.sidebar.selectbox(
        "Stock name",
        POPULAR_TICKERS,
        index=0,
        format_func=lambda symbol: f"{TICKER_DISPLAY_NAMES.get(symbol, symbol)} ({symbol})",
    )

    use_custom_ticker = st.sidebar.checkbox("Use custom ticker", value=False)
    if use_custom_ticker:
        ticker = st.sidebar.text_input(
            "Enter ticker symbol:",
            value="AAPL",
            placeholder="e.g. AAPL, TSLA, GOOGL",
        ).upper().strip()

    st.sidebar.markdown("")

    # --- Date range ---
    st.sidebar.markdown('<div style="font-size:9px; color:#4a5568; text-transform:uppercase; letter-spacing:0.15em; margin-bottom:6px;">// DATE RANGE</div>', unsafe_allow_html=True)
    default_start = datetime.today() - timedelta(days=365 * 3)
    default_end = datetime.today()

    col1, col2 = st.sidebar.columns(2)
    with col1:
        start_date = st.date_input("From", value=default_start)
    with col2:
        end_date = st.date_input("To", value=default_end)

    if start_date and end_date:
        days_diff = (end_date - start_date).days
        if days_diff > 0:
            st.sidebar.caption(f"{days_diff:,} days  ·  ~{days_diff // 30} months")

    st.sidebar.markdown("")

    # --- Model selection ---
    st.sidebar.markdown('<div style="font-size:9px; color:#4a5568; text-transform:uppercase; letter-spacing:0.15em; margin-bottom:6px;">// MODEL</div>', unsafe_allow_html=True)
    model_choice = st.sidebar.selectbox(
        "Model type",
        ["Linear Regression", "XGBoost", "LSTM", "Both", "All", "Auto Select"],
        index=0,
    )

    xgb_preset = "Balanced"
    if model_choice in ["XGBoost", "All", "Auto Select"]:
        st.sidebar.markdown("")
        st.sidebar.markdown("""
        <div style="background: #0d1117; border: 1px solid #1e2530;
             border-radius: 6px; padding: 0.6rem 0.8rem; margin-bottom: 0.5rem;">
            <div style="font-size: 9px; font-weight: 500; color: #00e5a0;
                 text-transform: uppercase; letter-spacing: 0.12em;">// XGBOOST PRESET</div>
        </div>
        """, unsafe_allow_html=True)
        xgb_preset = st.sidebar.selectbox(
            "XGBoost profile",
            ["Fast", "Balanced", "Always Accurate"],
            index=1,
            help="Fast = quicker training, Always Accurate = strongest fit profile but slower.",
        )

    auto_metric = "MAPE (%)"
    auto_include_lstm = False
    if model_choice == "Auto Select":
        st.sidebar.markdown("")
        st.sidebar.markdown("""
        <div style="background: #0d1117; border: 1px solid #1e2530;
             border-radius: 6px; padding: 0.6rem 0.8rem; margin-bottom: 0.5rem;">
            <div style="font-size: 9px; font-weight: 500; color: #00e5a0;
                 text-transform: uppercase; letter-spacing: 0.12em;">// AUTO SELECT</div>
        </div>
        """, unsafe_allow_html=True)
        auto_metric = st.sidebar.selectbox(
            "Selection metric",
            ["MAE", "MAPE (%)"],
            index=1,
            help="Lower is better. Model is selected using out-of-sample test metrics.",
        )
        auto_include_lstm = st.sidebar.checkbox(
            "Include LSTM in auto selection",
            value=False,
            help="Off by default because LSTM is slower and less stable on short histories.",
        )

    # --- LSTM settings ---
    lstm_epochs = 50
    lstm_lookback = 60
    if model_choice in ["LSTM", "Both", "All"] or (model_choice == "Auto Select" and auto_include_lstm):
        st.sidebar.markdown("")
        st.sidebar.markdown("""
        <div style="background: #0d1117; border: 1px solid #1e2530;
             border-radius: 6px; padding: 0.6rem 0.8rem; margin-bottom: 0.5rem;">
            <div style="font-size: 9px; font-weight: 500; color: #00e5a0;
                 text-transform: uppercase; letter-spacing: 0.12em;">// LSTM CONFIG</div>
        </div>
        """, unsafe_allow_html=True)
        lstm_epochs = st.sidebar.slider("Training Epochs", min_value=10, max_value=200, value=50, step=10)
        lstm_lookback = st.sidebar.slider("Lookback Window (days)", min_value=10, max_value=120, value=60, step=5)

    st.sidebar.markdown("")

    # --- Run button ---
    run_analysis = st.sidebar.button(
        "ANALYZE",
        use_container_width=True,
        type="primary",
    )

    st.sidebar.markdown('<div style="height:1px; background:#1e2530; margin: 1.5rem 0 1rem 0;"></div>', unsafe_allow_html=True)

    # --- Footer ---
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 0.5rem 0;">
        <div style="font-size: 9px; color: #4a5568; letter-spacing: 0.08em; line-height: 1.8;">
            Streamlit · yfinance · scikit-learn · TF · XGBoost
        </div>
    </div>
    """, unsafe_allow_html=True)

    return {
        "ticker": ticker,
        "start_date": str(start_date),
        "end_date": str(end_date),
        "model_choice": model_choice,
        "xgb_preset": xgb_preset,
        "auto_metric": auto_metric,
        "auto_include_lstm": auto_include_lstm,
        "lstm_epochs": lstm_epochs,
        "lstm_lookback": lstm_lookback,
        "run_analysis": run_analysis,
    }
