import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from src.feature_engineering import create_features, prepare_train_test, prepare_lstm_data
from src.models.linear_regression import LinearRegressionModel
from src.models.lstm_model import LSTMModel
from src.models.xgboost_model import XGBoostModel
from src.evaluation import calculate_metrics, plot_predictions_vs_actual, plot_residuals


def _render_section_header(title: str, subtitle: str = ""):
    """Render an ORACLE-style section header."""
    sub_html = f'<p class="oracle-section-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(f"""
    <div style="margin: 1.5rem 0 1rem 0;" class="fade-in">
        <div class="oracle-section-label">{title}</div>
        {sub_html}
    </div>
    """, unsafe_allow_html=True)


def _render_metrics_row(metrics: dict):
    """Render metrics in ORACLE-style KPI cards."""
    cols = st.columns(4)
    for i, (k, v) in enumerate(metrics.items()):
        with cols[i]:
            val_class = ""
            if k == "R\u00b2":
                val_class = "positive" if v > 0.9 else ("negative" if v < 0.5 else "")
            st.markdown(f"""
            <div class="kpi-card fade-in">
                <div class="kpi-label">{k}</div>
                <div class="kpi-value {val_class}">{v:.4f}</div>
            </div>
            """, unsafe_allow_html=True)


def _render_feature_importance(coefs: dict, feature_cols: list):
    """Render a horizontal bar chart for feature importance."""
    coef_df = pd.DataFrame(list(coefs.items()), columns=["Feature", "Coefficient"])
    coef_df["Abs Coefficient"] = coef_df["Coefficient"].abs()
    coef_df = coef_df.sort_values("Abs Coefficient", ascending=True).tail(15)

    colors = ["#00e5a0" if c > 0 else "#ff4d6a" for c in coef_df["Coefficient"]]

    fig = go.Figure(go.Bar(
        x=coef_df["Coefficient"],
        y=coef_df["Feature"],
        orientation="h",
        marker_color=colors,
        text=[f"{v:.4f}" for v in coef_df["Coefficient"]],
        textposition="auto",
    ))
    fig.update_layout(
        title="Top Feature Coefficients",
        xaxis_title="Coefficient Value",
        yaxis_title="",
        template="plotly_dark",
        height=450,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family="DM Mono, monospace"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _render_tree_feature_importance(importances: dict):
    """Render feature importance chart for tree-based models."""
    imp_df = pd.DataFrame(list(importances.items()), columns=["Feature", "Importance"])
    imp_df = imp_df.sort_values("Importance", ascending=True).tail(15)

    fig = go.Figure(go.Bar(
        x=imp_df["Importance"],
        y=imp_df["Feature"],
        orientation="h",
        marker_color="#00e5a0",
        text=[f"{v:.4f}" for v in imp_df["Importance"]],
        textposition="auto",
    ))
    fig.update_layout(
        title="Top Feature Importances",
        xaxis_title="Importance",
        yaxis_title="",
        template="plotly_dark",
        height=450,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family="DM Mono, monospace"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _render_forward_forecast(model_name: str, ticker: str, forecast_date: pd.Timestamp,
                             predicted_close: float, last_close: float):
    """Render a one-step-ahead forecast card for the next trading day."""
    delta = predicted_close - last_close
    delta_pct = (delta / last_close * 100) if last_close else 0.0

    _render_section_header(
        "NEXT TRADING DAY FORECAST",
        f"{model_name} forward estimate for {ticker}",
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Forecast Date", forecast_date.strftime("%Y-%m-%d"))
    with col2:
        st.metric("Predicted Close", f"${predicted_close:,.2f}")
    with col3:
        st.metric("Change vs Last Close", f"${delta:,.2f}", f"{delta_pct:+.2f}%")

    st.caption(
        f"Last observed close: ${last_close:,.2f}. "
        "This is a forward estimate using the latest available data window."
    )


def run_linear_regression(df: pd.DataFrame, ticker: str) -> dict:
    """Train and evaluate Linear Regression model."""

    _render_section_header("LINEAR REGRESSION", "Classic supervised learning price predictor")

    progress = st.progress(0, text="Preparing features...")

    df_feat = create_features(df)
    X_train, X_test, y_train, y_test, feature_cols = prepare_train_test(df_feat)
    progress.progress(30, text="Features engineered. Training model...")

    if len(X_train) < 10:
        progress.empty()
        st.warning("Not enough data to train Linear Regression. Try a longer date range.")
        return {}

    model = LinearRegressionModel()
    model.train(X_train, y_train)
    progress.progress(70, text="Model trained. Generating predictions...")

    y_pred = model.predict(X_test)
    progress.progress(100, text="Complete.")
    progress.empty()

    metrics = calculate_metrics(y_test.values, y_pred)
    test_dates = y_test.index

    # True forward estimate from the latest available feature row.
    latest_features = df_feat[feature_cols].dropna()
    forecast_price = None
    forecast_date = pd.Timestamp(df.index[-1]) + pd.offsets.BDay(1)
    last_close = float(df["Close"].iloc[-1])
    if len(latest_features) > 0:
        forecast_price = float(model.predict(latest_features.iloc[[-1]])[0])
        _render_forward_forecast(
            "Linear Regression",
            ticker,
            forecast_date=forecast_date,
            predicted_close=forecast_price,
            last_close=last_close,
        )
    else:
        st.warning("Could not generate forward Linear Regression forecast from latest features.")

    st.markdown("")
    _render_metrics_row(metrics)
    st.markdown("")

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    fig = plot_predictions_vs_actual(test_dates, y_test.values, y_pred, f"{ticker} — Linear Regression Predictions")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            plot_residuals(y_test.values, y_pred, "Residual Distribution"),
            use_container_width=True,
        )
    with col2:
        coefs = model.get_coefficients(feature_cols)
        fig_imp = _render_feature_importance(coefs, feature_cols)
        st.plotly_chart(fig_imp, use_container_width=True)

    with st.expander("View All Feature Coefficients"):
        coef_df = pd.DataFrame(list(coefs.items()), columns=["Feature", "Coefficient"])
        coef_df["Abs Coefficient"] = coef_df["Coefficient"].abs()
        coef_df = coef_df.sort_values("Abs Coefficient", ascending=False)
        st.dataframe(coef_df.style.format({"Coefficient": "{:.6f}", "Abs Coefficient": "{:.6f}"}),
                     use_container_width=True, hide_index=True)

    return {
        "metrics": metrics,
        "y_test": y_test.values,
        "y_pred": y_pred,
        "dates": test_dates,
        "next_day_forecast": forecast_price,
        "forecast_date": forecast_date,
    }


def run_lstm(df: pd.DataFrame, ticker: str, epochs: int = 50, lookback: int = 60) -> dict:
    """Train and evaluate LSTM model."""

    _render_section_header("LSTM NEURAL NETWORK", f"Deep learning model with {lookback}-day lookback window")

    if len(df) < lookback + 20:
        st.warning(f"Need at least {lookback + 20} data points for LSTM. Try a longer date range.")
        return {}

    progress = st.progress(0, text="Preparing sequences...")

    try:
        X_train, X_test, y_train, y_test, scaler, test_dates = prepare_lstm_data(df, lookback=lookback)
    except Exception as exc:
        progress.empty()
        st.error(f"LSTM data preparation failed: {exc}")
        return {}

    if len(X_train) < 10:
        progress.empty()
        st.warning("Not enough training data for LSTM.")
        return {}

    progress.progress(15, text="Sequences ready. Building architecture...")

    model = LSTMModel(lookback=lookback)
    try:
        model.build(input_shape=(X_train.shape[1], X_train.shape[2]))
    except ImportError as exc:
        progress.empty()
        st.error(
            "TensorFlow could not be loaded for LSTM in the current Python interpreter. "
            "Please run Streamlit from this project's virtual environment."
        )
        st.code(r".\.venv\Scripts\python.exe -m streamlit run app.py", language="powershell")
        st.caption(f"Details: {exc}")
        return {}
    except Exception as exc:
        progress.empty()
        st.error(f"LSTM build failed: {exc}")
        return {}
    progress.progress(25, text=f"Training LSTM ({epochs} epochs)...")

    try:
        model.train(X_train, y_train, epochs=epochs)
    except Exception as exc:
        progress.empty()
        st.error(f"LSTM training failed: {exc}")
        return {}
    progress.progress(90, text="Generating predictions...")

    try:
        y_pred_scaled = model.predict(X_test)
    except Exception as exc:
        progress.empty()
        st.error(f"LSTM prediction failed: {exc}")
        return {}
    y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_true = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    metrics = calculate_metrics(y_true, y_pred)

    # True forward estimate from the latest close-price window.
    forecast_price = None
    forecast_date = pd.Timestamp(df.index[-1]) + pd.offsets.BDay(1)
    last_close = float(df["Close"].iloc[-1])
    try:
        latest_window = df["Close"].astype(float).values[-lookback:].reshape(-1, 1)
        latest_window_scaled = scaler.transform(latest_window)
        latest_input = latest_window_scaled.reshape(1, lookback, 1)
        next_scaled = float(model.predict(latest_input)[0])
        forecast_price = float(scaler.inverse_transform([[next_scaled]])[0][0])
    except Exception as exc:
        st.warning(f"Could not generate forward LSTM forecast: {exc}")

    progress.progress(100, text="Complete.")
    progress.empty()

    # --- Model architecture info ---
    st.markdown(f"""
    <div class="glass-card fade-in">
        <div style="display: flex; align-items: center; gap: 2rem; flex-wrap: wrap;">
            <div>
                <span style="color: var(--text3); font-size: 9px; text-transform: uppercase; letter-spacing: 0.1em;">Architecture</span>
                <div style="color: var(--text); font-weight: 500; font-size: 12px; margin-top: 2px;">LSTM(50) → Drop → LSTM(50) → Drop → Dense(25) → Dense(1)</div>
            </div>
            <div>
                <span style="color: var(--text3); font-size: 9px; text-transform: uppercase; letter-spacing: 0.1em;">Lookback</span>
                <div style="color: var(--blue); font-weight: 500; font-size: 12px; margin-top: 2px;">{lookback} days</div>
            </div>
            <div>
                <span style="color: var(--text3); font-size: 9px; text-transform: uppercase; letter-spacing: 0.1em;">Epochs</span>
                <div style="color: var(--green); font-weight: 500; font-size: 12px; margin-top: 2px;">{epochs}</div>
            </div>
            <div>
                <span style="color: var(--text3); font-size: 9px; text-transform: uppercase; letter-spacing: 0.1em;">Train Samples</span>
                <div style="color: var(--amber); font-weight: 500; font-size: 12px; margin-top: 2px;">{len(X_train):,}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    if forecast_price is not None:
        _render_forward_forecast(
            "LSTM",
            ticker,
            forecast_date=forecast_date,
            predicted_close=forecast_price,
            last_close=last_close,
        )

    st.markdown("")

    _render_metrics_row(metrics)
    st.markdown("")

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    fig = plot_predictions_vs_actual(test_dates, y_true, y_pred, f"{ticker} — LSTM Predictions")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            plot_residuals(y_true, y_pred, "LSTM Residuals"),
            use_container_width=True,
        )
    with col2:
        if model.history:
            hist = model.history.history
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(
                y=hist["loss"], name="Train Loss",
                line=dict(color="#4da9ff", width=2),
                fill="tozeroy",
                fillcolor="rgba(77, 169, 255, 0.06)",
            ))
            if "val_loss" in hist:
                fig_loss.add_trace(go.Scatter(
                    y=hist["val_loss"], name="Val Loss",
                    line=dict(color="#ff4d6a", width=1.5, dash="dash"),
                ))
            fig_loss.update_layout(
                title="Training & Validation Loss",
                xaxis_title="Epoch",
                yaxis_title="MSE Loss",
                template="plotly_dark",
                height=400,
                font=dict(family="DM Mono, monospace"),
                hovermode="x unified",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_loss, use_container_width=True)

    return {
        "metrics": metrics,
        "y_test": y_true,
        "y_pred": y_pred,
        "dates": test_dates,
        "next_day_forecast": forecast_price,
        "forecast_date": forecast_date,
    }


def run_xgboost(df: pd.DataFrame, ticker: str, preset: str = "Balanced") -> dict:
    """Train and evaluate XGBoost model."""

    _render_section_header(
        "XGBOOST REGRESSOR",
        f"Gradient-boosted trees for tabular stock features ({preset} profile)",
    )

    progress = st.progress(0, text="Preparing features...")

    df_feat = create_features(df)
    X_train, X_test, y_train, y_test, feature_cols = prepare_train_test(df_feat)
    progress.progress(30, text="Features engineered. Training XGBoost...")

    if len(X_train) < 20:
        progress.empty()
        st.warning("Not enough data to train XGBoost. Try a longer date range.")
        return {}

    model = XGBoostModel(preset=preset)
    try:
        model.train(X_train, y_train)
    except ImportError as exc:
        progress.empty()
        st.error(
            "XGBoost is not available in the current Python interpreter. "
            "Install requirements and run Streamlit from this project's virtual environment."
        )
        st.code(r".\.venv\Scripts\python.exe -m pip install -r requirements.txt", language="powershell")
        st.caption(f"Details: {exc}")
        return {}
    except Exception as exc:
        progress.empty()
        st.error(f"XGBoost training failed: {exc}")
        return {}

    progress.progress(70, text="Model trained. Generating predictions...")
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test.values, y_pred)
    test_dates = y_test.index

    st.caption(f"XGBoost preset: {preset}")

    latest_features = df_feat[feature_cols].dropna()
    forecast_price = None
    forecast_date = pd.Timestamp(df.index[-1]) + pd.offsets.BDay(1)
    last_close = float(df["Close"].iloc[-1])
    if len(latest_features) > 0:
        forecast_price = float(model.predict(latest_features.iloc[[-1]])[0])
        _render_forward_forecast(
            "XGBoost",
            ticker,
            forecast_date=forecast_date,
            predicted_close=forecast_price,
            last_close=last_close,
        )

    progress.progress(100, text="Complete.")
    progress.empty()

    st.markdown("")
    _render_metrics_row(metrics)
    st.markdown("")

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    fig = plot_predictions_vs_actual(test_dates, y_test.values, y_pred, f"{ticker} - XGBoost Predictions")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            plot_residuals(y_test.values, y_pred, "XGBoost Residual Distribution"),
            use_container_width=True,
        )
    with col2:
        importances = model.get_feature_importance(feature_cols)
        fig_imp = _render_tree_feature_importance(importances)
        st.plotly_chart(fig_imp, use_container_width=True)

    with st.expander("View All Feature Importances"):
        imp_df = pd.DataFrame(list(importances.items()), columns=["Feature", "Importance"])
        imp_df = imp_df.sort_values("Importance", ascending=False)
        st.dataframe(imp_df.style.format({"Importance": "{:.6f}"}), use_container_width=True, hide_index=True)

    return {
        "metrics": metrics,
        "y_test": y_test.values,
        "y_pred": y_pred,
        "dates": test_dates,
        "next_day_forecast": forecast_price,
        "forecast_date": forecast_date,
        "preset": preset,
    }
