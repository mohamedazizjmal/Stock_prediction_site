import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# --- Shared chart theme (ORACLE) ---
CHART_FONT = dict(family="DM Mono, monospace")
CHART_MARGIN = dict(l=10, r=10, t=50, b=10)
CHART_BG = "rgba(0,0,0,0)"
CHART_PAPER_BG = "rgba(0,0,0,0)"
CHART_GRID_COLOR = "rgba(30, 37, 48, 0.5)"

def _apply_theme(fig, height=450):
    """Apply ORACLE chart theme."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        font=CHART_FONT,
        margin=CHART_MARGIN,
        plot_bgcolor=CHART_BG,
        paper_bgcolor=CHART_PAPER_BG,
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#0d1117",
            bordercolor="#1e2530",
            font=dict(family="DM Mono", size=11, color="#e8edf5"),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            font=dict(size=10, color="#8a95a8"),
        ),
        xaxis=dict(
            gridcolor=CHART_GRID_COLOR,
            zerolinecolor=CHART_GRID_COLOR,
            showgrid=True,
            title_font=dict(size=10, color="#4a5568"),
            tickfont=dict(size=9, color="#4a5568"),
        ),
        yaxis=dict(
            gridcolor=CHART_GRID_COLOR,
            zerolinecolor=CHART_GRID_COLOR,
            showgrid=True,
            title_font=dict(size=10, color="#4a5568"),
            tickfont=dict(size=9, color="#4a5568"),
        ),
        title=dict(
            font=dict(size=13, color="#e8edf5"),
            x=0,
            xanchor="left",
        ),
    )
    return fig


def summary_statistics(df: pd.DataFrame) -> dict:
    """Compute summary statistics for stock data."""
    close = df["Close"]
    daily_returns = close.pct_change().dropna()
    return {
        "Current Price": close.iloc[-1],
        "Period High": close.max(),
        "Period Low": close.min(),
        "Mean Price": close.mean(),
        "Std Dev": close.std(),
        "Total Return (%)": ((close.iloc[-1] - close.iloc[0]) / close.iloc[0]) * 100,
        "Avg Daily Return (%)": daily_returns.mean() * 100,
        "Daily Volatility (%)": daily_returns.std() * 100,
        "Annualized Volatility (%)": daily_returns.std() * np.sqrt(252) * 100,
        "Sharpe Ratio (approx)": (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
        if daily_returns.std() != 0
        else 0,
    }


def plot_price_history(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Interactive price history with moving averages."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Close"], name="Close",
        line=dict(color="#4da9ff", width=2),
        fill="tozeroy",
        fillcolor="rgba(77, 169, 255, 0.05)",
    ))

    if len(df) >= 20:
        sma20 = df["Close"].rolling(20).mean()
        fig.add_trace(go.Scatter(x=df.index, y=sma20, name="SMA 20", line=dict(color="#f5a623", width=1.5, dash="dash")))
    if len(df) >= 50:
        sma50 = df["Close"].rolling(50).mean()
        fig.add_trace(go.Scatter(x=df.index, y=sma50, name="SMA 50", line=dict(color="#00e5a0", width=1.5, dash="dot")))

    fig.update_layout(title=f"{ticker} — Price History", xaxis_title="Date", yaxis_title="Price")
    return _apply_theme(fig, 480)


def plot_candlestick(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Candlestick chart."""
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="OHLC",
                increasing_line_color="#00e5a0",
                decreasing_line_color="#ff4d6a",
                increasing_fillcolor="rgba(0, 229, 160, 0.6)",
                decreasing_fillcolor="rgba(255, 77, 106, 0.6)",
            )
        ]
    )
    fig.update_layout(title=f"{ticker} — Candlestick Chart", xaxis_title="Date", yaxis_title="Price",
                      xaxis_rangeslider_visible=False)
    return _apply_theme(fig, 480)


def plot_volume(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Volume bar chart with color coding."""
    colors = ["rgba(0, 229, 160, 0.6)" if c >= o else "rgba(255, 77, 106, 0.5)" for c, o in zip(df["Close"], df["Open"])]
    fig = go.Figure(data=[go.Bar(x=df.index, y=df["Volume"], marker_color=colors, name="Volume", marker_line_width=0)])
    fig.update_layout(title=f"{ticker} — Trading Volume", xaxis_title="Date", yaxis_title="Volume")
    return _apply_theme(fig, 400)


def plot_daily_returns(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Daily returns distribution histogram."""
    daily_returns = df["Close"].pct_change().dropna() * 100
    fig = go.Figure(
        data=[
            go.Histogram(
                x=daily_returns,
                nbinsx=50,
                marker_color="rgba(77, 169, 255, 0.55)",
                marker_line=dict(color="rgba(77, 169, 255, 0.8)", width=0.5),
                opacity=0.85,
                name="Daily Returns",
            )
        ]
    )
    fig.add_vline(x=daily_returns.mean(), line_dash="dash", line_color="#f5a623",
                  annotation_text=f"Mean: {daily_returns.mean():.3f}%",
                  annotation_font_color="#f5a623")
    fig.update_layout(title=f"{ticker} — Daily Returns Distribution", xaxis_title="Daily Return (%)", yaxis_title="Frequency")
    return _apply_theme(fig, 400)


def plot_correlation_matrix(df: pd.DataFrame) -> go.Figure:
    """Correlation heatmap of OHLCV data."""
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    corr = df[cols].corr()
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.index,
        texttemplate="%{z:.2f}",
        colorscale=[[0, "#080a0f"], [0.5, "#131820"], [1, "#00e5a0"]],
        hovertemplate="%{x} vs %{y}: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(title="Correlation Matrix")
    return _apply_theme(fig, 420)


def plot_volatility(df: pd.DataFrame, ticker: str, window: int = 20) -> go.Figure:
    """Rolling volatility chart."""
    daily_returns = df["Close"].pct_change().dropna()
    rolling_vol = daily_returns.rolling(window).std() * np.sqrt(252) * 100
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rolling_vol.index,
            y=rolling_vol,
            name=f"{window}-Day Rolling Volatility",
            line=dict(color="#ff4d6a", width=2),
            fill="tozeroy",
            fillcolor="rgba(255, 77, 106, 0.06)",
        )
    )
    # Add mean line
    mean_vol = rolling_vol.mean()
    fig.add_hline(y=mean_vol, line_dash="dot", line_color="#4a5568",
                  annotation_text=f"Mean: {mean_vol:.1f}%", annotation_font_color="#8a95a8")
    fig.update_layout(title=f"{ticker} — Annualized Rolling Volatility ({window}-day)",
                      xaxis_title="Date", yaxis_title="Volatility (%)")
    return _apply_theme(fig, 400)


def plot_returns_distribution(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Box plot + violin of returns."""
    daily_returns = df["Close"].pct_change().dropna() * 100
    fig = go.Figure(data=[go.Violin(
        y=daily_returns,
        box_visible=True,
        meanline_visible=True,
        name="Daily Returns (%)",
        fillcolor="rgba(77, 169, 255, 0.2)",
        line_color="#4da9ff",
        marker=dict(color="rgba(77, 169, 255, 0.4)", size=3),
    )])
    fig.update_layout(title=f"{ticker} — Returns Distribution (Violin)", yaxis_title="Daily Return (%)")
    return _apply_theme(fig, 400)


def plot_moving_averages(df: pd.DataFrame, ticker: str, windows: list[int] = None) -> go.Figure:
    """Price with multiple moving averages."""
    if windows is None:
        windows = [10, 20, 50]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close",
                             line=dict(color="rgba(138, 149, 168, 0.4)", width=1.5)))
    colors = ["#4da9ff", "#00e5a0", "#f5a623", "#ff4d6a", "#8a95a8"]
    for i, w in enumerate(windows):
        if len(df) >= w:
            ma = df["Close"].rolling(w).mean()
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=ma,
                    name=f"SMA {w}",
                    line=dict(color=colors[i % len(colors)], width=2),
                )
            )
    fig.update_layout(title=f"{ticker} — Moving Averages", xaxis_title="Date", yaxis_title="Price")
    return _apply_theme(fig, 480)
