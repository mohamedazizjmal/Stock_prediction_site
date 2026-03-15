import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Shared chart styling (ORACLE)
_FONT = dict(family="DM Mono, monospace")
_MARGIN = dict(l=10, r=10, t=50, b=10)
_GRID = "rgba(30, 37, 48, 0.5)"
_HOVER = dict(bgcolor="#0d1117", bordercolor="#1e2530",
              font=dict(family="DM Mono", size=11, color="#e8edf5"))


def calculate_metrics(y_true, y_pred) -> dict:
    """Calculate regression metrics."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.any() else 0.0
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "MAPE (%)": mape, "R²": r2}


def plot_predictions_vs_actual(dates, y_true, y_pred, title: str = "Predictions vs Actual") -> go.Figure:
    """Overlay plot of actual vs predicted prices."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=y_true, name="Actual",
        line=dict(color="#4da9ff", width=2),
        fill="tozeroy",
        fillcolor="rgba(77, 169, 255, 0.04)",
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=y_pred, name="Predicted",
        line=dict(color="#f5a623", width=1.5, dash="dash"),
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_dark",
        height=480,
        font=_FONT,
        margin=_MARGIN,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        hoverlabel=_HOVER,
        xaxis=dict(gridcolor=_GRID, zerolinecolor=_GRID),
        yaxis=dict(gridcolor=_GRID, zerolinecolor=_GRID),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_residuals(y_true, y_pred, title: str = "Residuals") -> go.Figure:
    """Residual plot."""
    residuals = np.array(y_true) - np.array(y_pred)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.array(y_pred),
            y=residuals,
            mode="markers",
            marker=dict(
                color=residuals,
                colorscale=[[0, "#ff4d6a"], [0.5, "#4da9ff"], [1, "#00e5a0"]],
                opacity=0.7,
                size=6,
                line=dict(width=0.5, color="rgba(255,255,255,0.1)"),
            ),
            name="Residuals",
            hovertemplate="Predicted: %{x:.2f}<br>Residual: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.3)", line_width=1)
    fig.update_layout(
        title=title,
        xaxis_title="Predicted",
        yaxis_title="Residual (Actual - Predicted)",
        template="plotly_dark",
        height=400,
        font=_FONT,
        margin=_MARGIN,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hoverlabel=_HOVER,
        xaxis=dict(gridcolor=_GRID, zerolinecolor=_GRID),
        yaxis=dict(gridcolor=_GRID, zerolinecolor=_GRID),
    )
    return fig


def compare_models(results: dict) -> go.Figure:
    """Side-by-side bar chart comparing model metrics."""
    metrics = ["MAE", "RMSE", "MAPE (%)", "R²"]
    fig = go.Figure()
    colors = ["#4da9ff", "#00e5a0", "#f5a623"]
    for i, (model_name, model_metrics) in enumerate(results.items()):
        fig.add_trace(
            go.Bar(
                name=model_name,
                x=metrics,
                y=[model_metrics.get(m, 0) for m in metrics],
                marker_color=colors[i % len(colors)],
                marker_line_width=0,
                text=[f"{model_metrics.get(m, 0):.3f}" for m in metrics],
                textposition="outside",
                textfont=dict(size=11, color="rgba(160,180,220,0.8)"),
            )
        )
    fig.update_layout(
        title="Model Comparison",
        barmode="group",
        template="plotly_dark",
        height=420,
        yaxis_title="Value",
        font=_FONT,
        margin=_MARGIN,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        bargap=0.25,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
