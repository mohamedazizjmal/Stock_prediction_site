import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.evaluation import compare_models, plot_predictions_vs_actual


def _render_section_header(title: str, subtitle: str = ""):
    """Render an ORACLE-style section header."""
    sub_html = f'<p class="oracle-section-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(f"""
    <div style="margin: 1.5rem 0 1rem 0;" class="fade-in">
        <div class="oracle-section-label">{title}</div>
        {sub_html}
    </div>
    """, unsafe_allow_html=True)


def render_model_comparison(results: dict, ticker: str):
    """Render model comparison with ORACLE styling."""
    if len(results) < 2:
        st.markdown("""
        <div class="status-box fade-in">
            <div class="icon">&#9673;</div>
            <h3>Model Comparison</h3>
            <p>Run at least two models to see a head-to-head comparison. Select <strong>"Both"</strong> or <strong>"All"</strong> in the sidebar and click <strong>ANALYZE</strong>.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    metrics_data = {}
    for model_name, result in results.items():
        if result and "metrics" in result:
            metrics_data[model_name] = result["metrics"]

    if len(metrics_data) < 2:
        st.warning("Need results from at least two models to compare.")
        return

    # --- Winner determination ---
    r2_scores = {name: m["R\u00b2"] for name, m in metrics_data.items()}
    rmse_scores = {name: m["RMSE"] for name, m in metrics_data.items()}
    winner = max(r2_scores, key=r2_scores.get)
    loser = min(r2_scores, key=r2_scores.get)

    st.markdown(f"""
    <div class="winner-card fade-in">
        <div class="trophy">&#9670;</div>
        <h3>{winner}</h3>
        <p>R\u00b2 = <strong>{r2_scores[winner]:.4f}</strong> vs {r2_scores[loser]:.4f} &mdash;
        RMSE = <strong>{rmse_scores[winner]:.4f}</strong></p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    # --- Side-by-side model cards ---
    _render_section_header("HEAD TO HEAD", "Metric-by-metric comparison")
    cols = st.columns(len(metrics_data))

    for i, (model_name, metrics) in enumerate(metrics_data.items()):
        with cols[i]:
            is_winner = model_name == winner
            border_color = "rgba(0, 229, 160, 0.35)" if is_winner else "#1e2530"
            badge = '<span class="oracle-badge bull">WINNER</span>' if is_winner else ""

            st.markdown(f"""
            <div class="glass-card" style="border-color: {border_color}; text-align:center; padding:1.2rem;">
                <div style="font-family: 'Syne', sans-serif; font-size: 1rem; font-weight: 700; color: #e8edf5; margin-bottom: 6px;">{model_name}</div>
                {badge}
            </div>
            """, unsafe_allow_html=True)

            for k, v in metrics.items():
                is_best = False
                if k in ["MAE", "RMSE", "MAPE (%)"]:
                    is_best = v == min(m[k] for m in metrics_data.values())
                elif k == "R\u00b2":
                    is_best = v == max(m[k] for m in metrics_data.values())

                val_color = "#00e5a0" if is_best else "#e8edf5"
                st.markdown(f"""
                <div class="kpi-card fade-in" style="margin-bottom:0.5rem;">
                    <div class="kpi-label">{k}</div>
                    <div class="kpi-value" style="color:{val_color};">{v:.4f}</div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("")

    # --- Comparison bar chart ---
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    _render_section_header("METRIC COMPARISON", "Visual side-by-side breakdown")

    metric_names = ["MAE", "RMSE", "MAPE (%)", "R\u00b2"]
    fig = go.Figure()
    bar_colors = ["#4da9ff", "#00e5a0"]
    for i, (model_name, model_metrics) in enumerate(metrics_data.items()):
        fig.add_trace(go.Bar(
            name=model_name,
            x=metric_names,
            y=[model_metrics.get(m, 0) for m in metric_names],
            marker_color=bar_colors[i % len(bar_colors)],
            marker_line=dict(width=0),
            text=[f"{model_metrics.get(m, 0):.3f}" for m in metric_names],
            textposition="outside",
            textfont=dict(size=10, color="#8a95a8"),
        ))

    fig.update_layout(
        barmode="group",
        template="plotly_dark",
        height=420,
        yaxis_title="Value",
        font=dict(family="DM Mono, monospace"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=40, b=10),
        bargap=0.25,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- Detailed comparison table ---
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    _render_section_header("FULL BREAKDOWN")

    comp_df = pd.DataFrame(metrics_data).T
    comp_df.index.name = "Model"
    st.dataframe(
        comp_df.style.format("{:.4f}")
        .highlight_min(axis=0, subset=["MAE", "RMSE", "MAPE (%)"], props="background-color: rgba(0, 229, 160, 0.12); color: #00e5a0; font-weight: bold;")
        .highlight_max(axis=0, subset=["R\u00b2"], props="background-color: rgba(0, 229, 160, 0.12); color: #00e5a0; font-weight: bold;"),
        use_container_width=True,
    )
