"""Page 3 — Model Performance (Metrics, Confusion Matrix, ROC & Comparison)."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui_utils import load_metrics


def render():
    metrics = load_metrics()
    best_name = metrics["best_model_name"]
    test_m = metrics["test_metrics"]
    bm = test_m[best_name]

    st.title("Model Performance")
    st.markdown(
        f"Evaluation of **{best_name}** and baseline models on the untouched "
        f"**{metrics['test_rows']:,}-sample** EMBER 2018 v2 test set (threshold = `0.50`)."
    )
    st.markdown("---")

    # Essential metrics row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{100*bm['accuracy']:.2f}%")
    c2.metric("Precision", f"{100*bm['precision']:.2f}%")
    c3.metric("Recall", f"{100*bm['recall']:.2f}%")
    c4.metric("F1-Score", f"{100*bm['f1']:.2f}%")
    c5.metric("ROC-AUC", f"{bm['roc_auc']:.4f}")

    st.markdown("")
    col_cm, col_roc = st.columns(2)
    with col_cm:
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=[[bm["tn"], bm["fp"]], [bm["fn"], bm["tp"]]],
                x=["Predicted Benign (0)", "Predicted Malware (1)"],
                y=["Actual Benign (0)", "Actual Malware (1)"],
                text=[
                    [f"TN: {bm['tn']:,}", f"FP: {bm['fp']:,}"],
                    [f"FN: {bm['fn']:,}", f"TP: {bm['tp']:,}"],
                ],
                texttemplate="%{text}",
                textfont={"size": 15, "color": "#F8FAFC"},
                colorscale=[[0.0, "#1E293B"], [0.5, "#0E7490"], [1.0, "#0284C7"]],
                showscale=False,
                xgap=4,
                ygap=4,
            )
        )
        fig_cm.update_layout(
            title="Confusion Matrix — Tuned LightGBM",
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            height=360,
            yaxis=dict(autorange="reversed"),
            margin=dict(l=20, r=20, t=48, b=20),
        )
        st.plotly_chart(fig_cm, width="stretch")

    with col_roc:
        palette = ["#94A3B8", "#38BDF8", "#818CF8", "#22D3EE", "#10B981"]
        fig_roc = go.Figure()
        for i, (name, rd) in enumerate(metrics["roc_data"].items()):
            is_best = name == best_name
            fig_roc.add_trace(
                go.Scatter(
                    x=rd["fpr"],
                    y=rd["tpr"],
                    mode="lines",
                    name=f"{name} ({test_m[name]['roc_auc']:.4f})",
                    line=dict(color=palette[i % len(palette)], width=3.0 if is_best else 1.8),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(dash="dash", color="#475569", width=1.2),
            )
        )
        fig_roc.update_layout(
            title="ROC Curves — All Evaluated Models",
            xaxis_title="False Positive Rate (FPR)",
            yaxis_title="True Positive Rate (Recall)",
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            height=360,
            legend=dict(font=dict(size=10), y=0.04, x=0.98, xanchor="right"),
            margin=dict(l=20, r=20, t=48, b=20),
        )
        st.plotly_chart(fig_roc, width="stretch")

    st.subheader("Model Comparison")
    names = list(test_m.keys())
    fig_bar = go.Figure()
    for label, key, color in [
        ("Accuracy", "accuracy", "#38BDF8"),
        ("F1-Score", "f1", "#818CF8"),
        ("ROC-AUC", "roc_auc", "#10B981"),
    ]:
        fig_bar.add_trace(
            go.Bar(
                name=label,
                x=names,
                y=[test_m[n][key] for n in names],
                marker_color=color,
                text=[f"{test_m[n][key]:.3f}" for n in names],
                textposition="outside",
            )
        )
    fig_bar.update_layout(
        barmode="group",
        yaxis=dict(range=[0.80, 1.03], title="Score"),
        xaxis_tickangle=-12,
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#111827",
        height=340,
        margin=dict(l=20, r=20, t=25, b=60),
    )
    st.plotly_chart(fig_bar, width="stretch")

    rows = []
    for name, m in test_m.items():
        rows.append({
            "Model": f"{name} (Selected)" if name == best_name else name,
            "Accuracy": f"{100*m['accuracy']:.2f}%",
            "Precision": f"{100*m['precision']:.2f}%",
            "Recall": f"{100*m['recall']:.2f}%",
            "F1-Score": f"{100*m['f1']:.2f}%",
            "ROC-AUC": f"{m['roc_auc']:.4f}",
            "FPR": f"{100*m['fpr']:.2f}%",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
