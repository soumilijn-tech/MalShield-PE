"""Page 3 — Model Performance, Class-Wise Audit, Low-FPR Operating Points & Exports."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui_utils import (
    EMBER_FIGS_DIR,
    kpi_card,
    load_comparison_csv_bytes,
    load_metrics,
    load_ml_quality_audit,
    page_header,
)


def render():
    metrics = load_metrics()
    audit = load_ml_quality_audit()
    best_name = metrics["best_model_name"]
    test_m = metrics["test_metrics"]
    bm = test_m[best_name]

    st.markdown(
        page_header(
            "Untouched Test Split · n = 199,939",
            "📊 Model Performance & Threshold Tuning",
            "Compare all 4 trained algorithms across Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, FPR, class-wise metrics, and enterprise low-FPR operating points.",
            "ms-badge-cyan",
        ),
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(kpi_card("Best ROC-AUC", f"{bm['roc_auc']:.4f}", "Tuned LightGBM (75k)", "#22D3EE"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card("PR-AUC", f"{bm['pr_auc']:.4f}", "Average Precision", "#A78BFA"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card("TPR @ 0.1% FPR", f"{100*bm['tpr_at_0_1_fpr']:.2f}%", "Strict enterprise SOC bar", "#10B981"), unsafe_allow_html=True)
    with c4:
        st.markdown(kpi_card("TPR @ 1.0% FPR", f"{100*bm['tpr_at_1_fpr']:.2f}%", "Balanced endpoint bar", "#FBBF24"), unsafe_allow_html=True)

    st.markdown("### All Models Comparison Table (Threshold = 0.50)")
    tbl = []
    for name, m in test_m.items():
        tbl.append({
            "Model": f"{name} ⭐" if name == best_name else name,
            "Acc": f"{m['accuracy']:.4f}",
            "Prec": f"{m['precision']:.4f}",
            "Rec": f"{m['recall']:.4f}",
            "F1": f"{m['f1']:.4f}",
            "ROC-AUC": f"{m['roc_auc']:.4f}",
            "PR-AUC": f"{m['pr_auc']:.4f}",
            "FPR": f"{100*m['fpr']:.2f}%",
            "TPR@0.1%": f"{100*m['tpr_at_0_1_fpr']:.1f}%",
        })
    st.dataframe(pd.DataFrame(tbl), width="stretch", hide_index=True)

    # Download Exports Bar
    ex1, ex2, ex3 = st.columns(3)
    with ex1:
        comp_bytes = load_comparison_csv_bytes()
        if comp_bytes:
            st.download_button("⬇️ Comparison Table (CSV)", data=comp_bytes, file_name="ember_model_comparison.csv", mime="text/csv", width="stretch")
    with ex2:
        cm_png = EMBER_FIGS_DIR / "02_confusion_matrix.png"
        if cm_png.exists():
            st.download_button("🖼️ Confusion Matrix (PNG)", data=cm_png.read_bytes(), file_name="malshield_confusion_matrix.png", mime="image/png", width="stretch")
    with ex3:
        roc_png = EMBER_FIGS_DIR / "01_roc_pr_curves.png"
        if roc_png.exists():
            st.download_button("🖼️ ROC & PR Curves (PNG)", data=roc_png.read_bytes(), file_name="malshield_roc_pr_curves.png", mime="image/png", width="stretch")

    col1, col2 = st.columns(2)
    palette = ["#94A3B8", "#38BDF8", "#A78BFA", "#22D3EE", "#10B981"]
    with col1:
        fig_roc = go.Figure()
        for i, (name, rd) in enumerate(metrics["roc_data"].items()):
            fig_roc.add_trace(go.Scatter(
                x=rd["fpr"], y=rd["tpr"], mode="lines",
                name=f"{name} ({test_m[name]['roc_auc']:.4f})",
                line=dict(color=palette[i % len(palette)], width=3 if name == best_name else 1.7),
            ))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#64748B"), showlegend=False))
        fig_roc.update_layout(
            title="ROC Curves (n = 199,939 Untouched Test Set)",
            xaxis_title="False Positive Rate (FPR)", yaxis_title="True Positive Rate (Recall)",
            template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827", height=390,
            legend=dict(y=0.04, x=0.98, xanchor="right", font=dict(size=10)),
        )
        st.plotly_chart(fig_roc, width="stretch")

    with col2:
        fig_pr = go.Figure()
        for i, (name, prd) in enumerate(metrics["pr_data"].items()):
            fig_pr.add_trace(go.Scatter(
                x=prd["recall"], y=prd["precision"], mode="lines",
                name=f"{name} ({test_m[name]['pr_auc']:.4f})",
                line=dict(color=palette[i % len(palette)], width=3 if name == best_name else 1.7),
            ))
        fig_pr.update_layout(
            title="Precision-Recall Curves",
            xaxis_title="Recall", yaxis_title="Precision",
            template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827", height=390,
            legend=dict(y=0.04, x=0.02, xanchor="left", font=dict(size=10)),
        )
        st.plotly_chart(fig_pr, width="stretch")

    st.markdown(f"### Interactive Threshold Trade-off — `{best_name}`")
    sweep = metrics["threshold_sweep"][best_name]
    sel_thr = st.select_slider("Decision Threshold", options=[d["threshold"] for d in sweep], value=0.5)
    sel = next(d for d in sweep if d["threshold"] == sel_thr)

    tc1, tc2 = st.columns([1.15, 1.0])
    with tc1:
        fig_cm = go.Figure(data=go.Heatmap(
            z=[[sel["tn"], sel["fp"]], [sel["fn"], sel["tp"]]],
            x=["Pred Benign (0)", "Pred Malware (1)"],
            y=["Actual Benign (0)", "Actual Malware (1)"],
            text=[[f"TN: {sel['tn']:,}", f"FP: {sel['fp']:,}"], [f"FN: {sel['fn']:,}", f"TP: {sel['tp']:,}"]],
            texttemplate="%{text}", textfont={"size": 15, "color": "#F8FAFC"},
            colorscale=[[0.0, "#1E293B"], [0.5, "#0E7490"], [1.0, "#0284C7"]],
            showscale=False, xgap=4, ygap=4,
        ))
        fig_cm.update_layout(
            title=f"Confusion Matrix @ Threshold = {sel_thr:.2f}",
            template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827",
            height=320, yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_cm, width="stretch")

    with tc2:
        st.markdown(
            f"""
            <div class="ms-card" style="line-height:1.9; font-size:0.95rem;">
              <strong>Accuracy:</strong> {100*sel['accuracy']:.2f}%<br/>
              <strong>Precision:</strong> {100*sel['precision']:.2f}%<br/>
              <strong>Recall (TPR):</strong> {100*sel['recall']:.2f}%<br/>
              <strong>F1-Score:</strong> {100*sel['f1']:.2f}%<br/>
              <strong>False Positive Rate (FPR):</strong> <span style="color:#FBBF24;">{100*sel['fpr']:.2f}%</span> ({sel['fp']:,} benign alerts)<br/>
              <strong>False Negative Rate (FNR):</strong> <span style="color:#FB7185;">{100*sel['fnr']:.2f}%</span> ({sel['fn']:,} missed malware)
            </div>
            """,
            unsafe_allow_html=True,
        )

    if audit:
        st.markdown("### Independent ML Quality Audit: Class-Wise Metrics & Low-FPR Table")
        ac1, ac2 = st.columns(2)
        with ac1:
            cr = audit["class_wise_report"]
            st.dataframe(
                pd.DataFrame([
                    {"Class": "Goodware (0)", "Precision": f"{cr['Goodware (0)']['precision']:.5f}", "Recall": f"{cr['Goodware (0)']['recall']:.5f}", "F1": f"{cr['Goodware (0)']['f1-score']:.5f}", "Support": f"{int(cr['Goodware (0)']['support']):,}"},
                    {"Class": "Malware (1)", "Precision": f"{cr['Malware (1)']['precision']:.5f}", "Recall": f"{cr['Malware (1)']['recall']:.5f}", "F1": f"{cr['Malware (1)']['f1-score']:.5f}", "Support": f"{int(cr['Malware (1)']['support']):,}"},
                ]),
                width="stretch", hide_index=True,
            )
            ov = audit["overall_metrics"]
            nd = audit["near_duplicates_rounded_2dec"]
            st.caption(
                f"Calibration: **Brier Score** `{ov['brier_score']:.5f}` · **Log Loss** `{ov['log_loss']:.5f}` · "
                f"Exact cross-split dups: **`0`** · 2-dec quantized near-dups: `{nd['count']:,}` (`{nd['pct_of_test']:.2f}%`)."
            )
        with ac2:
            st.dataframe(
                pd.DataFrame([
                    {"Max FPR": f"{p['max_fpr_pct']:.2f}%", "Actual FPR": f"{p['actual_fpr_pct']:.3f}%", "TPR (Recall)": f"{p['tpr_pct']:.2f}%", "Threshold": p["threshold"], "FP / 100k": f"{p['est_fp_per_100k']:,}"}
                    for p in audit["low_fpr_operating_points"]
                ]),
                width="stretch", hide_index=True,
            )

    with st.expander("View Hyperparameter Tuning Log (Validation Set Only — 15,000 Rows)"):
        st.dataframe(
            pd.DataFrame([
                {"Trial": t["trial"], "Val ROC-AUC": t["val_roc_auc"], "Val TPR@0.1%FPR": t["val_tpr_at_0_1_fpr"], "Hyperparameters": str(t["params"])}
                for t in metrics["tuning_log"]
            ]),
            width="stretch", hide_index=True,
        )
