"""Page 6 — False Positive Analysis (EMBER 2018 v2)."""

import numpy as np
import pandas as pd
import streamlit as st

from app_pages.ui_utils import (
    EMBER_FIGS_DIR,
    compute_local_shap,
    kpi_card,
    load_metadata,
    load_metrics,
    load_model,
    load_ui_samples,
    page_header,
    plot_local_shap_bar,
)


def render():
    metrics = load_metrics()
    meta = load_metadata()
    model = load_model()
    fp = metrics["false_positive_summary"]
    feat_cols = meta["feature_columns"]

    st.markdown(
        page_header(
            "SOC Alert Quality Audit",
            "🚨 False Positive Analysis",
            "Examine benign binaries flagged as malware, score distributions, and per-sample SHAP root causes to reduce analyst alert fatigue.",
            "ms-badge-amber",
        ),
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(kpi_card("False Positives", f"{fp['fp_count']:,}", f"Out of {fp['total_test_benign']:,} benign", "#FBBF24"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card("False Positive Rate", f"{fp['fpr_pct']:.2f}%", "Threshold = 0.50", "#22D3EE"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card("High-Conf FPs (≥ 0.80)", f"{fp['high_conf_fp_ge_0_8']:,}", f"≥ 0.90: {fp['high_conf_fp_ge_0_9']:,}", "#F43F5E"), unsafe_allow_html=True)
    with c4:
        st.markdown(kpi_card("False Negatives", f"{fp['fn_count']:,}", f"Mean prob: {fp['fn_mean_prob']:.3f}", "#A78BFA"), unsafe_allow_html=True)

    p_img = EMBER_FIGS_DIR / "08_false_positive_distribution.png"
    if p_img.exists():
        st.image(str(p_img), caption="Predicted malware probability distributions for False Positives and False Negatives.", width="stretch")

    st.markdown("### Top SHAP Feature Values: False Positives vs. True Negatives (Sampled)")
    rows = []
    for fc, stats in fp["fp_vs_tn_top_features"].items():
        rows.append({
            "Feature": fc,
            "EMBER Group": stats["group"],
            "TN Mean": stats["tn_mean"],
            "FP Mean": stats["fp_mean"],
            "TN Median": stats["tn_median"],
            "FP Median": stats["fp_median"],
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown("### Root-Cause SHAP Inspector (Real Misclassified Benign Binaries)")
    ui_df = load_ui_samples()
    fps = ui_df[ui_df["outcome"] == "FP"].sort_values("pred_prob", ascending=False).reset_index(drop=True)
    if len(fps) > 0:
        idx = st.slider(f"Select False Positive ({len(fps)} available, highest confidence first)", 0, len(fps) - 1, 0, key="ember_fp_idx")
        row = fps.iloc[idx]
        X_vec = row[feat_cols].to_numpy(dtype=np.float32).reshape(1, -1)
        prob = float(model.predict_proba(X_vec)[0, 1])
        st.write(f"**Test Row ID:** `{int(row['test_row_id']):,}` | **Predicted Malware Prob:** `{100*prob:.2f}%`")
        contrib, _ = compute_local_shap(X_vec)
        st.plotly_chart(plot_local_shap_bar(contrib, X_vec[0], feat_cols, top_k=12), width="stretch")
    else:
        st.success("No false positives present in the sampled UI subset.")
