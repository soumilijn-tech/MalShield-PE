"""Page 1 — Home Dashboard (Cybersecurity Analysis Platform Overview)."""

import streamlit as st

from app_pages.ui_utils import kpi_card, load_feature_meta, load_metadata, load_metrics


def render():
    metrics = load_metrics()
    meta = load_metadata()
    fmeta = load_feature_meta()
    best_name = metrics["best_model_name"]
    bm = metrics["test_metrics"][best_name]

    st.title("MalShield PE")
    st.markdown(
        "A **Machine Learning-Based Malware Detection Platform** for **Static Windows PE File Analysis** "
        "(<code>.exe</code>, <code>.dll</code>, <code>.sys</code>, <code>.scr</code>). Powered by the "
        "**EMBER 2018 v2 Dataset** and a **LightGBM Classification Engine**, MalShield PE delivers "
        "**Explainable Malware Detection** without executing uploaded binaries.",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # Key project & model metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            kpi_card("Labeled Samples", f"{fmeta['shapes']['cleaned_dataset'][0]:,}", "599,920 train · 199,939 test", "#22D3EE"),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            kpi_card("Selected Features", f"{meta['n_features']:,}", "From 2,381 raw EMBER features", "#818CF8"),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            kpi_card("Test Accuracy", f"{100*bm['accuracy']:.2f}%", f"F1-Score: {100*bm['f1']:.2f}%", "#10B981"),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            kpi_card("Test ROC-AUC", f"{bm['roc_auc']:.4f}", f"FPR: {100*bm['fpr']:.2f}% (threshold 0.50)", "#F59E0B"),
            unsafe_allow_html=True,
        )

    st.markdown("")
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Dataset Information")
        st.markdown(
            f"""
            <div class="ms-card" style="line-height:1.85; color:#CBD5E1;">
              <strong>Dataset:</strong> EMBER 2018 v2 Features (Kaggle)<br/>
              <strong>File Type:</strong> Windows PE executables (<code>.exe</code>, <code>.dll</code>, <code>.sys</code>, <code>.scr</code>)<br/>
              <strong>Target Column:</strong> <code>Label</code> (<code>0</code> = Benign, <code>1</code> = Malware)<br/>
              <strong>Cleaning:</strong> Removed 199,992 unlabeled rows, duplicates, and 39 constant columns<br/>
              <strong>Split:</strong> Official chronological train/test split (no leakage)<br/>
              <strong>Class Balance:</strong> ~50% Benign / ~50% Malware
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_r:
        st.subheader("Active ML Model")
        st.markdown(
            f"""
            <div class="ms-card" style="line-height:1.85; color:#CBD5E1;">
              <strong>Model:</strong> {best_name}<br/>
              <strong>Algorithm:</strong> Gradient Boosted Decision Trees (LightGBM)<br/>
              <strong>Input Schema:</strong> {meta['n_features']:,} <code>float32</code> features<br/>
              <strong>Training Data:</strong> 75,000 stratified sample (memory-safe)<br/>
              <strong>Evaluation Set:</strong> {metrics['test_rows']:,} untouched test samples<br/>
              <strong>Execution Policy:</strong> Disabled (static byte &amp; header parsing only)
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Key Evaluation Metrics (Threshold = 0.50)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{100*bm['accuracy']:.2f}%")
    m2.metric("Precision", f"{100*bm['precision']:.2f}%")
    m3.metric("Recall", f"{100*bm['recall']:.2f}%")
    m4.metric("F1-Score", f"{100*bm['f1']:.2f}%")
    m5.metric("ROC-AUC", f"{bm['roc_auc']:.4f}")
