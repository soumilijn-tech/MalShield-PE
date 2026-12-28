"""MalShield PE — Explainable AI-Based Windows Malware Detection System (EMBER 2018 v2)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app_pages import about, data_analysis, detect, drift, explainability, fp_analysis, home, performance
from app_pages.ui_utils import CUSTOM_CSS, load_metadata, load_metrics

st.set_page_config(
    page_title="MalShield PE — EMBER 2018 v2 Malware Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PAGES = {
    "Home Dashboard": home.render,
    "Malware Detection": detect.render,
    "Model Performance": performance.render,
    "SHAP Explainability": explainability.render,
    "Data Analysis": data_analysis.render,
    "False Positive Analysis": fp_analysis.render,
    "Concept Drift Monitoring": drift.render,
    "About Project": about.render,
}

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.35rem 0 0.75rem 0;">
          <div style="font-size: 1.38rem; font-weight: 800; color: #F8FAFC;">🛡️ MalShield PE</div>
          <div style="font-size: 0.76rem; color: #22D3EE;">EMBER 2018 v2 · Explainable AI</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    choice = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
    st.markdown("---")
    try:
        meta = load_metadata()
        metrics = load_metrics()
        bm = metrics["test_metrics"][meta["best_model_name"]]
        st.markdown(
            f"""
            <div style="font-size:0.8rem; color:#94A3B8; line-height:1.7;">
              <strong style="color:#E2E8F0;">Active Model:</strong> <code>{meta['best_model_name']}</code><br/>
              <strong style="color:#E2E8F0;">Features:</strong> <code>{meta['n_features']:,}</code> (EMBER v2)<br/>
              <strong style="color:#E2E8F0;">Test Set:</strong> <code>{meta['test_rows']:,}</code> PE binaries<br/>
              <strong style="color:#E2E8F0;">Test ROC-AUC:</strong> <code>{bm['roc_auc']:.4f}</code><br/>
              <strong style="color:#E2E8F0;">Test FPR:</strong> <code>{100*bm['fpr']:.2f}%</code><br/>
              <strong style="color:#FBBF24;">Binary Execution:</strong> Disabled
            </div>
            """,
            unsafe_allow_html=True,
        )
    except Exception:
        st.warning("EMBER artifacts still loading or missing.")

    st.markdown("---")
    st.caption(
        "Static ML triage only — never executes binaries and never claims a file is guaranteed safe."
    )

PAGES[choice]()
