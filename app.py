"""MalShield PE — Clean 5-Page Academic Static Windows Malware Detection System."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app_pages import about, detect, home, performance, shap_page
from app_pages.ui_utils import CUSTOM_CSS, load_metadata, load_metrics

st.set_page_config(
    page_title="MalShield PE — Malware Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PAGES = {
    "Home Dashboard": home.render,
    "Malware Detection": detect.render,
    "Model Performance": performance.render,
    "SHAP Explainability": shap_page.render,
    "About Project": about.render,
}

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.25rem 0 0.65rem 0;">
          <div style="font-size: 1.32rem; font-weight: 700; color: #F8FAFC;">MalShield PE</div>
          <div style="font-size: 0.8rem; color: #94A3B8;">Static Windows PE Malware Detection</div>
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
            <div style="font-size:0.82rem; color:#CBD5E1; line-height:1.8;">
              <strong>Model:</strong> LightGBM<br/>
              <strong>Dataset:</strong> EMBER 2018 v2<br/>
              <strong>Features:</strong> {meta['n_features']:,}<br/>
              <strong>Accuracy:</strong> {100*bm['accuracy']:.2f}%<br/>
              <strong>ROC-AUC:</strong> {bm['roc_auc']:.4f}
            </div>
            """,
            unsafe_allow_html=True,
        )
    except Exception:
        st.warning("Model artifacts could not be loaded.")

    st.markdown("---")
    st.caption("Static analysis only. Uploaded files are never executed.")

PAGES[choice]()
