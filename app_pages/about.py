"""Page 8 — About Project & Architecture."""

import streamlit as st

from app_pages.ui_utils import load_metadata, page_header


def render():
    meta = load_metadata()
    st.markdown(
        page_header(
            "System Architecture & Citations",
            "ℹ️ About MalShield PE",
            "End-to-end explainable AI malware detection pipeline engineered for zero leakage, honest security boundaries, and 7.73 GB RAM efficiency.",
            "ms-badge-green",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        **MalShield PE** is a complete, explainable AI-based Windows malware detection system built on the
        benchmark **[EMBER 2018 v2 Features](https://www.kaggle.com/datasets/dhoogla/ember-2018-v2-features)**
        dataset and engineered specifically to run reliably on a **`7.73 GB` RAM laptop** with zero data leakage
        and honest cybersecurity boundaries.
        """
    )

    st.markdown("### End-to-End Architecture")
    st.markdown(
        """
        ```
        Kaggle EMBER 2018 v2 Parquet (data/raw/, untouched, SHA-256 verified)
            └─► Streaming PyArrow Forensic Audit (10k-row batches, ~380 MB peak RAM)
                  ├─► Dropped 199,992 unlabeled rows (Label = -1)
                  ├─► Dropped 17 cross-split duplicates (0 leakage verified)
                  └─► Dropped 39 train-constant zero-variance cols -> 2,342 features
                        └─► Memory-Safe Training (src/train_ember.py)
                              ├─► Incremental SGD Logistic Regression (FULL 599,920 train rows)
                              ├─► Random Forest · XGBoost · LightGBM (60k stratified sample)
                              ├─► Hyperparameter Tuning (15k validation split, refit 75k)
                              └─► Chunked Evaluation (ALL 199,939 untouched test binaries)
                                    ├─► SHAP TreeExplainer (Global + Groups + Local)
                                    ├─► False Positive Root-Cause Audit
                                    ├─► Honest Drift Limitation + Simulated Sensitivity Demo
                                    └─► 8-Page Streamlit App + Vector Upload Validation
        ```
        """
    )

    st.markdown("### Dataset & Citations")
    st.markdown(
        """
        - **Primary Dataset:** [`dhoogla/ember-2018-v2-features`](https://www.kaggle.com/datasets/dhoogla/ember-2018-v2-features) (`CC BY-NC-SA 4.0`)
        - **Original Paper:** H. S. Anderson and P. Roth, *"EMBER: An Open Dataset for Training Static PE Malware Machine Learning Models,"* arXiv:1804.04637, 2018.
        - **Preserved Earlier Module:** Raw Brazilian Malware Dataset (`Ceschin et al., IEEE S&P 2018`) artifacts remain intact inside `models/`, `data/raw/`, and `data/processed/`.
        """
    )

    st.markdown("### Security Guarantees & Limitations")
    st.markdown(
        f"""
        <div class="ms-card" style="line-height:1.75; color:#CBD5E1;">
          <ul>
            <li><strong>Zero Binary Execution:</strong> MalShield PE never executes any file or payload.</li>
            <li><strong>No Fake Features:</strong> {meta['exe_upload_reason']}</li>
            <li><strong>Not a Safety Guarantee:</strong> ML probability scores are triage aids — always pair with EDR, sandboxing, and threat intelligence.</li>
            <li><strong>Hardware Trade-off:</strong> Tree models were trained on a stratified 60k–75k sample (rather than full 599,920) to fit safely in 7.73 GB RAM, while SGD Logistic Regression trained on all 599,920 rows and ALL models evaluated on all 199,939 untouched test rows.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
