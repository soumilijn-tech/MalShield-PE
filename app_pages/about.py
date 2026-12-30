"""Page 5 — About Project (Platform & Technical Overview)."""

import streamlit as st

from src.ember_v2_extractor import LIEF_VERSION


def render():
    st.title("About Project")
    st.markdown(
        "Technical architecture and specifications for **MalShield PE**, a **Machine Learning-Based Malware Detection Platform** "
        "for **Static Windows PE File Analysis**."
    )
    st.markdown("---")

    st.subheader("1. Problem Statement")
    st.write(
        "Traditional signature-based antivirus tools struggle to detect newly compiled, packed, or slightly modified "
        "Windows malware. **MalShield PE** applies static machine learning to inspect Windows Portable Executable "
        "(PE) files (`.exe`, `.dll`, `.sys`, `.scr`) and classify them as **Benign** or **Malware** *before execution*."
    )

    st.subheader("2. Dataset — EMBER 2018 v2")
    st.markdown(
        """
        - **Source:** [EMBER 2018 v2 Features on Kaggle](https://www.kaggle.com/datasets/dhoogla/ember-2018-v2-features) (Anderson & Roth, 2018).
        - **Raw Size:** `799,912` training rows and `199,956` test rows (`2,381` numeric features + `Label`).
        - **Target Column (`Label`):** `0` = Benign, `1` = Malware, `-1` = Unlabeled (excluded from training).
        - **Storage:** Preserved untouched as Parquet files inside `data/raw/`.
        """
    )

    st.subheader("3. Preprocessing Methodology")
    st.markdown(
        """
        1. Preserved the **official EMBER chronological train/test split** to prevent data leakage.
        2. Verified **0 NaN** and **0 infinite** feature values across both splits.
        3. Removed `199,992` unlabeled rows (`Label == -1`) from training.
        4. Removed `44` exact within-train duplicate rows and `20` cross-split overlapping hashes from test.
        5. Identified and dropped **39 constant (zero-variance) columns strictly on the training set**, then applied the same list to test.
        6. Final shapes: **`599,920 × 2,342`** training rows and **`199,939 × 2,342`** untouched test rows.
        """
    )

    st.subheader("4. Selected Features (2,342)")
    st.markdown(
        """
        Features follow the official EMBER v2 layout across **9 static PE groups**:
        1. Byte Histogram (`256`) & Byte-Entropy Histogram (`256`)
        2. Printable String Statistics (`104`)
        3. General File Info (`10`) & PE Header Info (`62`)
        4. Section Info (`255`), Imports (`1,280`), Exports (`128`), and Data Directories (`30`)
        """
    )

    st.subheader("5. ML Model & Technology Stack")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            - **Selected Model:** Tuned **LightGBM** (`n_estimators=600`, `num_leaves=127`, `learning_rate=0.04`)
            - **Training Strategy:** Memory-safe `75,000`-row stratified sample (`60k` train + `15k` val refit)
            - **Performance:** `95.87%` Accuracy · `95.88%` F1-Score · `0.9918` ROC-AUC
            - **Explainability:** SHAP `TreeExplainer`
            """
        )
    with c2:
        st.markdown(
            f"""
            - **Language:** Python 3.13
            - **ML / Data:** LightGBM, scikit-learn, NumPy, Pandas, PyArrow, SHAP
            - **PE Extraction:** LIEF (`{LIEF_VERSION}`) — static in-memory only
            - **Frontend & Testing:** Streamlit, Plotly, Pytest
            - **Notebooks:** `notebooks/01` through `05` (all executed)
            """
        )

    st.subheader("6. Safety & Limitations")
    st.markdown(
        f"""
        - **Never executes uploaded files:** All PE uploads are parsed strictly as raw bytes in memory (10 MB limit).
        - **LIEF compatibility:** Historical EMBER 2018 v2 vectors were generated with legacy `LIEF 0.9.0`; this app uses `LIEF {LIEF_VERSION}` with explicit PE bitmask normalization, so minor differences may occur on heavily packed binaries.
        - **Static analysis boundary:** Cannot observe runtime behavior; a Benign result is not a guarantee of safety.
        - **Dataset age:** EMBER 2018 covers binaries up to 2018; newer malware families may differ.
        """
    )
