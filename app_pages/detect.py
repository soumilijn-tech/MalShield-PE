"""Page 2 — Malware Detection (Clean Static PE Upload & Prediction)."""

import io

import numpy as np
import pandas as pd
import streamlit as st

from app_pages.ui_utils import load_metadata, load_model, plot_risk_gauge
from src.ember_v2_extractor import (
    LIEF_VERSION,
    MAX_PE_UPLOAD_BYTES,
    EmberExtractionError,
    EmberV2PEFeatureExtractor,
)

# Kept exported for automated validation tests (tests/test_detection_edge_cases.py)
MAX_VECTOR_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB hard limit


def validate_ember_vector_bytes(file_bytes: bytes, filename: str, feat_cols: list[str]) -> pd.DataFrame:
    """Safely validate uploaded EMBER 2018 v2 CSV/Parquet feature vector without executing anything."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty (0 bytes).")
    if len(file_bytes) > MAX_VECTOR_UPLOAD_BYTES:
        mb = len(file_bytes) / (1024 * 1024)
        raise ValueError(f"File size ({mb:.2f} MB) exceeds the 10 MB safe upload limit.")
    lower = filename.lower()
    if lower.endswith(".parquet"):
        df_in = pd.read_parquet(io.BytesIO(file_bytes))
    elif lower.endswith(".csv"):
        df_in = pd.read_csv(io.BytesIO(file_bytes))
    else:
        raise ValueError(f"Unsupported format '{filename}'. Only .parquet or .csv feature vectors are allowed.")
    if len(df_in) == 0:
        raise ValueError("Uploaded feature vector file contains 0 rows.")
    missing = [c for c in feat_cols if c not in df_in.columns]
    if missing:
        raise ValueError(f"Schema mismatch: missing {len(missing)} required EMBER columns (e.g. {missing[:5]}).")
    X_arr = df_in[feat_cols].to_numpy(dtype=np.float32)
    if not np.isfinite(X_arr).all():
        raise ValueError("Validation failed: feature vector contains NaN or infinite values.")
    return df_in[feat_cols].astype(np.float32)


@st.cache_resource
def _load_extractor() -> EmberV2PEFeatureExtractor:
    return EmberV2PEFeatureExtractor()


def render():
    model = load_model()
    meta = load_metadata()

    st.title("Malware Detection")
    st.markdown(
        "Upload a Windows PE file (`.exe`, `.dll`, `.sys`, `.scr`) to extract EMBER v2 features statically "
        "and predict whether it is **Benign** or **Malware**. Uploaded files are **never executed**."
    )
    st.markdown("---")

    st.caption(
        f"Max file size: {MAX_PE_UPLOAD_BYTES // (1024 * 1024)} MB · Static parsing with LIEF {LIEF_VERSION} "
        "(EMBER 2018 v2 was built with legacy LIEF 0.9.0; minor differences may occur on heavily packed files). "
        "A Benign prediction is a probability estimate, not a guarantee of safety."
    )

    threshold = st.slider(
        "Classification Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Files with malware probability at or above this threshold are classified as Malware.",
    )

    uploaded = st.file_uploader(
        "Upload Windows PE file (.exe, .dll, .sys, .scr)",
        type=["exe", "dll", "sys", "scr"],
        accept_multiple_files=False,
    )

    if uploaded is None:
        st.info("Upload a Windows `.exe` or `.dll` file above to start static analysis.")
        return

    raw_bytes = uploaded.getvalue()
    try:
        with st.spinner("Extracting 2,342 EMBER v2 features statically..."):
            extractor = _load_extractor()
            pe_info = extractor.extract_raw_and_vector(raw_bytes, filename=uploaded.name)
            X_vec = pe_info["vector_2342"].reshape(1, -1)
            malware_prob = float(model.predict_proba(X_vec)[0, 1])

        is_malware = malware_prob >= threshold
        confidence = malware_prob if is_malware else (1.0 - malware_prob)

        col_l, col_r = st.columns([1.0, 1.25])
        with col_l:
            st.plotly_chart(plot_risk_gauge(malware_prob, threshold), width="stretch")

        with col_r:
            if is_malware:
                st.markdown(
                    f"""
                    <div class="ms-danger-box">
                      <h3 style="margin:0 0 0.4rem 0; color:#FB7185;">Prediction: MALWARE</h3>
                      <strong>Prediction Confidence:</strong> {100*confidence:.2f}%<br/>
                      <strong>Malware Probability:</strong> {100*malware_prob:.2f}%<br/>
                      <strong>Threshold Used:</strong> {100*threshold:.0f}%
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="ms-safe-box">
                      <h3 style="margin:0 0 0.4rem 0; color:#34D399;">Prediction: BENIGN</h3>
                      <strong>Prediction Confidence:</strong> {100*confidence:.2f}%<br/>
                      <strong>Malware Probability:</strong> {100*malware_prob:.2f}%<br/>
                      <strong>Threshold Used:</strong> {100*threshold:.0f}%
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.subheader("Extracted PE Details")
            st.code(
                f"Filename       : {pe_info['filename']}\n"
                f"File Size      : {pe_info['size_bytes']:,} bytes\n"
                f"Architecture   : {pe_info['machine']} ({pe_info['magic']})\n"
                f"Subsystem      : {pe_info['subsystem']}\n"
                f"Sections       : {pe_info['num_sections']}\n"
                f"Imports        : {pe_info['num_imports']} | Exports: {pe_info['num_exports']}\n"
                f"Signed         : {pe_info['has_signature']}\n"
                f"String Entropy : {pe_info['string_entropy']:.3f}\n"
                f"Features Used  : {meta['n_features']:,} (from 2,381 EMBER v2)\n"
                f"SHA-256        : {pe_info['sha256']}"
            )

    except EmberExtractionError as exc:
        st.error(f"PE Validation Failed: {exc}")
    except Exception as exc:
        st.error(f"Static Analysis Error: {exc}")
