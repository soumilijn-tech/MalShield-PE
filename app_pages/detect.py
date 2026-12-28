"""Page 2 — Advanced Malware Detection (Verdict, Risk Tier, Threshold, Waterfall SHAP, PDF/JSON/CSV)."""

import io
import json

import numpy as np
import pandas as pd
import streamlit as st

from app_pages.ui_utils import (
    classify_risk_tier,
    compute_local_shap,
    ember_feature_group,
    load_metadata,
    load_model,
    load_ui_samples,
    page_header,
    plot_local_shap_bar,
    plot_risk_gauge,
    plot_shap_waterfall,
    record_analysis_event,
)
from src.ember_v2_extractor import (
    LIEF_VERSION,
    MAX_PE_UPLOAD_BYTES,
    EmberExtractionError,
    EmberV2PEFeatureExtractor,
)
from src.report_generator import build_prediction_pdf

MAX_VECTOR_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB hard limit


@st.cache_resource
def _load_ember_extractor() -> EmberV2PEFeatureExtractor:
    return EmberV2PEFeatureExtractor()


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


def render():
    model = load_model()
    meta = load_metadata()
    feat_cols = meta["feature_columns"]

    st.markdown(
        page_header(
            "Malware Triage · Zero Execution",
            "🔍 Advanced Malware Detection & Explainable Triage",
            "Malware / Goodware verdicts, calibrated probability score, heuristic risk tier (Low / Medium / High / Critical), SHAP waterfall explanations, and downloadable PDF / JSON / CSV reports.",
            "ms-badge-cyan",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="ms-warn-box">
          <strong>Probability vs. Risk Disclaimer:</strong> The displayed score is the ML classifier's <em>predicted probability</em> on static EMBER features — <strong>not</strong> a guaranteed real-world compromise probability. Risk tiers (Low / Medium / High / Critical) are SOC triage heuristics only. Uploaded files are <strong>never executed</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_ds, tab_vec, tab_exe = st.tabs([
        "🧪 Untouched EMBER Test Samples",
        "📄 Upload 2,342-Feature Vector (CSV/Parquet)",
        "📁 Static Windows PE Upload (.exe/.dll)",
    ])

    # ---- TAB 1: REAL EMBER TEST SAMPLE PREDICTIONS ----
    with tab_ds:
        st.info("**Prediction Source:** Real held-out **EMBER 2018 v2 test vectors** (`2,342` exact `float32` features).")
        ui_df = load_ui_samples()
        ctl1, ctl2 = st.columns([1.2, 1.0])
        with ctl1:
            thr = st.slider("Classification Threshold (higher = fewer false positives)", 0.10, 0.95, 0.50, 0.05, key="ember_thr")
        with ctl2:
            filt = st.selectbox(
                "Filter by model outcome bucket",
                ["All", "TP (Caught Malware)", "TN (Cleared Goodware)", "FP (False Alarm)", "FN (Missed Malware)"],
            )
        sub = ui_df if filt == "All" else ui_df[ui_df["outcome"] == filt.split()[0]].reset_index(drop=True)

        if len(sub) == 0:
            st.warning("No samples match this outcome bucket.")
        else:
            idx = st.slider(f"Select test sample ({len(sub):,} available)", 0, len(sub) - 1, 0, key="ember_idx")
            row = sub.iloc[idx]
            X_vec = row[feat_cols].to_numpy(dtype=np.float32).reshape(1, -1)
            prob = float(model.predict_proba(X_vec)[0, 1])
            pred_mal = prob >= thr
            verdict = "Malware" if pred_mal else "Goodware"
            tier, tier_color, tier_cls = classify_risk_tier(prob)
            true_lbl = "Malware (1)" if int(row["Label"]) == 1 else "Goodware (0)"
            sample_id = f"EMBER_TEST_{int(row['test_row_id'])}"

            record_analysis_event(sample_id, "EMBER Test Split", prob, verdict, tier, true_lbl)

            c1, c2 = st.columns([1.0, 1.35])
            with c1:
                st.plotly_chart(plot_risk_gauge(prob, thr), width="stretch")
                if pred_mal:
                    st.markdown(
                        f'<div class="ms-danger-box"><strong>⚠️ VERDICT: MALWARE</strong> &nbsp;<span class="ms-badge {tier_cls}">{tier} Tier</span><br/>Model Probability: <strong>{100*prob:.2f}%</strong> (≥ {100*thr:.0f}% threshold).</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="ms-safe-box"><strong>✅ VERDICT: GOODWARE (LOW STATIC RISK)</strong> &nbsp;<span class="ms-badge {tier_cls}">{tier} Tier</span><br/>Model Probability: <strong>{100*prob:.2f}%</strong> (&lt; {100*thr:.0f}% threshold). Static score is not a guarantee of safety.</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    f"""
                    <div class="ms-card" style="font-size:0.88rem; line-height:1.7;">
                      <strong>Sample ID:</strong> <code>{sample_id}</code><br/>
                      <strong>True Label:</strong> {true_lbl}<br/>
                      <strong>Outcome @ 0.50:</strong> <code>{row['outcome']}</code><br/>
                      <strong>Risk Heuristic:</strong> <span style="color:{tier_color}; font-weight:700;">{tier}</span> (Low &lt;30% · Med 30–60% · High 60–85% · Crit ≥85%)
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with c2:
                with st.spinner("Computing exact SHAP explanation..."):
                    contrib, base = compute_local_shap(X_vec)
                st.plotly_chart(plot_local_shap_bar(contrib, X_vec[0], feat_cols, top_k=12), width="stretch")
                st.caption(f"Exact `TreeExplainer` attribution · Base expected log-odds: `{base:+.4f}`.")

                top_idx = np.argsort(np.abs(contrib))[::-1][:10]
                top_drivers = [
                    {
                        "feature": feat_cols[i],
                        "group": ember_feature_group(feat_cols[i]),
                        "value": round(float(X_vec[0, i]), 5),
                        "shap_impact": round(float(contrib[i]), 5),
                    }
                    for i in top_idx
                ]
                report_dict = {
                    "sample_id": sample_id,
                    "source": "EMBER 2018 v2 untouched test split",
                    "model_name": meta["best_model_name"],
                    "feature_schema": f"{len(feat_cols)} EMBER 2018 v2 features",
                    "threshold": thr,
                    "is_malware": pred_mal,
                    "verdict": verdict,
                    "malware_probability": round(prob, 5),
                    "risk_tier": tier,
                    "true_label": true_lbl,
                    "top_drivers": top_drivers,
                }
                pdf_bytes = build_prediction_pdf(report_dict)
                dl1, dl2 = st.columns(2)
                with dl1:
                    st.download_button(
                        "📄 Export Report (PDF)",
                        data=pdf_bytes,
                        file_name=f"malshield_report_{sample_id}.pdf",
                        mime="application/pdf",
                        width="stretch",
                    )
                with dl2:
                    st.download_button(
                        "⬇️ Export Report (JSON)",
                        data=json.dumps(report_dict, indent=2),
                        file_name=f"malshield_report_{sample_id}.json",
                        mime="application/json",
                        width="stretch",
                    )

            with st.expander("View Interactive SHAP Waterfall Plot (Base → Final Log-Odds)", expanded=True):
                st.plotly_chart(plot_shap_waterfall(contrib, base, X_vec[0], feat_cols, top_k=10), width="stretch")

    # ---- TAB 2: CUSTOM 2,342-FEATURE VECTOR UPLOAD ----
    with tab_vec:
        st.markdown(
            "Upload a **pre-extracted EMBER 2018 v2 feature vector** (`.parquet` or `.csv`, max **10 MB**) "
            "containing the exact **`2,342` required feature columns** (`F1`–`F2381` minus the 39 dropped constant columns)."
        )
        vec_thr = st.slider("Batch Classification Threshold", 0.10, 0.95, 0.50, 0.05, key="vec_thr")
        vec_file = st.file_uploader("Select feature vector file (.parquet or .csv)", type=["parquet", "csv"], accept_multiple_files=False)
        if vec_file is not None:
            try:
                with st.spinner("Validating schema and scoring vectors safely..."):
                    df_valid = validate_ember_vector_bytes(vec_file.getvalue(), vec_file.name, feat_cols)
                    X_in = df_valid.to_numpy(dtype=np.float32)
                    probs = model.predict_proba(X_in)[:, 1]
                tiers = [classify_risk_tier(float(p))[0] for p in probs]
                verdicts = ["Malware" if p >= vec_thr else "Goodware" for p in probs]
                out_df = pd.DataFrame({
                    "row": np.arange(len(probs)),
                    "malware_probability": np.round(probs, 5),
                    "verdict": verdicts,
                    "risk_tier": tiers,
                })
                st.success(f"✅ Validated exact 2,342-feature EMBER schema and scored **{len(probs):,}** row(s)!")
                st.dataframe(out_df.head(50), width="stretch", hide_index=True)

                record_analysis_event(vec_file.name, "Uploaded Vector", float(probs[0]), verdicts[0], tiers[0], "Unknown")

                st.download_button(
                    "⬇️ Download Batch Predictions (CSV)",
                    data=out_df.to_csv(index=False),
                    file_name="malshield_ember_predictions.csv",
                    mime="text/csv",
                )
                if len(probs) == 1:
                    with st.spinner("Computing live SHAP waterfall explanation..."):
                        contrib, base = compute_local_shap(X_in[0:1])
                    st.plotly_chart(plot_shap_waterfall(contrib, base, X_in[0], feat_cols, top_k=10), width="stretch")
                    top_idx = np.argsort(np.abs(contrib))[::-1][:10]
                    pdf_one = build_prediction_pdf({
                        "sample_id": vec_file.name,
                        "source": "Uploaded 2,342-feature EMBER vector",
                        "model_name": meta["best_model_name"],
                        "threshold": vec_thr,
                        "is_malware": bool(probs[0] >= vec_thr),
                        "malware_probability": float(probs[0]),
                        "risk_tier": tiers[0],
                        "true_label": "Unknown",
                        "top_drivers": [
                            {"feature": feat_cols[i], "group": ember_feature_group(feat_cols[i]), "value": float(X_in[0, i]), "shap_impact": float(contrib[i])}
                            for i in top_idx
                        ],
                    })
                    st.download_button("📄 Export Single Prediction (PDF)", data=pdf_one, file_name="malshield_uploaded_report.pdf", mime="application/pdf")
            except ValueError as exc:
                st.error(f"**Input Validation Failed Safely:** {exc}")
            except Exception as exc:
                st.error(f"**Unexpected Read Error:** {exc}")

    # ---- TAB 3: SAFE STATIC WINDOWS PE UPLOAD (EMBER v2 COMPATIBLE) ----
    with tab_exe:
        st.markdown(
            f"""
            <div class="ms-warn-box">
              <strong>Static-Only Analysis · LIEF Version Transparency:</strong><br/>
              Uploaded Windows PE files (<code>.exe</code>, <code>.dll</code>, <code>.sys</code>, <code>.scr</code>, max <strong>{MAX_PE_UPLOAD_BYTES // (1024*1024)} MB</strong>) are parsed <strong>strictly in memory</strong> and are <strong>NEVER executed</strong>.
              Uses the official EMBER v2 layout (2,381 → 2,342 validated features) via <strong>LIEF <code>{LIEF_VERSION}</code></strong> with explicit PE COFF/DLL bitmask normalization to match LIEF 0.9.0 enum names.
              <em>Caveat: historical EMBER 2018 v2 training vectors used legacy LIEF 0.9.0; minor parser differences may occur on heavily packed or malformed binaries.</em>
            </div>
            """,
            unsafe_allow_html=True,
        )
        pe_thr = st.slider("PE Classification Threshold", 0.10, 0.95, 0.50, 0.05, key="pe_thr")
        pe_file = st.file_uploader(
            "Select a Windows PE binary for static EMBER v2 inspection",
            type=["exe", "dll", "sys", "scr"],
            accept_multiple_files=False,
            key="pe_uploader",
        )
        if pe_file is not None:
            raw_bytes = pe_file.getvalue()
            try:
                with st.spinner("Extracting 2,381 EMBER v2 features statically in memory (no execution)..."):
                    extractor = _load_ember_extractor()
                    pe_res = extractor.extract_raw_and_vector(raw_bytes, filename=pe_file.name)
                    X_pe = pe_res["vector_2342"].reshape(1, -1)
                    prob = float(model.predict_proba(X_pe)[0, 1])
                pred_mal = prob >= pe_thr
                verdict = "Malware" if pred_mal else "Goodware"
                tier, tier_color, tier_cls = classify_risk_tier(prob)
                record_analysis_event(pe_file.name, "Static PE Upload", prob, verdict, tier, "Unknown")

                c1, c2 = st.columns([1.0, 1.35])
                with c1:
                    st.plotly_chart(plot_risk_gauge(prob, pe_thr), width="stretch")
                    if pred_mal:
                        st.markdown(
                            f'<div class="ms-danger-box"><strong>⚠️ VERDICT: MALWARE</strong> &nbsp;<span class="ms-badge {tier_cls}">{tier} Tier</span><br/>Model Probability: <strong>{100*prob:.2f}%</strong> (≥ {100*pe_thr:.0f}% threshold). Quarantine and verify in an isolated sandbox.</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div class="ms-safe-box"><strong>✅ VERDICT: GOODWARE (LOW STATIC RISK)</strong> &nbsp;<span class="ms-badge {tier_cls}">{tier} Tier</span><br/>Model Probability: <strong>{100*prob:.2f}%</strong> (&lt; {100*pe_thr:.0f}% threshold). Static ML cannot guarantee a binary is safe.</div>',
                            unsafe_allow_html=True,
                        )
                    st.code(
                        f"File      : {pe_res['filename']}\n"
                        f"Size      : {pe_res['size_bytes']:,} bytes\n"
                        f"Arch/Magic: {pe_res['machine']} / {pe_res['magic']}\n"
                        f"Subsystem : {pe_res['subsystem']}\n"
                        f"Sections  : {pe_res['num_sections']} | Imports: {pe_res['num_imports']} | Exports: {pe_res['num_exports']}\n"
                        f"Signed    : {pe_res['has_signature']} | String Entropy: {pe_res['string_entropy']:.3f}\n"
                        f"LIEF      : {pe_res['lief_version']}\n"
                        f"SHA-256   : {pe_res['sha256']}"
                    )

                with c2:
                    with st.spinner("Computing exact SHAP feature contributions..."):
                        contrib, base = compute_local_shap(X_pe)
                    st.plotly_chart(plot_local_shap_bar(contrib, X_pe[0], feat_cols, top_k=12), width="stretch")
                    st.caption(f"Exact `TreeExplainer` attribution · Base expected log-odds: `{base:+.4f}`.")

                    top_idx = np.argsort(np.abs(contrib))[::-1][:10]
                    report_dict = {
                        "sample_id": pe_file.name,
                        "source": f"Static Windows PE Upload (LIEF {pe_res['lief_version']}, never executed)",
                        "model_name": meta["best_model_name"],
                        "feature_schema": "2,381 EMBER v2 -> 2,342 validated model features",
                        "threshold": pe_thr,
                        "is_malware": pred_mal,
                        "verdict": verdict,
                        "malware_probability": round(prob, 5),
                        "risk_tier": tier,
                        "true_label": "Unknown (Uploaded PE)",
                        "top_drivers": [
                            {
                                "feature": feat_cols[i],
                                "group": ember_feature_group(feat_cols[i]),
                                "value": round(float(X_pe[0, i]), 5),
                                "shap_impact": round(float(contrib[i]), 5),
                            }
                            for i in top_idx
                        ],
                    }
                    dl1, dl2 = st.columns(2)
                    with dl1:
                        st.download_button(
                            "📄 Export PE Report (PDF)",
                            data=build_prediction_pdf(report_dict),
                            file_name=f"malshield_pe_{pe_res['sha256'][:12]}.pdf",
                            mime="application/pdf",
                            width="stretch",
                        )
                    with dl2:
                        st.download_button(
                            "⬇️ Export PE Report (JSON)",
                            data=json.dumps(report_dict, indent=2),
                            file_name=f"malshield_pe_{pe_res['sha256'][:12]}.json",
                            mime="application/json",
                            width="stretch",
                        )

                with st.expander("View Interactive SHAP Waterfall Plot (Base → Final Log-Odds)", expanded=False):
                    st.plotly_chart(plot_shap_waterfall(contrib, base, X_pe[0], feat_cols, top_k=10), width="stretch")

            except EmberExtractionError as exc:
                st.error(f"**Static PE Validation Failed Safely:** {exc}")
            except Exception as exc:
                st.error(f"**Unexpected Static Analysis Error:** {exc}")
