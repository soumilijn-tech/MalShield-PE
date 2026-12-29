"""Page 4 — SHAP Explainability (Simple Global & Local Explanations)."""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui_utils import (
    EMBER_GROUP_DESCRIPTIONS,
    EMBER_MODELS_DIR,
    compute_local_shap,
    load_metadata,
    load_ui_samples,
    plot_local_shap_bar,
)


@st.cache_data
def _load_shap_global() -> dict:
    return json.loads((EMBER_MODELS_DIR / "shap_global.json").read_text(encoding="utf-8"))


def render():
    st.title("SHAP Explainability")
    st.markdown(
        "**SHAP** (*SHapley Additive exPlanations*) shows which static PE features pushed the **LightGBM** model "
        "toward predicting **Malware** (positive SHAP) or **Benign** (negative SHAP)."
    )
    st.markdown("---")

    shap_global = _load_shap_global()
    top_feats = shap_global["top_features"][:15]
    groups = shap_global["group_importance"]

    st.subheader(f"Global Feature Importance ({shap_global['samples_explained']:,} test samples)")
    col_l, col_r = st.columns(2)

    with col_l:
        tf_rev = top_feats[::-1]
        fig_top = go.Figure(
            go.Bar(
                x=[r["mean_abs_shap"] for r in tf_rev],
                y=[f"{r['feature']} ({r['group']})" for r in tf_rev],
                orientation="h",
                marker_color="#22D3EE",
                text=[f"{r['mean_abs_shap']:.3f}" for r in tf_rev],
                textposition="outside",
            )
        )
        fig_top.update_layout(
            title="Top 15 Individual Features (Mean |SHAP|)",
            xaxis_title="Mean |SHAP| (log-odds impact)",
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            height=420,
            margin=dict(l=15, r=35, t=45, b=40),
        )
        st.plotly_chart(fig_top, width="stretch")

    with col_r:
        g_rev = groups[::-1]
        fig_grp = go.Figure(
            go.Bar(
                x=[r["total_mean_abs_shap"] for r in g_rev],
                y=[r["group"] for r in g_rev],
                orientation="h",
                marker_color="#818CF8",
                text=[f"{r['total_mean_abs_shap']:.2f}" for r in g_rev],
                textposition="outside",
            )
        )
        fig_grp.update_layout(
            title="Importance by EMBER v2 Feature Group",
            xaxis_title="Summed Mean |SHAP|",
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            height=420,
            margin=dict(l=15, r=35, t=45, b=40),
        )
        st.plotly_chart(fig_grp, width="stretch")

    st.caption(
        "Key insight: No single feature dominates. Predictions combine byte patterns, printable strings, "
        "data directories, entropy, imports, PE header fields, and section properties."
    )

    with st.expander("What do the EMBER v2 feature groups represent?"):
        desc_rows = [
            {"Feature Group": g, "Description": d}
            for g, d in EMBER_GROUP_DESCRIPTIONS.items()
        ]
        st.dataframe(pd.DataFrame(desc_rows), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Single Prediction Explanation (Live TreeSHAP)")
    st.write("Select a real test sample below to inspect the top features behind its prediction.")

    meta = load_metadata()
    feat_cols = meta["feature_columns"]
    ui_df = load_ui_samples()

    filter_choice = st.radio(
        "Sample Type",
        ["Malware Sample", "Benign Sample"],
        horizontal=True,
    )
    target_val = 1 if filter_choice == "Malware Sample" else 0
    sub = ui_df[ui_df["Label"] == target_val].reset_index(drop=True)

    sample_idx = st.selectbox(
        "Select sample row",
        options=list(range(min(25, len(sub)))),
        format_func=lambda i: (
            f"Test Row #{int(sub.loc[i, 'test_row_id'])} · "
            f"Actual: {'Malware' if sub.loc[i, 'Label'] == 1 else 'Benign'} · "
            f"Predicted Prob: {100*float(sub.loc[i, 'pred_prob']):.2f}%"
        ),
    )

    row_df = sub.iloc[sample_idx]
    X_row = row_df[feat_cols].to_numpy(dtype=np.float32)
    prob = float(row_df["pred_prob"])
    verdict = "Malware" if prob >= 0.50 else "Benign"

    with st.spinner("Computing SHAP explanation for this sample..."):
        contrib, base_val = compute_local_shap(X_row)

    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", verdict)
    c2.metric("Malware Probability", f"{100*prob:.2f}%")
    c3.metric("Base Value (Log-Odds)", f"{base_val:+.3f}")

    st.plotly_chart(plot_local_shap_bar(contrib, X_row, feat_cols, top_k=10), width="stretch")
    st.caption("Red bars push the prediction toward **Malware**; cyan/blue bars push it toward **Benign**.")
