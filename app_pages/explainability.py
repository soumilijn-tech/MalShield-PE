"""Page 4 — Advanced SHAP Explainability (Global, Groups, Official Meanings & Waterfall)."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui_utils import (
    EMBER_FIGS_DIR,
    EMBER_GROUP_DESCRIPTIONS,
    compute_local_shap,
    load_metadata,
    load_metrics,
    load_model,
    load_ui_samples,
    page_header,
    plot_local_shap_bar,
    plot_shap_waterfall,
)


def render():
    metrics = load_metrics()
    meta = load_metadata()
    model = load_model()
    feat_cols = meta["feature_columns"]
    shap_sum = metrics["shap_summary"]

    st.markdown(
        page_header(
            "TreeExplainer · Exact Attributions",
            "🧠 Advanced SHAP Explainability",
            f"Global importance, EMBER v2 feature-group definitions (Anderson & Roth, 2018), interactive SHAP waterfall plots, and local explanations for {metrics['best_model_name']}.",
            "ms-badge-cyan",
        ),
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.1, 1.0])
    top15 = shap_sum["top_features"][:15]
    with col1:
        names = [f"{d['feature']} ({d['group']})" for d in top15][::-1]
        vals = [d["mean_abs_shap"] for d in top15][::-1]
        fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color="#22D3EE"))
        fig.update_layout(
            title="Top 15 Global SHAP Features (Mean |SHAP Value|)",
            xaxis_title="Mean |SHAP Value| (Impact on Malware Log-Odds)",
            template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827", height=470,
            margin=dict(l=10, r=20, t=50, b=40),
        )
        st.plotly_chart(fig, width="stretch")

    with col2:
        p_bee = EMBER_FIGS_DIR / "05_shap_beeswarm.png"
        if p_bee.exists():
            st.image(str(p_bee), caption="SHAP Beeswarm Summary — pink = high value, blue = low value.")

    st.markdown("### Top 10 Malware Indicators & Official EMBER Group Meanings")
    st.caption("Individual `F1`–`F2381` indices are hashed LIEF vectors; explanations describe the **official EMBER feature group** strictly without inventing per-hash names.")
    st.dataframe(
        pd.DataFrame([
            {
                "Rank": i,
                "Feature": d["feature"],
                "EMBER Group": d["group"],
                "Mean |SHAP|": d["mean_abs_shap"],
                "Group Description": EMBER_GROUP_DESCRIPTIONS.get(d["group"], "EMBER static PE feature."),
            }
            for i, d in enumerate(shap_sum["top_features"][:10], 1)
        ]),
        width="stretch",
        hide_index=True,
    )

    p_grp = EMBER_FIGS_DIR / "06_shap_feature_groups.png"
    if p_grp.exists():
        st.image(str(p_grp), caption="Cumulative SHAP contribution by official EMBER 2018 v2 feature group.", width="stretch")

    st.markdown("### Interactive Individual Prediction Explanation (Waterfall + Bar)")
    ui_df = load_ui_samples()
    outcome = st.selectbox("Select test outcome category", ["TP", "TN", "FP", "FN"], index=0)
    sub = ui_df[ui_df["outcome"] == outcome].reset_index(drop=True)
    if len(sub) > 0:
        idx = st.slider(f"Sample index ({len(sub)} available)", 0, len(sub) - 1, 0, key="ember_shap_idx")
        row = sub.iloc[idx]
        X_vec = row[feat_cols].to_numpy(dtype=np.float32).reshape(1, -1)
        prob = float(model.predict_proba(X_vec)[0, 1])
        st.write(f"**Test Row ID:** `{int(row['test_row_id']):,}` | **True Label:** `{'Malware' if row['Label']==1 else 'Goodware'}` | **Predicted Prob:** `{100*prob:.2f}%`")
        with st.spinner("Computing exact SHAP attributions..."):
            contrib, base = compute_local_shap(X_vec)
        st.plotly_chart(plot_shap_waterfall(contrib, base, X_vec[0], feat_cols, top_k=10), width="stretch")
        st.plotly_chart(plot_local_shap_bar(contrib, X_vec[0], feat_cols, top_k=12), width="stretch")
        st.caption(f"Base expected log-odds: `{base:+.4f}` · Red pushes toward Malware (1); Cyan pushes toward Goodware (0).")
