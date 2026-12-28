"""Page 1 — Home Dashboard (Premium Cybersecurity Executive View)."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui_utils import (
    EMBER_DATA_DIR,
    kpi_card,
    load_comparison_csv_bytes,
    load_feature_meta,
    load_metrics,
    load_ml_quality_audit,
)


def render():
    metrics = load_metrics()
    fmeta = load_feature_meta()
    audit = load_ml_quality_audit()
    best_name = metrics["best_model_name"]
    bm = metrics["test_metrics"][best_name]
    session_hist = st.session_state.get("analysis_history", [])
    specificity = 1.0 - bm["fpr"]

    st.markdown(
        """
        <div class="ms-hero">
          <span class="ms-badge ms-badge-cyan">EMBER 2018 v2</span>
          <span class="ms-badge ms-badge-green">Zero Cross-Split Leakage</span>
          <span class="ms-badge ms-badge-amber">SHAP Explainable AI</span>
          <span class="ms-badge ms-badge-rose">Zero Binary Execution</span>
          <h1>🛡️ MalShield PE</h1>
          <p>Enterprise-style Windows PE Malware Detection &amp; Explainability Console built on <strong>EMBER 2018 v2</strong> (<strong>999,868</strong> raw PE vectors → <strong>799,859</strong> clean labeled binaries, <strong>2,342</strong> selected features), evaluated across ALL <strong>199,939</strong> untouched test samples.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Row 1: Executive KPIs
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(kpi_card("Samples Analyzed", f"{metrics['test_rows']:,}", f"Session runs: {len(session_hist)}", "#22D3EE"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card("Malware Recall", f"{100*bm['recall']:.2f}%", f"{bm['tp']:,} caught · {bm['fn']:,} FN", "#F43F5E"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card("Goodware Clearance", f"{100*specificity:.2f}%", f"FPR: {100*bm['fpr']:.2f}% ({bm['fp']:,} FP)", "#10B981"), unsafe_allow_html=True)
    with c4:
        lat_sub = f"CPU: {audit['inference_latency_ms']['single_sample_median_ms']:.2f} ms/sample" if audit else f"F1: {bm['f1']:.4f}"
        st.markdown(kpi_card("Best ROC-AUC", f"{bm['roc_auc']:.4f}", lat_sub, "#A78BFA"), unsafe_allow_html=True)

    # Row 2: Leaderboard + Detection Distribution Donut
    col_l, col_r = st.columns([1.35, 1.0])
    with col_l:
        st.markdown("### Model Performance Summary (199,939 Untouched Test)")
        rows = []
        for name, m in metrics["test_metrics"].items():
            short_name = name.replace(" (60k sample)", "").replace(" (Full 600k)", " (600k)").replace(" (75k sample)", " (75k)")
            rows.append({
                "Model": f"{short_name} ⭐" if name == best_name else short_name,
                "Acc": f"{m['accuracy']:.3f}",
                "F1": f"{m['f1']:.3f}",
                "AUC": f"{m['roc_auc']:.4f}",
                "FPR": f"{100*m['fpr']:.2f}%",
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        # Quick Export Buttons
        b1, b2 = st.columns(2)
        with b1:
            comp_bytes = load_comparison_csv_bytes()
            if comp_bytes:
                st.download_button("⬇️ Model Comparison CSV", data=comp_bytes, file_name="malshield_model_comparison.csv", mime="text/csv", width="stretch")
        with b2:
            prep_path = EMBER_DATA_DIR / "preprocessing_report.csv"
            if prep_path.exists():
                st.download_button("⬇️ Preprocessing Summary CSV", data=prep_path.read_bytes(), file_name="malshield_preprocessing_report.csv", mime="text/csv", width="stretch")

    with col_r:
        st.markdown("### Detection Outcome Distribution")
        fig_donut = go.Figure(
            go.Pie(
                labels=["TP · Caught Malware", "TN · Cleared Goodware", "FP · False Alarm", "FN · Missed Malware"],
                values=[bm["tp"], bm["tn"], bm["fp"], bm["fn"]],
                hole=0.58,
                marker=dict(colors=["#E11D48", "#059669", "#D97706", "#7C3AED"], line=dict(color="#0B1120", width=2)),
                textinfo="percent",
                textfont=dict(color="#F8FAFC", size=12),
                hovertemplate="%{label}<br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        )
        fig_donut.update_layout(
            template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#0B1120",
            height=295, margin=dict(l=10, r=10, t=12, b=12),
            legend=dict(orientation="h", y=-0.12, font=dict(size=10)),
            annotations=[dict(text=f"{100*bm['accuracy']:.1f}%<br>Acc", x=0.5, y=0.5, font_size=16, font_color="#F8FAFC", showarrow=False)],
        )
        st.plotly_chart(fig_donut, width="stretch")

    # Row 3: Feature Groups + Session Recent Analysis History
    g_col, h_col = st.columns([1.05, 1.25])
    with g_col:
        st.markdown("### Top SHAP Feature Groups")
        groups = metrics["shap_summary"]["group_importance"][::-1]
        fig_g = go.Figure(go.Bar(x=[d["total_mean_abs_shap"] for d in groups], y=[d["group"] for d in groups], orientation="h", marker_color="#22D3EE"))
        fig_g.update_layout(
            xaxis_title="Cumulative Mean |SHAP|",
            template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827",
            height=280, margin=dict(l=10, r=15, t=12, b=35),
        )
        st.plotly_chart(fig_g, width="stretch")

    with h_col:
        st.markdown("### Recent Analysis History (Current Session)")
        if session_hist:
            st.dataframe(pd.DataFrame(session_hist[:8]), width="stretch", hide_index=True)
        else:
            st.markdown(
                """
                <div class="ms-card" style="height:260px; display:flex; flex-direction:column; justify-content:center; align-items:center; text-align:center; color:#94A3B8;">
                  <div style="font-size:1.6rem; margin-bottom:0.4rem;">🛰️</div>
                  <div style="font-weight:700; color:#E2E8F0;">No interactive analyses yet in this session</div>
                  <div style="font-size:0.86rem; margin-top:0.25rem;">Open <strong>Malware Detection</strong> in the sidebar to inspect test binaries or upload a 2,342-feature vector — every run appears here live.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
