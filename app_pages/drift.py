"""Page 7 — Concept Drift Monitoring (Clearly Separating Simulated vs. Actual Temporal Results)."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui_utils import (
    EMBER_FIGS_DIR,
    kpi_card,
    load_brazilian_drift,
    load_drift,
    page_header,
)


def render():
    drift = load_drift()
    br_drift = load_brazilian_drift()

    st.markdown(
        page_header(
            "Honest Drift Governance",
            "📉 Concept Drift Monitoring",
            "Clearly separates EMBER 2018 v2 (no timestamps in Parquet → simulated sensitivity demo) from our preserved Brazilian Malware real chronological evaluation (2015–2019).",
            "ms-badge-rose",
        ),
        unsafe_allow_html=True,
    )

    tab_ember, tab_real = st.tabs([
        "🧪 EMBER 2018 v2 (Simulated Sensitivity Demo)",
        "📅 Actual Temporal Evaluation (Brazilian Malware 2015–2019)",
    ])

    # ---- TAB 1: EMBER (SIMULATED ONLY) ----
    with tab_ember:
        st.markdown(
            f"""
            <div class="ms-warn-box">
              <strong>Data Limitation (No Fabricated Drift):</strong><br/>
              {drift['limitation_statement']}
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(kpi_card("Timestamp Columns", str(len(drift["timestamp_columns_found"])), "Verified in raw Parquet", "#FBBF24"), unsafe_allow_html=True)
        with c2:
            st.markdown(kpi_card("Chronological Split", "Preserved", "Official EMBER 2018 v2", "#10B981"), unsafe_allow_html=True)
        with c3:
            st.markdown(kpi_card("Status", "SIMULATED", "Not real temporal drift", "#F43F5E"), unsafe_allow_html=True)

        sim = drift["simulated_sensitivity_demo"]
        st.markdown(f"### ⚠️ {sim['label']}")
        st.caption(
            f"Applies synthetic Gaussian noise (`σ = 0.0` to `2.0`) to top-5 SHAP features "
            f"(`{', '.join(sim['perturbed_features'])}`) on `{sim['sample_size']:,}` test samples."
        )
        res = sim["results"]
        sigs = [d["perturbation_sigma"] for d in res]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sigs, y=[100 * d["roc_auc"] for d in res], mode="lines+markers", name="ROC-AUC (%)", line=dict(color="#22D3EE", width=3)))
        fig.add_trace(go.Scatter(x=sigs, y=[100 * d["recall"] for d in res], mode="lines+markers", name="Recall (%)", line=dict(color="#F43F5E", width=3)))
        fig.add_trace(go.Scatter(x=sigs, y=[100 * d["f1"] for d in res], mode="lines+markers", name="F1-Score (%)", line=dict(color="#A78BFA", width=2.5)))
        fig.update_layout(
            title="SIMULATED Feature-Shift Sensitivity Curve (NOT Real Calendar-Time Drift)",
            xaxis_title="Synthetic Noise Magnitude (σ)", yaxis_title="Score (%)",
            template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827", height=370,
        )
        st.plotly_chart(fig, width="stretch")

        # Drift alert indicators per sigma level
        base_auc = res[0]["roc_auc"]
        rows = []
        for d in res:
            drop_pp = 100 * (base_auc - d["roc_auc"])
            status = "🟢 Stable" if drop_pp < 1.0 else "🟡 Moderate Drop" if drop_pp < 4.0 else "🔴 Severe Drift Alert"
            rows.append({**d, "auc_drop_pp": round(drop_pp, 2), "drift_indicator": status})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # ---- TAB 2: ACTUAL TEMPORAL DRIFT (SECONDARY DATASET, PRESERVED) ----
    with tab_real:
        if not br_drift:
            st.info("Preserved Brazilian Malware drift report not found.")
        else:
            st.info(
                "**REAL TEMPORAL RESULTS — Secondary Dataset:** Computed on the preserved **Brazilian Malware PE32** "
                "dataset (`43,393` unique binaries), completely separate from EMBER 2018 v2. "
                "Model trained strictly on **2013–2014 malware** and evaluated forward in time on unseen **2015–2019 malware**."
            )
            st.markdown(f'<div class="ms-warn-box"><strong>Provenance Caveat:</strong> {br_drift["provenance_note"]}</div>', unsafe_allow_html=True)

            yr = br_drift["yearly_malware_recall"]
            first_r, last_r = yr[0]["recall"], yr[-1]["recall"]
            severe = sum(1 for d in br_drift["feature_drift"] if d["severity"] == "Severe")
            k1, k2, k3 = st.columns(3)
            with k1:
                st.markdown(kpi_card(f"{yr[0]['year']} Recall", f"{100*first_r:.1f}%", f"n={yr[0]['n_malware']:,} unseen", "#10B981"), unsafe_allow_html=True)
            with k2:
                st.markdown(kpi_card(f"{yr[-1]['year']} Recall", f"{100*last_r:.1f}%", f"Real decay: {100*(last_r-first_r):+.1f} pp", "#F43F5E"), unsafe_allow_html=True)
            with k3:
                st.markdown(kpi_card("Severe Feature Shifts", f"{severe} / {len(br_drift['feature_drift'])}", "PSI ≥ 0.25 (2013–14 vs 2016–19)", "#FBBF24"), unsafe_allow_html=True)

            col1, col2 = st.columns(2)
            with col1:
                fig_t = go.Figure(go.Scatter(
                    x=[d["year"] for d in yr], y=[100 * d["recall"] for d in yr],
                    mode="lines+markers+text", text=[f"{100*d['recall']:.1f}%" for d in yr],
                    textposition="top center", line=dict(color="#F43F5E", width=3), marker=dict(size=10, color="#FBBF24"),
                ))
                fig_t.update_layout(
                    title=f"Actual Malware Recall Decay (Anchor Benign FPR={100*br_drift['benign_eval_fpr']:.2f}%)",
                    xaxis_title="Malware FirstSeenDate Year", yaxis_title="Recall (%)",
                    yaxis=dict(range=[60, 105]), template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827", height=360,
                )
                st.plotly_chart(fig_t, width="stretch")

            with col2:
                fd = sorted(br_drift["feature_drift"], key=lambda x: x["psi"])
                cols = ["#F43F5E" if d["psi"] >= 0.25 else "#FBBF24" if d["psi"] >= 0.10 else "#22D3EE" for d in fd]
                fig_psi = go.Figure(go.Bar(x=[d["psi"] for d in fd], y=[d["feature"] for d in fd], orientation="h", marker_color=cols))
                fig_psi.add_vline(x=0.10, line_dash="dash", line_color="#FBBF24")
                fig_psi.add_vline(x=0.25, line_dash="dash", line_color="#F43F5E")
                fig_psi.update_layout(
                    title="Covariate Shift (PSI: 2013–14 vs 2016–19 Malware)",
                    xaxis_title="Population Stability Index (PSI)",
                    template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827", height=360,
                )
                st.plotly_chart(fig_psi, width="stretch")

            st.dataframe(
                pd.DataFrame([
                    {
                        "Feature": d["feature"],
                        "PSI": f"{d['psi']:.4f}",
                        "Severity": d["severity"],
                        "KS Stat": f"{d['ks_stat']:.4f}",
                        "KS p-value": "< 1e-16" if d["ks_pvalue"] < 1e-16 else f"{d['ks_pvalue']:.2e}",
                        "Early Mean": f"{d['early_mean']:.3g}",
                        "Late Mean": f"{d['late_mean']:.3g}",
                    }
                    for d in br_drift["feature_drift"]
                ]),
                width="stretch",
                hide_index=True,
            )
