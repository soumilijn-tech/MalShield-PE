"""Page 5 — Data Analysis & Forensic Audit (EMBER 2018 v2)."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui_utils import kpi_card, load_feature_meta, load_prep_report, page_header


def render():
    fmeta = load_feature_meta()
    rep = load_prep_report()

    st.markdown(
        page_header(
            "Independent Read-Only Audit",
            "🧹 Data Analysis & Forensic Preprocessing Audit",
            "Verified directly against Kaggle EMBER 2018 v2 Parquet files: 999,868 raw vectors → 799,859 labeled binaries, 0 NaNs, 0 Infs, 0 cross-split leakage.",
            "ms-badge-green",
        ),
        unsafe_allow_html=True,
    )

    sh = fmeta["shapes"]
    cd = fmeta["class_distribution"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(kpi_card("Raw Total Rows", f"{sh['raw_train'][0]+sh['raw_test'][0]:,}", f"{sh['raw_train'][1]:,} raw cols (incl. Label)", "#64748B"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card("Unlabeled Dropped", f"{cd['raw_train'].get('-1', 0):,}", "Label == -1 (train only)", "#FBBF24"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card("Constant Cols Dropped", f"{len(fmeta['dropped_constant_columns'])}", "Fit strictly on train", "#A78BFA"), unsafe_allow_html=True)
    with c4:
        st.markdown(kpi_card("Clean Labeled Rows", f"{sh['cleaned_dataset'][0]:,}", f"{fmeta['n_selected_features']:,} features · 0 leaks", "#10B981"), unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        fig_raw = go.Figure(data=[
            go.Bar(name="Benign (0)", x=["Raw Train", "Raw Test"], y=[cd["raw_train"]["0"], cd["raw_test"]["0"]], marker_color="#22D3EE"),
            go.Bar(name="Malware (1)", x=["Raw Train", "Raw Test"], y=[cd["raw_train"]["1"], cd["raw_test"]["1"]], marker_color="#F43F5E"),
            go.Bar(name="Unlabeled (-1)", x=["Raw Train", "Raw Test"], y=[cd["raw_train"].get("-1", 0), 0], marker_color="#64748B"),
        ])
        fig_raw.update_layout(barmode="stack", title="Raw Class Distribution", template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827", height=330)
        st.plotly_chart(fig_raw, width="stretch")

    with col2:
        fig_cln = go.Figure(data=[
            go.Bar(name="Benign (0)", x=["Cleaned Train", "Cleaned Test"], y=[cd["cleaned_train"]["0"], cd["cleaned_test"]["0"]], marker_color="#22D3EE"),
            go.Bar(name="Malware (1)", x=["Cleaned Train", "Cleaned Test"], y=[cd["cleaned_train"]["1"], cd["cleaned_test"]["1"]], marker_color="#F43F5E"),
        ])
        fig_cln.update_layout(barmode="stack", title="Cleaned Class Distribution (50.0% / 50.0%)", template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827", height=330)
        st.plotly_chart(fig_cln, width="stretch")

    st.markdown("### Full Preprocessing Audit Table (`preprocessing_report.csv`)")
    st.dataframe(rep, width="stretch", hide_index=True)
    st.download_button(
        "⬇️ Download Preprocessing Summary (CSV)",
        data=rep.to_csv(index=False),
        file_name="ember_preprocessing_report.csv",
        mime="text/csv",
    )

    st.markdown("### Format & Storage Decision")
    st.info(fmeta["storage_format"])

    with st.expander(f"View All {len(fmeta['dropped_constant_columns'])} Dropped Train-Constant Columns"):
        st.code(", ".join(fmeta["dropped_constant_columns"]))
