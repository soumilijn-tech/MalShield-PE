"""Shared artifact loaders, styling, EMBER feature metadata & SHAP helpers for MalShield PE."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMBER_MODELS_DIR = PROJECT_ROOT / "models" / "ember_2018_v2"
EMBER_REPORTS_DIR = PROJECT_ROOT / "reports" / "ember_2018_v2"
EMBER_FIGS_DIR = PROJECT_ROOT / "reports" / "figures" / "ember_2018_v2"
EMBER_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "ember_2018_v2"

CUSTOM_CSS = """
<style>
  .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1300px; }
  .ms-hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E1B4B 55%, #0C4A6E 100%);
    border: 1px solid rgba(34, 211, 238, 0.28);
    border-radius: 16px;
    padding: 1.8rem 2rem;
    margin-bottom: 1.35rem;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.4);
  }
  .ms-hero h1 { margin: 0 0 0.4rem 0; font-size: 2.1rem; color: #F8FAFC; letter-spacing: -0.02em; }
  .ms-hero p { margin: 0; color: #CBD5E1; font-size: 1.0rem; line-height: 1.55; }
  .ms-badge {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-right: 0.4rem;
    margin-bottom: 0.5rem;
  }
  .ms-badge-cyan { background: rgba(34, 211, 238, 0.14); color: #22D3EE; border: 1px solid rgba(34, 211, 238, 0.35); }
  .ms-badge-rose { background: rgba(244, 63, 94, 0.14); color: #FB7185; border: 1px solid rgba(244, 63, 94, 0.35); }
  .ms-badge-amber { background: rgba(251, 191, 36, 0.14); color: #FBBF24; border: 1px solid rgba(251, 191, 36, 0.35); }
  .ms-badge-green { background: rgba(16, 185, 129, 0.14); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.35); }
  .ms-card {
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 12px;
    padding: 1.05rem 1.25rem;
    margin-bottom: 0.9rem;
  }
  .ms-kpi-label { font-size: 0.75rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.05em; }
  .ms-kpi-val { font-size: 1.8rem; font-weight: 800; color: #F8FAFC; margin: 0.15rem 0; }
  .ms-kpi-sub { font-size: 0.8rem; color: #64748B; }
  .ms-warn-box {
    background: rgba(251, 191, 36, 0.08);
    border-left: 4px solid #FBBF24;
    padding: 0.85rem 1.1rem;
    border-radius: 0 10px 10px 0;
    color: #FDE68A;
    font-size: 0.9rem;
    margin: 0.8rem 0;
  }
  .ms-danger-box {
    background: rgba(244, 63, 94, 0.10);
    border-left: 4px solid #F43F5E;
    padding: 0.9rem 1.1rem;
    border-radius: 0 10px 10px 0;
    color: #FECDD3;
    font-size: 0.92rem;
    margin: 0.8rem 0;
  }
  .ms-safe-box {
    background: rgba(16, 185, 129, 0.09);
    border-left: 4px solid #10B981;
    padding: 0.9rem 1.1rem;
    border-radius: 0 10px 10px 0;
    color: #A7F3D0;
    font-size: 0.92rem;
    margin: 0.8rem 0;
  }
  div[data-testid="stSidebar"] { background: #0F172A; border-right: 1px solid #1E293B; }
</style>
"""


def ember_feature_group(col_name: str) -> str:
    if not col_name.startswith("F"):
        return "Other"
    try:
        idx = int(col_name[1:]) - 1
    except ValueError:
        return "Other"
    if 0 <= idx <= 255:
        return "Byte Histogram"
    if 256 <= idx <= 511:
        return "Byte-Entropy Histogram"
    if 512 <= idx <= 615:
        return "String Features"
    if 616 <= idx <= 625:
        return "General File Info"
    if 626 <= idx <= 687:
        return "Header File Info"
    if 688 <= idx <= 942:
        return "Section Info"
    if 943 <= idx <= 2222:
        return "Imports Info"
    if 2223 <= idx <= 2350:
        return "Exports Info"
    if 2351 <= idx <= 2380:
        return "Data Directories"
    return "Other"


# Official EMBER 2018 v2 group descriptions (Anderson & Roth, 2018) — no invented per-index names!
EMBER_GROUP_DESCRIPTIONS = {
    "Byte Histogram": "Normalized frequency distribution of raw byte values (0x00–0xFF) across the PE binary. Packing/encryption shifts byte uniformity.",
    "Byte-Entropy Histogram": "Joint 2D histogram of byte values and local sliding-window entropy. High-entropy clusters commonly indicate compression or obfuscation.",
    "String Features": "Counts, average lengths, character histogram, and regex indicators (URLs, paths, registry keys) from printable strings.",
    "General File Info": "High-level structural metrics: file size, virtual size, debug/relocation/signature/TLS flags, and symbol counts.",
    "Header File Info": "COFF and Optional Header fields (machine, subsystem, characteristics, timestamps, linker/OS versions).",
    "Section Info": "Aggregated & hashed properties of PE sections (sizes, entropy, read/write/execute permissions, entry section).",
    "Imports Info": "Hashed DLL library and imported Win32 API function counts (captures capability patterns without storing raw names).",
    "Exports Info": "Hashed count and names of exported functions declared by the binary.",
    "Data Directories": "Sizes and virtual addresses of the 15 PE Data Directories (imports, exports, resources, security, debug, relocations, etc.).",
}


def classify_risk_tier(prob: float) -> tuple[str, str, str]:
    """Map model probability score to a heuristic SOC triage tier (label, hex color, badge CSS class).

    IMPORTANT: This is a triage bucketing heuristic, NOT a guaranteed real-world compromise probability.
    """
    if prob >= 0.85:
        return "Critical", "#F43F5E", "ms-badge-rose"
    if prob >= 0.60:
        return "High", "#F97316", "ms-badge-rose"
    if prob >= 0.30:
        return "Medium", "#FBBF24", "ms-badge-amber"
    return "Low", "#10B981", "ms-badge-green"


def record_analysis_event(sample_id: str, source: str, prob: float, verdict: str, tier: str, true_label: str = "Unknown"):
    """Append a real prediction event to session history (capped at latest 50 entries)."""
    from datetime import datetime
    if "analysis_history" not in st.session_state:
        st.session_state["analysis_history"] = []
    entry = {
        "Timestamp": datetime.now().strftime("%H:%M:%S"),
        "Sample": sample_id,
        "Source": source,
        "Probability": f"{100*prob:.2f}%",
        "Verdict": verdict,
        "Risk Tier": tier,
        "True Label": true_label,
    }
    hist = st.session_state["analysis_history"]
    # Avoid duplicate consecutive entry on rerun of same sample/verdict/prob
    if hist and hist[0]["Sample"] == entry["Sample"] and hist[0]["Probability"] == entry["Probability"] and hist[0]["Verdict"] == entry["Verdict"]:
        return
    hist.insert(0, entry)
    del hist[50:]


def plot_shap_waterfall(contrib: np.ndarray, base_value: float, row_vals: np.ndarray, feature_names: list[str], top_k: int = 10) -> go.Figure:
    """Interactive Plotly SHAP waterfall chart (Base -> Top-K contributions -> Final Log-Odds)."""
    ord_idx = np.argsort(np.abs(contrib))[::-1][:top_k]
    other_sum = float(np.sum(contrib) - np.sum(contrib[ord_idx]))
    final_val = float(base_value + np.sum(contrib))

    labels = ["Base Value"] + [f"{feature_names[i]} ({ember_feature_group(feature_names[i])[:9]})" for i in ord_idx] + [f"Other ({len(contrib)-top_k} feats)", "Final Log-Odds"]
    measures = ["absolute"] + ["relative"] * top_k + ["relative", "total"]
    y_vals = [base_value] + [float(contrib[i]) for i in ord_idx] + [other_sum, final_val]
    texts = [f"{base_value:+.2f}"] + [f"{contrib[i]:+.2f}" for i in ord_idx] + [f"{other_sum:+.2f}", f"{final_val:+.2f}"]

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=y_vals,
            text=texts,
            textposition="outside",
            increasing={"marker": {"color": "#F43F5E"}},
            decreasing={"marker": {"color": "#22D3EE"}},
            totals={"marker": {"color": "#A78BFA"}},
            connector={"line": {"color": "#475569", "width": 1}},
        )
    )
    fig.update_layout(
        title=dict(text="SHAP Waterfall — Base to Final Malware Log-Odds", font=dict(size=13.5, color="#F8FAFC")),
        yaxis_title="Log-Odds",
        xaxis_tickangle=-28,
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#111827",
        height=410,
        margin=dict(l=20, r=25, t=50, b=85),
    )
    return fig


@st.cache_data
def load_ml_quality_audit() -> dict | None:
    p = EMBER_REPORTS_DIR / "ml_quality_audit.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def load_brazilian_drift() -> dict | None:
    p = PROJECT_ROOT / "reports" / "concept_drift.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def load_comparison_csv_bytes() -> bytes | None:
    p = EMBER_REPORTS_DIR / "model_comparison_export.csv"
    return p.read_bytes() if p.exists() else None


def kpi_card(label: str, value: str, sub: str = "", accent: str = "#22D3EE") -> str:
    return (
        f'<div class="ms-card" style="border-top: 3px solid {accent}; min-height: 118px; display:flex; flex-direction:column; justify-content:space-between;">'
        f'<div class="ms-kpi-label">{label}</div>'
        f'<div class="ms-kpi-val">{value}</div>'
        f'<div class="ms-kpi-sub">{sub}</div>'
        f"</div>"
    )


@st.cache_resource
def load_model():
    return joblib.load(EMBER_MODELS_DIR / "best_model.joblib")


@st.cache_resource
def load_explainer():
    return shap.TreeExplainer(load_model())


@st.cache_data
def load_metadata() -> dict:
    return json.loads((EMBER_MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))


@st.cache_data
def load_metrics() -> dict:
    return json.loads((EMBER_REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))


@st.cache_data
def load_feature_meta() -> dict:
    return json.loads((EMBER_DATA_DIR / "feature_columns.json").read_text(encoding="utf-8"))


@st.cache_data
def load_prep_report() -> pd.DataFrame:
    return pd.read_csv(EMBER_DATA_DIR / "preprocessing_report.csv")


@st.cache_data
def load_drift() -> dict:
    return json.loads((EMBER_REPORTS_DIR / "concept_drift.json").read_text(encoding="utf-8"))


@st.cache_data
def load_ui_samples() -> pd.DataFrame:
    return pd.read_parquet(EMBER_DATA_DIR / "ui_samples.parquet")


def page_header(badge: str, title: str, subtitle: str, badge_class: str = "ms-badge-cyan") -> str:
    return (
        '<div style="background:linear-gradient(120deg,#0F172A 0%,#172554 100%);'
        'border:1px solid rgba(34,211,238,0.22);border-radius:14px;'
        'padding:1.15rem 1.45rem;margin-bottom:1.15rem;">'
        f'<span class="ms-badge {badge_class}">{badge}</span>'
        f'<h2 style="margin:0.15rem 0 0.25rem 0;color:#F8FAFC;font-size:1.55rem;">{title}</h2>'
        f'<p style="margin:0;color:#CBD5E1;font-size:0.93rem;">{subtitle}</p>'
        '</div>'
    )


def compute_local_shap(X_row: np.ndarray) -> tuple[np.ndarray, float]:
    explainer = load_explainer()
    arr = np.asarray(X_row, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sv = explainer.shap_values(arr)
    ev = explainer.expected_value
    if isinstance(sv, list):
        contrib = np.asarray(sv[1])[0]
        base = float(ev[1]) if isinstance(ev, (list, np.ndarray)) else float(ev)
    elif np.asarray(sv).ndim == 3:
        contrib = np.asarray(sv)[0, :, 1]
        base = float(ev[1]) if isinstance(ev, (list, np.ndarray)) and len(ev) > 1 else float(np.ravel(ev)[0])
    else:
        contrib = np.asarray(sv)[0]
        base = float(np.ravel(ev)[0])
    return contrib, base


def plot_local_shap_bar(contrib: np.ndarray, row_vals: np.ndarray, feature_names: list[str], top_k: int = 12) -> go.Figure:
    idx = np.argsort(np.abs(contrib))[::-1][:top_k][::-1]
    names = [f"{feature_names[i]} ({ember_feature_group(feature_names[i])[:11]}) = {row_vals[i]:.3g}" for i in idx]
    vals = [float(contrib[i]) for i in idx]
    colors = ["#F43F5E" if v > 0 else "#22D3EE" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals, y=names, orientation="h", marker_color=colors,
            hovertemplate="%{y}<br>SHAP Impact: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#94A3B8", line_width=1.2)
    fig.update_layout(
        title=dict(text="Local SHAP Impact (Red: Malware · Cyan: Benign)", font=dict(size=13.5, color="#F8FAFC")),
        xaxis_title="SHAP Value (Impact on Malware Log-Odds)",
        template="plotly_dark", paper_bgcolor="#0B1120", plot_bgcolor="#111827",
        height=420, margin=dict(l=12, r=28, t=48, b=40),
    )
    return fig


def plot_risk_gauge(prob: float, threshold: float = 0.5) -> go.Figure:
    pct = prob * 100.0
    bar_color = "#F43F5E" if prob >= threshold else "#FBBF24" if prob >= 0.30 else "#10B981"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            domain={"x": [0.06, 0.94], "y": [0.0, 1.0]},
            number={"suffix": "%", "font": {"size": 34, "color": "#F8FAFC"}},
            title={"text": "Predicted Malware Probability", "font": {"size": 14, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8", "tickfont": {"size": 11}},
                "bar": {"color": bar_color},
                "bgcolor": "#111827",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, 30], "color": "rgba(16, 185, 129, 0.16)"},
                    {"range": [30, threshold * 100], "color": "rgba(251, 191, 36, 0.16)"},
                    {"range": [threshold * 100, 100], "color": "rgba(244, 63, 94, 0.18)"},
                ],
                "threshold": {"line": {"color": "#F8FAFC", "width": 3}, "thickness": 0.78, "value": threshold * 100},
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="#0B1120", font={"color": "#E2E8F0"},
        height=275, margin=dict(l=38, r=42, t=44, b=16),
    )
    return fig
