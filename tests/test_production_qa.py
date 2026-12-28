"""Final QA tests for PDF report export, risk tiers, waterfall SHAP, and ML quality audit."""

import json
import pathlib
import numpy as np
import pandas as pd

from app_pages.ui_utils import classify_risk_tier, ember_feature_group, plot_shap_waterfall
from src.report_generator import build_prediction_pdf

ROOT = pathlib.Path(__file__).resolve().parent.parent
EMBER_REPORTS = ROOT / "reports" / "ember_2018_v2"


def test_risk_tier_classification():
    assert classify_risk_tier(0.05)[0] == "Low"
    assert classify_risk_tier(0.45)[0] == "Medium"
    assert classify_risk_tier(0.75)[0] == "High"
    assert classify_risk_tier(0.95)[0] == "Critical"


def test_pdf_prediction_report_generation():
    pdf_bytes = build_prediction_pdf({
        "sample_id": "EMBER_TEST_42",
        "source": "EMBER 2018 v2 test split",
        "model_name": "Tuned LightGBM (75k sample)",
        "threshold": 0.5,
        "is_malware": True,
        "malware_probability": 0.9421,
        "risk_tier": "Critical",
        "true_label": "Malware (1)",
        "top_drivers": [
            {"feature": "F2360", "group": ember_feature_group("F2360"), "value": 12.0, "shap_impact": 0.65},
            {"feature": "F692", "group": ember_feature_group("F692"), "value": 0.0, "shap_impact": -0.22},
        ],
    })
    assert isinstance(pdf_bytes, (bytes, bytearray))
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1200


def test_waterfall_shap_figure_builds():
    contrib = np.linspace(-0.5, 0.8, 20)
    vals = np.arange(20, dtype=np.float32)
    fnames = [f"F{i+1}" for i in range(20)]
    fig = plot_shap_waterfall(contrib, -0.1, vals, fnames, top_k=8)
    assert len(fig.data) == 1
    assert fig.data[0].type == "waterfall"


def test_ml_quality_audit_and_csv_export():
    audit_path = EMBER_REPORTS / "ml_quality_audit.json"
    comp_csv = EMBER_REPORTS / "model_comparison_export.csv"
    assert audit_path.exists()
    assert comp_csv.exists()

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["test_rows"] == 199939
    assert audit["overall_metrics"]["auc_diff_vs_saved_metrics"] < 1e-4
    assert "Goodware (0)" in audit["class_wise_report"]
    assert "Malware (1)" in audit["class_wise_report"]
    assert len(audit["low_fpr_operating_points"]) >= 5
    assert "near_duplicates_rounded_2dec" in audit

    df_comp = pd.read_csv(comp_csv)
    assert len(df_comp) == 5
    assert "roc_auc" in df_comp.columns
