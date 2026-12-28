"""Integration tests for saved model artifacts, metrics, SHAP, and drift outputs."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent.parent


def test_saved_model_and_metadata_integrity():
    meta = json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    ui_df = pd.read_parquet(ROOT / "data" / "processed" / "ui_samples.parquet")

    fcols = meta["feature_names"]
    X_sample = ui_df[fcols].head(10).to_numpy(dtype=np.float64)
    probs = model.predict_proba(X_sample)[:, 1]
    assert probs.shape == (10,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    # Ensure no leakage columns snuck into model features
    for forbidden in ["FirstSeenDate", "TimeDateStamp", "SHA1", "Label", "Identify"]:
        assert forbidden not in fcols, f"Leakage column {forbidden} found in features!"


def test_metrics_and_drift_reports_present():
    m = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert len(m["test_metrics"]) == 4
    bm = m["test_metrics"][m["best_model_name"]]
    assert 0.5 < bm["roc_auc"] <= 1.0
    assert 0.0 <= bm["fpr"] <= 1.0
    assert len(m["shap_summary"]["top_features"]) >= 10
    assert len(m["concept_drift"]["yearly_malware_recall"]) >= 3
    assert len(m["concept_drift"]["feature_drift"]) >= 5


def test_shap_explainer_runs_live():
    meta = json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    ui_df = pd.read_parquet(ROOT / "data" / "processed" / "ui_samples.parquet")
    X_one = ui_df[meta["feature_names"]].head(1).to_numpy(dtype=np.float64)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_one)
    if isinstance(sv, list):
        arr = np.asarray(sv[1])[0]
    elif np.asarray(sv).ndim == 3:
        arr = np.asarray(sv)[0, :, 1]
    else:
        arr = np.asarray(sv)[0]
    assert arr.shape == (len(meta["feature_names"]),)
    assert np.all(np.isfinite(arr))
