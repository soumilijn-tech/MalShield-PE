"""Automated tests for EMBER 2018 v2 model, preprocessing schema, SHAP, and drift artifacts."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap

ROOT = Path(__file__).resolve().parent.parent
EMBER_MODELS = ROOT / "models" / "ember_2018_v2"
EMBER_REPORTS = ROOT / "reports" / "ember_2018_v2"
EMBER_DATA = ROOT / "data" / "processed" / "ember_2018_v2"


def test_ember_schema_and_preprocessing_metadata():
    meta = json.loads((EMBER_MODELS / "model_metadata.json").read_text(encoding="utf-8"))
    fmeta = json.loads((EMBER_DATA / "feature_columns.json").read_text(encoding="utf-8"))
    assert meta["n_features"] == 2342
    assert meta["feature_columns"] == fmeta["feature_columns"]
    assert isinstance(meta["exe_upload_compatible"], bool)
    # Zero target/label columns inside feature list
    assert "Label" not in meta["feature_columns"]
    assert "split" not in meta["feature_columns"]
    # Parquet files match exact column order
    assert pq.ParquetFile(EMBER_DATA / "X_train.parquet").schema_arrow.names == meta["feature_columns"]
    assert pq.ParquetFile(EMBER_DATA / "X_test.parquet").schema_arrow.names == meta["feature_columns"]


def test_ember_saved_model_loads_and_predicts():
    meta = json.loads((EMBER_MODELS / "model_metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(EMBER_MODELS / "best_model.joblib")
    ui_df = pd.read_parquet(EMBER_DATA / "ui_samples.parquet")

    X_s = ui_df[meta["feature_columns"]].head(20).to_numpy(dtype=np.float32)
    assert np.isfinite(X_s).all()
    probs = model.predict_proba(X_s)[:, 1]
    assert probs.shape == (20,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_ember_sgd_pipeline_loads_and_predicts():
    meta = json.loads((EMBER_MODELS / "model_metadata.json").read_text(encoding="utf-8"))
    sgd_pack = joblib.load(EMBER_MODELS / "sgd_pipeline.joblib")
    ui_df = pd.read_parquet(EMBER_DATA / "ui_samples.parquet")
    X_s = ui_df[meta["feature_columns"]].head(10).to_numpy(dtype=np.float32)
    Xt = np.sign(X_s) * np.log1p(np.abs(X_s))
    Xs = sgd_pack["scaler"].transform(Xt)
    probs = sgd_pack["model"].predict_proba(Xs)[:, 1]
    assert probs.shape == (10,)
    assert np.all(np.isfinite(probs))


def test_ember_metrics_shap_and_drift_honesty():
    metrics = json.loads((EMBER_REPORTS / "metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["test_metrics"]) >= 4
    bm = metrics["test_metrics"][metrics["best_model_name"]]
    assert 0.85 < bm["roc_auc"] <= 1.0
    assert 0.0 <= bm["fpr"] <= 1.0
    assert len(metrics["shap_summary"]["top_features"]) >= 10

    drift = json.loads((EMBER_REPORTS / "concept_drift.json").read_text(encoding="utf-8"))
    assert drift["has_real_timestamps"] is False
    assert "SIMULATED" in drift["simulated_sensitivity_demo"]["label"]


def test_ember_live_shap_runs():
    meta = json.loads((EMBER_MODELS / "model_metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(EMBER_MODELS / "best_model.joblib")
    ui_df = pd.read_parquet(EMBER_DATA / "ui_samples.parquet")
    X_one = ui_df[meta["feature_columns"]].head(1).to_numpy(dtype=np.float32)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_one)
    arr = np.asarray(sv[1])[0] if isinstance(sv, list) else (np.asarray(sv)[0, :, 1] if np.asarray(sv).ndim == 3 else np.asarray(sv)[0])
    assert arr.shape == (2342,)
    assert np.all(np.isfinite(arr))
