"""Tests verifying all requested raw/processed dataset exports and ZIP archives."""

import hashlib
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"


def test_raw_files_and_original_copy_match():
    orig = RAW_DIR / "original_dataset.csv"
    mal = RAW_DIR / "brazilian-malware.csv"
    good = RAW_DIR / "goodware.csv"
    assert orig.exists() and mal.exists() and good.exists()
    assert orig.stat().st_size == mal.stat().st_size == 160874753
    assert good.stat().st_size == 59123442
    h1 = hashlib.sha256(orig.read_bytes()).hexdigest()
    h2 = hashlib.sha256(mal.read_bytes()).hexdigest()
    assert h1 == h2


def test_all_processed_exports_exist_and_load_cleanly():
    req = [
        "cleaned_dataset.csv",
        "X_train.csv",
        "X_test.csv",
        "y_train.csv",
        "y_test.csv",
        "feature_columns.json",
        "preprocessing_report.csv",
    ]
    for name in req:
        assert (PROC_DIR / name).exists(), f"Missing {name}"

    meta = json.loads((PROC_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    model_meta = json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["feature_columns"] == model_meta["feature_names"]

    X_tr = pd.read_csv(PROC_DIR / "X_train.csv")
    X_te = pd.read_csv(PROC_DIR / "X_test.csv")
    y_tr = pd.read_csv(PROC_DIR / "y_train.csv")
    y_te = pd.read_csv(PROC_DIR / "y_test.csv")

    assert list(X_tr.columns) == list(X_te.columns) == meta["feature_columns"]
    assert len(X_tr) == len(y_tr)
    assert len(X_te) == len(y_te)
    assert X_tr.isna().sum().sum() == 0 and X_te.isna().sum().sum() == 0
    assert np.isfinite(X_tr.to_numpy()).all() and np.isfinite(X_te.to_numpy()).all()
    assert set(y_tr["Label"].unique()) == {0, 1}
    assert set(y_te["Label"].unique()) == {0, 1}

    # Verify compatibility with trained LightGBM model
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    probs = model.predict_proba(X_te.to_numpy(dtype=np.float64))[:, 1]
    assert roc_auc_score(y_te["Label"], probs) > 0.99


def test_zip_archives_valid_and_complete():
    raw_zip = ROOT / "MalShield_Raw_Dataset.zip"
    proc_zip = ROOT / "MalShield_Processed_Dataset.zip"
    assert raw_zip.exists() and proc_zip.exists()

    with zipfile.ZipFile(raw_zip, "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        assert "data/raw/original_dataset.csv" in names
        assert "data/raw/brazilian-malware.csv" in names
        assert "data/raw/goodware.csv" in names

    with zipfile.ZipFile(proc_zip, "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        for expected in [
            "data/processed/cleaned_dataset.csv",
            "data/processed/X_train.csv",
            "data/processed/X_test.csv",
            "data/processed/y_train.csv",
            "data/processed/y_test.csv",
            "data/processed/feature_columns.json",
            "data/processed/preprocessing_report.csv",
        ]:
            assert expected in names
