"""Phase 3 & 4 real-world edge-case, validation, security & memory tests."""

import io
import json
import pathlib
import numpy as np
import pandas as pd
import pytest

from app_pages.detect import MAX_VECTOR_UPLOAD_BYTES, validate_ember_vector_bytes

ROOT = pathlib.Path(__file__).resolve().parent.parent
EMBER_DATA = ROOT / "data" / "processed" / "ember_2018_v2"
EMBER_META = json.loads((ROOT / "models" / "ember_2018_v2" / "model_metadata.json").read_text(encoding="utf-8"))
FEAT_COLS = EMBER_META["feature_columns"]


def test_vector_upload_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        validate_ember_vector_bytes(b"", "empty.csv", FEAT_COLS)


def test_vector_upload_rejects_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported"):
        validate_ember_vector_bytes(b"hello", "notes.txt", FEAT_COLS)
    with pytest.raises(ValueError, match="Unsupported"):
        validate_ember_vector_bytes(b"MZ" + b"\x00" * 100, "malware.exe", FEAT_COLS)


def test_vector_upload_rejects_oversized():
    with pytest.raises(ValueError, match="limit"):
        validate_ember_vector_bytes(b"x" * (MAX_VECTOR_UPLOAD_BYTES + 1), "big.csv", FEAT_COLS)


def test_vector_upload_rejects_missing_columns():
    buf = io.BytesIO()
    pd.DataFrame({"F1": [0.0], "F2": [1.0]}).to_csv(buf, index=False)
    with pytest.raises(ValueError, match="Schema mismatch"):
        validate_ember_vector_bytes(buf.getvalue(), "bad_schema.csv", FEAT_COLS)


def test_vector_upload_rejects_nan_and_inf():
    ui_row = pd.read_parquet(EMBER_DATA / "ui_samples.parquet")[FEAT_COLS].head(1).copy()
    ui_row.iloc[0, 0] = np.nan
    buf = io.BytesIO()
    ui_row.to_parquet(buf, index=False)
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_ember_vector_bytes(buf.getvalue(), "nan.parquet", FEAT_COLS)

    ui_row.iloc[0, 0] = np.inf
    buf2 = io.BytesIO()
    ui_row.to_parquet(buf2, index=False)
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_ember_vector_bytes(buf2.getvalue(), "inf.parquet", FEAT_COLS)


def test_vector_upload_accepts_valid_parquet():
    ui_row = pd.read_parquet(EMBER_DATA / "ui_samples.parquet")[FEAT_COLS].head(2).copy()
    buf = io.BytesIO()
    ui_row.to_parquet(buf, index=False)
    out = validate_ember_vector_bytes(buf.getvalue(), "valid.parquet", FEAT_COLS)
    assert out.shape == (2, 2342)
    assert list(out.columns) == FEAT_COLS


def test_no_unsafe_execution_or_hardcoded_secrets_in_app():
    forbidden = ["subprocess", "os.system", "eval(", "exec(", "KAGGLE_KEY", "sk-", "AIza", "C:\\Users"]
    files = [ROOT / "app.py", *(ROOT / "app_pages").glob("*.py"), ROOT / "src" / "pe_extractor.py"]
    for p in files:
        txt = p.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in txt, f"Forbidden token '{token}' found in {p}"
