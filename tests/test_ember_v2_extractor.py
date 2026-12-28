"""Integration tests for official EMBER v2-compatible static PE extraction (`src/ember_v2_extractor.py`).

SECURITY: NEVER downloads or executes active live malware.
  - Goodware PE end-to-end verification uses read-only Windows System32/SysWOW64 binaries.
  - Malware verification uses genuine labeled EMBER 2018 v2 `X_test.parquet` vectors.
"""

import json
import pathlib
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import shap

from src.ember_v2_extractor import (
    EXPECTED_RAW_DIM,
    LIEF_VERSION,
    MAX_PE_UPLOAD_BYTES,
    EmberExtractionError,
    EmberV2PEFeatureExtractor,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
EMBER_DATA = ROOT / "data" / "processed" / "ember_2018_v2"
EMBER_MODELS = ROOT / "models" / "ember_2018_v2"


@pytest.fixture(scope="module")
def extractor():
    return EmberV2PEFeatureExtractor()


@pytest.fixture(scope="module")
def lightgbm_model():
    return joblib.load(EMBER_MODELS / "best_model.joblib")


def test_feature_order_and_2342_mapping_validated(extractor):
    fmeta = json.loads((EMBER_DATA / "feature_columns.json").read_text(encoding="utf-8"))
    mmeta = json.loads((EMBER_MODELS / "model_metadata.json").read_text(encoding="utf-8"))
    assert extractor.dim == EXPECTED_RAW_DIM == 2381
    assert len(extractor.selected_columns) == 2342
    assert extractor.selected_columns == fmeta["feature_columns"] == mmeta["feature_columns"]


def test_real_windows_goodware_pe_end_to_end(extractor, lightgbm_model):
    candidates = [
        pathlib.Path(r"C:\Windows\System32\notepad.exe"),
        pathlib.Path(r"C:\Windows\System32\cmd.exe"),
        pathlib.Path(r"C:\Windows\System32\whoami.exe"),
        pathlib.Path(r"C:\Windows\System32\ipconfig.exe"),
        pathlib.Path(r"C:\Windows\System32\PING.EXE"),
        pathlib.Path(r"C:\Windows\SysWOW64\notepad.exe"),
    ]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        pytest.skip("Windows System32 binaries not available on this host")

    fmeta = json.loads((EMBER_DATA / "feature_columns.json").read_text(encoding="utf-8"))
    dropped_0 = [int(c[1:]) - 1 for c in fmeta["dropped_constant_columns"]]

    for p in existing:
        data = p.read_bytes()
        res = extractor.extract_raw_and_vector(data, filename=p.name)
        v2381 = res["vector_2381"]
        v2342 = res["vector_2342"]

        assert v2381.shape == (2381,)
        assert v2342.shape == (2342,)
        assert np.isfinite(v2381).all() and np.isfinite(v2342).all()
        # Programmatic EMBER layout verification
        assert abs(float(v2381[:256].sum()) - 1.0) < 1e-4        # ByteHistogram normalized
        assert abs(float(v2381[256:512].sum()) - 1.0) < 1e-4     # ByteEntropyHistogram normalized
        assert 0.0 <= float(v2381[611]) <= 6.6                   # String entropy <= log2(96)
        assert int(v2381[616]) == len(data)                      # GeneralFileInfo.size exact
        assert int(np.sum(v2381[dropped_0] != 0.0)) == 0         # All 39 dropped const cols == 0.0

        # Ensure enum names normalized (no numeric '32'/'64' LIEF 0.17 artifacts)
        assert all(not s.isdigit() for s in res["dll_characteristics"])

        # Model compatibility & prediction
        prob = float(lightgbm_model.predict_proba(v2342.reshape(1, -1))[0, 1])
        assert 0.0 <= prob <= 1.0
        assert prob < 0.5, f"Expected GOODWARE for {p}, got prob={prob:.4f}"


def test_real_ember_malware_vectors_detected(extractor, lightgbm_model):
    if not (EMBER_DATA / "X_test.parquet").exists():
        pytest.skip("Full X_test.parquet not present")
    y_te = pd.read_parquet(EMBER_DATA / "y_test.parquet")["Label"].to_numpy()
    mal_idx = np.where(y_te == 1)[0][:5]
    df_b = pq.ParquetFile(EMBER_DATA / "X_test.parquet").read_row_group(0).to_pandas()
    X_mal = df_b.iloc[mal_idx][extractor.selected_columns].to_numpy(dtype=np.float32)
    probs = lightgbm_model.predict_proba(X_mal)[:, 1]
    assert np.all(probs >= 0.5), f"Expected MALWARE detections, got {probs}"


def test_safe_rejection_of_invalid_pe_uploads(extractor):
    with pytest.raises(EmberExtractionError, match="empty"):
        extractor.extract_raw_and_vector(b"", "empty.exe")
    with pytest.raises(EmberExtractionError, match="Unsupported"):
        extractor.extract_raw_and_vector(b"MZ" + b"\x00" * 100, "script.txt")
    with pytest.raises(EmberExtractionError, match="MZ"):
        extractor.extract_raw_and_vector(b"NOT_A_PE_BINARY" * 20, "fake.exe")
    with pytest.raises(EmberExtractionError, match="limit"):
        extractor.extract_raw_and_vector(b"MZ" + b"\x00" * (MAX_PE_UPLOAD_BYTES + 5), "huge.exe")
    with pytest.raises(EmberExtractionError, match="(Malformed|could not be parsed)"):
        extractor.extract_raw_and_vector(b"MZ" + b"\x00" * 200, "corrupt.exe")


def test_no_unsafe_execution_tokens_in_extractor():
    src = (ROOT / "src" / "ember_v2_extractor.py").read_text(encoding="utf-8")
    for bad in ["subprocess", "os.system", "eval(", "exec(", "ctypes.windll"]:
        assert bad not in src
    assert isinstance(LIEF_VERSION, str) and len(LIEF_VERSION) > 0
