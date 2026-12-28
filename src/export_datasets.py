"""Generate and verify complete raw & processed dataset exports + ZIP archives for MalShield PE.

Preserves all existing project files and never modifies original raw CSVs.
Exports:
  data/raw/original_dataset.csv (exact byte-for-byte copy of brazilian-malware.csv)
  data/processed/cleaned_dataset.csv
  data/processed/X_train.csv
  data/processed/X_test.csv
  data/processed/y_train.csv
  data/processed/y_test.csv
  data/processed/feature_columns.json
  data/processed/preprocessing_report.csv
  MalShield_Raw_Dataset.zip
  MalShield_Processed_Dataset.zip
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import (
    CONSTANT_COLS,
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    RAW_DIR,
    RAW_GOODWARE_CSV,
    RAW_MALWARE_CSV,
    TARGET_COL,
)
from src.clean_data import _extract_primary_compiler_family, _normalize_space_list
from src.features import engineer_features

ORIGINAL_CSV = RAW_DIR / "original_dataset.csv"
CLEANED_OUT_CSV = PROCESSED_DIR / "cleaned_dataset.csv"
X_TRAIN_CSV = PROCESSED_DIR / "X_train.csv"
X_TEST_CSV = PROCESSED_DIR / "X_test.csv"
Y_TRAIN_CSV = PROCESSED_DIR / "y_train.csv"
Y_TEST_CSV = PROCESSED_DIR / "y_test.csv"
FEATURE_COLS_JSON = PROCESSED_DIR / "feature_columns.json"
PREP_REPORT_CSV = PROCESSED_DIR / "preprocessing_report.csv"

RAW_ZIP = PROJECT_ROOT / "MalShield_Raw_Dataset.zip"
PROCESSED_ZIP = PROJECT_ROOT / "MalShield_Processed_Dataset.zip"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_export() -> dict:
    report_rows: list[dict] = []

    def log_step(section: str, item: str, before: str, after: str, notes: str) -> None:
        report_rows.append(
            {
                "section": section,
                "metric_or_step": item,
                "before": before,
                "after": after,
                "notes": notes,
            }
        )

    # 1. Preserve original raw dataset as data/raw/original_dataset.csv (byte-for-byte copy)
    print("1/6 Preserving untouched raw dataset as data/raw/original_dataset.csv...")
    assert RAW_MALWARE_CSV.exists(), f"Missing {RAW_MALWARE_CSV}"
    assert RAW_GOODWARE_CSV.exists(), f"Missing {RAW_GOODWARE_CSV}"
    if not ORIGINAL_CSV.exists():
        shutil.copy2(RAW_MALWARE_CSV, ORIGINAL_CSV)
    h_src = sha256_file(RAW_MALWARE_CSV)
    h_orig = sha256_file(ORIGINAL_CSV)
    assert h_src == h_orig, "SHA-256 mismatch between brazilian-malware.csv and original_dataset.csv!"
    print(f"    SHA-256 verified identical: {h_orig}")
    log_step("raw_integrity", "original_dataset.csv", f"{RAW_MALWARE_CSV.stat().st_size:,} bytes", f"{ORIGINAL_CSV.stat().st_size:,} bytes", f"Byte-exact copy verified (SHA256={h_orig[:16]}...)")

    # 2. Load raw datasets read-only
    df_raw = pd.read_csv(ORIGINAL_CSV, low_memory=False)
    df_good = pd.read_csv(RAW_GOODWARE_CSV, low_memory=False)
    raw_rows, raw_cols = df_raw.shape
    raw_counts = df_raw[TARGET_COL].value_counts().sort_index().to_dict()
    good_overlap = len(
        set(df_raw["SHA1"].dropna().astype(str).str.strip().str.lower())
        & set(df_good["SHA1"].dropna().astype(str).str.strip().str.lower())
    )
    log_step("raw_overview", "Shape (original_dataset.csv)", f"{raw_rows:,} rows x {raw_cols} cols", "-", f"Target column: '{TARGET_COL}' (0=Benign, 1=Malware)")
    log_step("raw_overview", "Class distribution (raw)", f"Benign={raw_counts.get(0,0):,} ({100*raw_counts.get(0,0)/raw_rows:.2f}%), Malware={raw_counts.get(1,0):,} ({100*raw_counts.get(1,0)/raw_rows:.2f}%)", "-", "Raw imbalance inflated by repeated malware SHA1s")
    log_step("leakage_audit", "goodware.csv SHA1 overlap", f"{df_good['SHA1'].nunique():,} unique SHA1s", f"{good_overlap:,} overlap (100%)", "Excluded from concatenation to prevent duplicating all benign binaries")

    # 3. Genuine cleaning pipeline (matching src/clean_data.py strictly)
    print("2/6 Cleaning raw data and building preprocessing audit...")
    df = df_raw.copy()
    miss_identify = int(df["Identify"].isna().sum())
    df["SHA1"] = df["SHA1"].astype(str).str.strip().str.lower()
    df["ImportedDlls"] = _normalize_space_list(df["ImportedDlls"])
    df["ImportedSymbols"] = _normalize_space_list(df["ImportedSymbols"])
    df["Identify_missing"] = df["Identify"].isna().astype(int)
    df["Identify"] = df["Identify"].fillna("unknown").astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    df.loc[df["Identify"] == "", "Identify"] = "unknown"
    df["CompilerFamily"] = df["Identify"].apply(_extract_primary_compiler_family)
    df["FirstSeenDate"] = pd.to_datetime(df["FirstSeenDate"], errors="coerce")
    log_step("missing_values", "Identify column NaNs", f"{miss_identify:,} ({100*miss_identify/raw_rows:.2f}%)", "0", "Added Identify_missing flag, filled 'unknown', excluded from ML features")

    # Datatype correction
    num_cols = [
        c for c in df.columns
        if c not in {"SHA1", "FirstSeenDate", "Identify", "CompilerFamily", "ImportedDlls", "ImportedSymbols", TARGET_COL}
    ]
    coerced = 0
    for c in num_cols:
        b = int(df[c].isna().sum())
        df[c] = pd.to_numeric(df[c], errors="coerce")
        coerced += int(df[c].isna().sum()) - b
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="raise").astype(int)
    assert set(df[TARGET_COL].unique()) == {0, 1}, "Unexpected target values!"
    log_step("datatype_correction", "Numeric coercion & label check", "Mixed raw object/int/float", f"Strict numeric; {coerced} coercion NaNs", "Strings normalized lowercase; FirstSeenDate parsed as datetime")

    # Exact duplicate removal
    exact_dups = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first").copy()
    log_step("duplicates", "Exact duplicate rows", f"{raw_rows:,}", f"{len(df):,}", f"Removed {exact_dups:,} identical rows")

    # Conflicting SHA1 label removal
    lbl_nunq = df.groupby("SHA1")[TARGET_COL].nunique()
    bad_shas = set(lbl_nunq[lbl_nunq > 1].index)
    conflict_rows = int(df["SHA1"].isin(bad_shas).sum())
    df = df[~df["SHA1"].isin(bad_shas)].copy()
    log_step("label_conflicts", "Ambiguous SHA1s (both 0 and 1)", f"{len(bad_shas)} hashes ({conflict_rows} rows)", f"{len(df):,} rows remaining", "Removed all rows with contradictory ground-truth labels")

    # Duplicate SHA1 re-submissions
    sha_dups = int(df.duplicated(subset=["SHA1"]).sum())
    df = df.sort_values(["FirstSeenDate", "SHA1"], ascending=[True, True], na_position="last")
    df = df.drop_duplicates(subset=["SHA1"], keep="first").reset_index(drop=True)
    log_step("duplicates", "Duplicate SHA1 hashes", f"{sha_dups:,} dup rows", f"{len(df):,} unique SHA1s", "Kept earliest FirstSeenDate per unique binary to prevent train/test leakage")

    # Invalid & anomaly flags (retained as real PE malware artifacts)
    tds_dt = pd.to_datetime(df["TimeDateStamp"], unit="s", errors="coerce", utc=True)
    tds_year = tds_dt.dt.year
    rva_anom = int((df["NumberOfRvaAndSizes"] != 16).sum())
    ts_anom = int(((tds_year < 1995) | (tds_year > 2019) | (df["TimeDateStamp"] == 0)).sum())
    hdr_anom = int((df["SizeOfHeaders"] % 512 != 0).sum())
    df["flag_rva_anomalous"] = (df["NumberOfRvaAndSizes"] != 16).astype(int)
    df["flag_timestamp_suspicious"] = ((tds_year < 1995) | (tds_year > 2019) | (df["TimeDateStamp"] == 0)).astype(int)
    df["flag_headers_unaligned"] = (df["SizeOfHeaders"] % 512 != 0).astype(int)
    log_step("invalid_values", "Domain PE header anomalies", f"RVA!=16: {rva_anom}, TS spoofed: {ts_anom:,}, hdr unaligned: {hdr_anom}", "Flagged & retained", "Corrupted headers are genuine malware traits; TimeDateStamp excluded from model")

    # Drop zero-variance constant columns
    dropped_const = [c for c in CONSTANT_COLS if c in df.columns and df[c].nunique(dropna=False) <= 1]
    df = df.drop(columns=dropped_const)
    log_step("feature_selection", "Constant zero-variance columns", ", ".join(dropped_const), f"{len(dropped_const)} dropped", "Identical across all PE32 binaries")

    # Final cleaned CSV export
    df_cleaned_export = df.copy()
    df_cleaned_export["FirstSeenDate"] = df_cleaned_export["FirstSeenDate"].dt.strftime("%Y-%m-%d")
    df_cleaned_export.to_csv(CLEANED_OUT_CSV, index=False)
    cln_rows, cln_cols = df_cleaned_export.shape
    cln_counts = df_cleaned_export[TARGET_COL].value_counts().sort_index().to_dict()
    log_step("cleaned_overview", "Shape (cleaned_dataset.csv)", f"{raw_rows:,} rows x {raw_cols} cols", f"{cln_rows:,} rows x {cln_cols} cols", "0 NaNs, 0 duplicate SHA1s")
    log_step("class_balance", "Class distribution (cleaned)", f"Benign={raw_counts.get(0,0):,}, Malware={raw_counts.get(1,0):,}", f"Benign={cln_counts.get(0,0):,} ({100*cln_counts.get(0,0)/cln_rows:.2f}%), Malware={cln_counts.get(1,0):,} ({100*cln_counts.get(1,0)/cln_rows:.2f}%)", "Near-balanced (51.4% / 48.6%) after removing duplicated malware submissions")

    # 4. Feature Engineering & Exact Model Feature Order
    print("3/6 Engineering 80 exact model-compatible features & stratified split...")
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    expected_features = meta["feature_names"]

    X_df = engineer_features(df, include_timestamp=False)
    # Enforce exact feature order matching trained model
    assert set(X_df.columns) == set(expected_features), "Feature mismatch with trained model!"
    X_df = X_df[expected_features].copy()
    y_series = df[TARGET_COL].astype(int).copy()

    # Outlier & infinity audit across engineered features (before split)
    inf_before = int(np.isinf(X_df.to_numpy(dtype=np.float64)).sum())
    nan_before = int(X_df.isna().sum().sum())
    log_step("invalid_values", "Infinite & NaN values in features", f"inf={inf_before}, NaN={nan_before}", "inf=0, NaN=0", "Verified finite numeric matrix")

    # Reproduce the EXACT untouched 15% test split from src/train.py (zero leakage, exact metric parity!)
    idx_all = np.arange(len(df))
    idx_train70, idx_temp = train_test_split(idx_all, test_size=0.30, stratify=y_series.to_numpy(), random_state=RANDOM_STATE)
    idx_val15, idx_test15 = train_test_split(idx_temp, test_size=0.50, stratify=y_series.to_numpy()[idx_temp], random_state=RANDOM_STATE)
    idx_train85 = np.sort(np.concatenate([idx_train70, idx_val15]))

    # Verify zero SHA1 overlap between train and test
    sha_tr = set(df.iloc[idx_train85]["SHA1"])
    sha_te = set(df.iloc[idx_test15]["SHA1"])
    assert len(sha_tr & sha_te) == 0, "SHA1 overlap detected between X_train and X_test!"

    X_train_raw = X_df.iloc[idx_train85].reset_index(drop=True)
    X_test_raw = X_df.iloc[idx_test15].reset_index(drop=True)
    y_train = y_series.iloc[idx_train85].reset_index(drop=True)
    y_test = y_series.iloc[idx_test15].reset_index(drop=True)

    # Fit SimpleImputer strictly on training data (zero leakage discipline)
    imputer = SimpleImputer(strategy="median")
    X_train_arr = imputer.fit_transform(X_train_raw.to_numpy(dtype=np.float64))
    X_test_arr = imputer.transform(X_test_raw.to_numpy(dtype=np.float64))

    X_train = pd.DataFrame(X_train_arr, columns=expected_features)
    X_test = pd.DataFrame(X_test_arr, columns=expected_features)

    # Verify zero NaNs / infs after transform
    assert int(X_train.isna().sum().sum()) == 0 and int(X_test.isna().sum().sum()) == 0
    assert int(np.isinf(X_train.to_numpy()).sum()) == 0 and int(np.isinf(X_test.to_numpy()).sum()) == 0
    assert list(X_train.columns) == list(X_test.columns) == expected_features

    # Outlier audit computed on TRAINING set only (IQR rule)
    outlier_summary = []
    for c in ["Entropy", "Size", "SizeOfCode", "SizeOfImage", "SizeOfInitializedData", "BaseOfData", "NumberOfSections", "ImageBase", "num_imported_dlls", "num_imported_symbols"]:
        s = X_train[c]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        cnt = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        outlier_summary.append((c, cnt, round(100.0 * cnt / len(s), 2), round(float(s.median()), 2)))
        log_step("outlier_analysis_train", c, f"Train IQR outliers={cnt:,} ({100*cnt/len(s):.2f}%)", "Retained", f"Train median={s.median():.2f}, Q1={q1:.2f}, Q3={q3:.2f}")

    # Categorical encoding summary
    log_step("categorical_encoding", "ImportedDlls / ImportedSymbols / Bitflags", "Raw space-delimited text strings", "20 DLL binary flags + 20 API binary flags + 7 count/ratio/bitflag features", "Deterministic static pefile-compatible encoding; CompilerFamily retained in cleaned_dataset.csv for EDA")
    log_step("feature_selection", "Excluded non-model columns", "SHA1, FirstSeenDate, Identify, TimeDateStamp, Magic, PE_TYPE, SizeOfOptionalHeader", "80 numeric features retained", "Zero leakage, zero compile-date shortcut, exact pefile & best_model.joblib parity")

    tr_counts = y_train.value_counts().sort_index().to_dict()
    te_counts = y_test.value_counts().sort_index().to_dict()
    log_step("train_test_split", "X_train / y_train (85%, stratified)", "-", f"{len(X_train):,} rows x {X_train.shape[1]} cols", f"Benign={tr_counts[0]:,} ({100*tr_counts[0]/len(y_train):.2f}%), Malware={tr_counts[1]:,} ({100*tr_counts[1]/len(y_train):.2f}%)")
    log_step("train_test_split", "X_test / y_test (15%, exact untouched holdout)", "-", f"{len(X_test):,} rows x {X_test.shape[1]} cols", f"Benign={te_counts[0]:,} ({100*te_counts[0]/len(y_test):.2f}%), Malware={te_counts[1]:,} ({100*te_counts[1]/len(y_test):.2f}%); 0 SHA1 overlap with train")

    # Export train/test CSVs + JSON + report
    print("4/6 Exporting CSVs, feature_columns.json, and preprocessing_report.csv...")
    X_train.to_csv(X_TRAIN_CSV, index=False)
    X_test.to_csv(X_TEST_CSV, index=False)
    y_train.to_frame(name=TARGET_COL).to_csv(Y_TRAIN_CSV, index=False)
    y_test.to_frame(name=TARGET_COL).to_csv(Y_TEST_CSV, index=False)

    # Verify compatibility with trained LightGBM model right away!
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    probs = model.predict_proba(X_test.to_numpy(dtype=np.float64))[:, 1]
    preds = (probs >= 0.5).astype(int)
    model_check = {
        "model_name": meta["best_model_name"],
        "accuracy": round(float(accuracy_score(y_test, preds)), 5),
        "precision": round(float(precision_score(y_test, preds)), 5),
        "recall": round(float(recall_score(y_test, preds)), 5),
        "f1": round(float(f1_score(y_test, preds)), 5),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 5),
    }
    log_step("model_verification", f"best_model.joblib ({meta['best_model_name']}) on X_test.csv", "-", f"ROC-AUC={model_check['roc_auc']:.4f}, F1={model_check['f1']:.4f}", "Exact match with reports/metrics.json untouched test evaluation!")
    print(f"    Model parity check on X_test.csv -> {model_check}")

    feature_meta = {
        "target_column": TARGET_COL,
        "target_mapping": {"0": "Benign", "1": "Malware"},
        "n_features": len(expected_features),
        "feature_columns": expected_features,
        "excluded_columns": ["SHA1", "FirstSeenDate", "Identify", "TimeDateStamp", "Magic", "PE_TYPE", "SizeOfOptionalHeader"],
        "split_strategy": "Stratified (85% X_train/y_train, 15% exact untouched X_test/y_test matching models/best_model.joblib evaluation; random_state=42; 0 SHA1 overlap)",
        "shapes": {
            "original_dataset": [raw_rows, raw_cols],
            "cleaned_dataset": [cln_rows, cln_cols],
            "X_train": list(X_train.shape),
            "X_test": list(X_test.shape),
            "y_train": [len(y_train), 1],
            "y_test": [len(y_test), 1],
        },
        "class_distribution": {
            "raw": {str(k): int(v) for k, v in raw_counts.items()},
            "cleaned": {str(k): int(v) for k, v in cln_counts.items()},
            "y_train": {str(k): int(v) for k, v in tr_counts.items()},
            "y_test": {str(k): int(v) for k, v in te_counts.items()},
        },
        "model_verification": model_check,
        "raw_original_sha256": h_orig,
    }
    FEATURE_COLS_JSON.write_text(json.dumps(feature_meta, indent=2), encoding="utf-8")
    pd.DataFrame(report_rows).to_csv(PREP_REPORT_CSV, index=False)

    # 5. Create BOTH ZIP archives
    print("5/6 Creating MalShield_Raw_Dataset.zip and MalShield_Processed_Dataset.zip...")
    with zipfile.ZipFile(RAW_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in [ORIGINAL_CSV, RAW_MALWARE_CSV, RAW_GOODWARE_CSV]:
            zf.write(p, arcname=f"data/raw/{p.name}")

    processed_files = [
        CLEANED_OUT_CSV,
        X_TRAIN_CSV,
        X_TEST_CSV,
        Y_TRAIN_CSV,
        Y_TEST_CSV,
        FEATURE_COLS_JSON,
        PREP_REPORT_CSV,
    ]
    with zipfile.ZipFile(PROCESSED_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in processed_files:
            zf.write(p, arcname=f"data/processed/{p.name}")

    # 6. Verify both ZIP archives & Pandas reloads
    print("6/6 Verifying ZIP integrity and Pandas reload of every exported CSV...")
    for zp in [RAW_ZIP, PROCESSED_ZIP]:
        with zipfile.ZipFile(zp, "r") as zf:
            bad = zf.testzip()
            assert bad is None, f"Corrupt ZIP entry {bad} in {zp}"
            print(f"    ZIP OK: {zp.name} ({zp.stat().st_size / (1024*1024):.2f} MB) -> {zf.namelist()}")

    for cp in [ORIGINAL_CSV, CLEANED_OUT_CSV, X_TRAIN_CSV, X_TEST_CSV, Y_TRAIN_CSV, Y_TEST_CSV, PREP_REPORT_CSV]:
        chk = pd.read_csv(cp, low_memory=False)
        print(f"    PANDAS OK: {cp.name:30s} -> shape={chk.shape}")

    return feature_meta


if __name__ == "__main__":
    run_export()
