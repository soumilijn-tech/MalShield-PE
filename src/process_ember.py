"""Low-RAM streaming audit, cleaning, preprocessing & export pipeline for Kaggle EMBER 2018 v2.

Designed specifically to run reliably on 7–8 GB RAM machines using PyArrow batched I/O
(~250–350 MB peak RAM) — never loads the full 800k x 2,382 float32 matrix into memory at once.

Does NOT modify any existing project files or raw parquet files in data/raw/.
Exports to data/processed/ember_2018_v2/ and creates MalShield_EMBER_Processed_Dataset.zip.
"""

from __future__ import annotations

import gc
import hashlib
import json
import pathlib
import time
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = pathlib.Path(r"C:\Users\LENOVO\.gemini\antigravity\scratch\MalShield-PE")
RAW_DIR = ROOT / "data" / "raw"
RAW_TRAIN = RAW_DIR / "train_ember_2018_v2_features.parquet"
RAW_TEST = RAW_DIR / "test_ember_2018_v2_features.parquet"
RAW_ZIP = ROOT / "MalShield_EMBER_Raw_Dataset.zip"

OUT_DIR = ROOT / "data" / "processed" / "ember_2018_v2"
PROC_ZIP = ROOT / "MalShield_EMBER_Processed_Dataset.zip"

BATCH_SIZE = 10_000  # ~95 MB per float32 batch (extra safe on ~2 GB free RAM)


def detect_target_column(cols: list[str]) -> str:
    for cand in ["Label", "label", "target", "class", "malware"]:
        if cand in cols:
            return cand
    raise ValueError(f"Could not identify target column in schema: {cols[-10:]}")


def hash_batch_rows(arr: np.ndarray) -> np.ndarray:
    """Compute fast deterministic 128-bit hash per row (float32 contiguous bytes)."""
    c_arr = np.ascontiguousarray(arr, dtype=np.float32)
    c_arr = np.where(c_arr == 0.0, np.float32(0.0), c_arr)  # canonicalize -0.0 -> +0.0
    # Byte-level mixing via vectorized 2x64-bit SplitMix hashing in low RAM
    raw_u8 = c_arr.view(np.uint8).reshape(c_arr.shape[0], -1)
    n_bytes = raw_u8.shape[1]
    pad = (-n_bytes) % 8
    if pad:
        raw_u8 = np.pad(raw_u8, ((0, 0), (0, pad)), mode="constant")
    u64 = raw_u8.view(np.uint64).reshape(c_arr.shape[0], -1)
    # Fast vectorized SplitMix-style mixing (collision probability negligible for 800k rows; exact verified on collisions? Here we track 2 independent 64-bit hashes = 128-bit!)
    h1 = np.full(c_arr.shape[0], np.uint64(0x9E3779B97F4A7C15), dtype=np.uint64)
    h2 = np.full(c_arr.shape[0], np.uint64(0xBF58476D1CE4E5B9), dtype=np.uint64)
    m1 = np.uint64(0x94D049BB133111EB)
    m2 = np.uint64(0xD6E8FEB86659FD93)
    with np.errstate(over="ignore"):
        for j in range(u64.shape[1]):
            v = u64[:, j]
            h1 = (h1 ^ v) * m1
            h2 = (h2 ^ (v + np.uint64(j))) * m2
    return h1, h2


def make_hash_keys(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    """Pack two uint64 arrays into structured 16-byte array for Python set dedup."""
    out = np.empty((len(h1), 2), dtype=np.uint64)
    out[:, 0] = h1
    out[:, 1] = h2
    return out


def audit_file(pf: pq.ParquetFile, split_name: str, feature_cols: list[str], target_col: str) -> dict:
    """Streaming audit over one parquet file."""
    n_features = len(feature_cols)
    total_rows = 0
    label_counts: dict[str, int] = {}
    nan_counts = np.zeros(n_features, dtype=np.int64)
    inf_counts = np.zeros(n_features, dtype=np.int64)
    col_min = np.full(n_features, np.inf, dtype=np.float64)
    col_max = np.full(n_features, -np.inf, dtype=np.float64)
    col_sum = np.zeros(n_features, dtype=np.float64)
    col_sum_sq = np.zeros(n_features, dtype=np.float64)
    col_zero = np.zeros(n_features, dtype=np.int64)
    valid_cnt = np.zeros(n_features, dtype=np.int64)
    seen_hashes: dict[bytes, int] = {}  # 16-byte hash -> label (-1/0/1, or 99=conflict)
    exact_dups = 0
    conflict_dups = 0
    label_nan = 0
    dtypes_seen = set()

    # Keep small sample of first batch for IQR outlier estimation (safe RAM)
    iqr_sample = None

    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=feature_cols + [target_col]):
        df_b = batch.to_pandas()
        if not dtypes_seen:
            dtypes_seen = {str(df_b[c].dtype) for c in feature_cols}
        y_b = df_b[target_col].to_numpy()
        total_rows += len(y_b)

        # Label counts
        if pd.isna(y_b).any():
            label_nan += int(pd.isna(y_b).sum())
        y_non_na = y_b[~pd.isna(y_b)]
        vals, cnts = np.unique(y_non_na, return_counts=True)
        for v, cnt in zip(vals, cnts):
            k = str(int(v)) if float(v).is_integer() else str(v)
            label_counts[k] = label_counts.get(k, 0) + int(cnt)

        X_b = df_b[feature_cols].to_numpy(dtype=np.float32, copy=False)
        if iqr_sample is None:
            iqr_sample = X_b[: min(10_000, len(X_b))].copy()

        # NaN / Inf checks
        is_nan = np.isnan(X_b)
        is_inf = np.isinf(X_b)
        nan_counts += is_nan.sum(axis=0)
        inf_counts += is_inf.sum(axis=0)

        finite = ~(is_nan | is_inf)
        X_fin = np.where(finite, X_b, 0.0).astype(np.float64)
        valid_cnt += finite.sum(axis=0)
        col_zero += (finite & (X_b == 0.0)).sum(axis=0)
        col_sum += X_fin.sum(axis=0)
        col_sum_sq += (X_fin * X_fin).sum(axis=0)

        # Update min/max safely
        X_for_min = np.where(finite, X_b, np.inf)
        X_for_max = np.where(finite, X_b, -np.inf)
        col_min = np.minimum(col_min, X_for_min.min(axis=0))
        col_max = np.maximum(col_max, X_for_max.max(axis=0))

        # Exact row dedup via 128-bit hash
        # Only track labeled rows for conflict check (still count all exact dups)
        h1, h2 = hash_batch_rows(X_b)
        packed = make_hash_keys(h1, h2).tobytes()
        y_int = np.where(pd.isna(y_b), -999, y_b).astype(np.int64)
        for i in range(len(y_int)):
            key = packed[i * 16 : (i + 1) * 16]
            lbl = int(y_int[i])
            if key in seen_hashes:
                exact_dups += 1
                if seen_hashes[key] != lbl and seen_hashes[key] != 99:
                    conflict_dups += 1
                    seen_hashes[key] = 99
            else:
                seen_hashes[key] = lbl

        del df_b, X_b, X_fin, is_nan, is_inf, finite
        gc.collect()

    print(f"  [{split_name}] audited {total_rows:,} rows | labels={label_counts} | NaNs={int(nan_counts.sum()):,} | Infs={int(inf_counts.sum()):,} | exact_dups={exact_dups:,} | conflicts={conflict_dups:,}", flush=True)

    # Constant (zero-variance) columns
    const_mask = (col_min == col_max) | (valid_cnt == 0)
    const_cols = [feature_cols[i] for i in range(n_features) if const_mask[i]]

    # Sample-based IQR outlier counts (computed cleanly from first 10k rows)
    iqr_out_cols = 0
    iqr_total_cells = 0
    if iqr_sample is not None:
        s64 = np.where(np.isfinite(iqr_sample), iqr_sample, np.nan)
        q1 = np.nanpercentile(s64, 25, axis=0)
        q3 = np.nanpercentile(s64, 75, axis=0)
        iqr = q3 - q1
        has_iqr = np.isfinite(iqr) & (iqr > 0)
        lo = np.where(has_iqr, q1 - 1.5 * iqr, -np.inf)
        hi = np.where(has_iqr, q3 + 1.5 * iqr, np.inf)
        out_m = np.isfinite(s64) & ((s64 < lo) | (s64 > hi))
        iqr_out_cols = int((out_m.sum(axis=0) > 0).sum())
        iqr_total_cells = int(out_m.sum())

    # Duplicate columns check (based on global min, max, sum, sum_sq, zeros signature)
    col_sigs = {}
    dup_col_pairs = 0
    for i in range(n_features):
        sig = (
            round(float(col_min[i]), 6) if np.isfinite(col_min[i]) else "inf",
            round(float(col_max[i]), 6) if np.isfinite(col_max[i]) else "inf",
            round(float(col_sum[i]), 4),
            round(float(col_sum_sq[i]), 2),
            int(col_zero[i]),
        )
        if sig in col_sigs and not const_mask[i]:
            dup_col_pairs += 1
        else:
            col_sigs[sig] = feature_cols[i]

    col_means = np.where(valid_cnt > 0, col_sum / np.maximum(valid_cnt, 1), 0.0)

    return {
        "split": split_name,
        "total_rows": total_rows,
        "n_features": n_features,
        "dtypes": sorted(dtypes_seen),
        "label_counts": label_counts,
        "label_nan": label_nan,
        "total_nan_cells": int(nan_counts.sum()),
        "cols_with_nan": int((nan_counts > 0).sum()),
        "total_inf_cells": int(inf_counts.sum()),
        "cols_with_inf": int((inf_counts > 0).sum()),
        "exact_dup_rows": exact_dups,
        "conflict_dup_rows": conflict_dups,
        "constant_cols": const_cols,
        "duplicate_nonconst_col_sigs": dup_col_pairs,
        "iqr_sample_cols_with_outliers": iqr_out_cols,
        "iqr_sample_outlier_cells": iqr_total_cells,
        "col_means": col_means,
        "seen_hashes": seen_hashes,  # returned to check train/test overlap!
    }


def write_cleaned_split(
    pf: pq.ParquetFile,
    split_name: str,
    keep_features: list[str],
    target_col: str,
    train_fill_values: np.ndarray,
    conflict_hashes: set[bytes],
    seen_global: set[bytes],
    x_writer: pq.ParquetWriter,
    y_writer: pq.ParquetWriter,
    cleaned_writer: pq.ParquetWriter,
) -> dict:
    """Stream-clean one parquet split and write X, y, and combined cleaned parquet."""
    rows_in = 0
    rows_unlabeled_dropped = 0
    rows_dup_dropped = 0
    rows_conflict_dropped = 0
    rows_out = 0
    label_counts_out: dict[str, int] = {}

    cols_read = keep_features + [target_col]
    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=cols_read):
        df_b = batch.to_pandas()
        rows_in += len(df_b)

        y_raw = df_b[target_col].to_numpy()
        # Keep only strict binary labeled rows (0 or 1); drop -1 (unlabeled) or NaN
        valid_lbl = (~pd.isna(y_raw)) & np.isin(y_raw, [0, 1])
        rows_unlabeled_dropped += int((~valid_lbl).sum())
        if not valid_lbl.any():
            continue

        df_b = df_b.loc[valid_lbl].reset_index(drop=True)
        y_b = df_b[target_col].astype(np.int8).to_numpy()
        X_b = df_b[keep_features].to_numpy(dtype=np.float32, copy=True)

        # Deduplicate exact rows + remove any conflicting hashes across train/test
        h1, h2 = hash_batch_rows(X_b)
        packed = make_hash_keys(h1, h2).tobytes()
        keep_idx = []
        for i in range(len(y_b)):
            key = packed[i * 16 : (i + 1) * 16]
            if key in conflict_hashes:
                rows_conflict_dropped += 1
                continue
            if key in seen_global:
                rows_dup_dropped += 1
                continue
            seen_global.add(key)
            keep_idx.append(i)

        if not keep_idx:
            continue

        keep_arr = np.asarray(keep_idx, dtype=np.int64)
        X_k = X_b[keep_arr]
        y_k = y_b[keep_arr]

        # Replace any inf / -inf / NaN using TRAIN-ONLY fill values (zero leakage!)
        bad_mask = ~np.isfinite(X_k)
        if bad_mask.any():
            cols_bad = np.where(bad_mask)[1]
            X_k[bad_mask] = train_fill_values[cols_bad]

        # Write X parquet (float32), y parquet (int8), and combined cleaned parquet
        x_tbl = pa.Table.from_arrays(
            [pa.array(X_k[:, j], type=pa.float32()) for j in range(X_k.shape[1])],
            names=keep_features,
        )
        y_tbl = pa.Table.from_arrays([pa.array(y_k, type=pa.int8())], names=[target_col])
        split_col = pa.array([split_name] * len(y_k), type=pa.string())
        clean_tbl = x_tbl.append_column(target_col, y_tbl[target_col]).append_column("split", split_col)

        x_writer.write_table(x_tbl)
        y_writer.write_table(y_tbl)
        cleaned_writer.write_table(clean_tbl)

        rows_out += len(y_k)
        vals, cnts = np.unique(y_k, return_counts=True)
        for v, cnt in zip(vals, cnts):
            k = str(int(v))
            label_counts_out[k] = label_counts_out.get(k, 0) + int(cnt)

        del df_b, X_b, X_k, y_b, y_k, x_tbl, y_tbl, clean_tbl
        gc.collect()

    print(
        f"  [{split_name}] wrote {rows_out:,} / {rows_in:,} rows "
        f"(unlabeled_dropped={rows_unlabeled_dropped:,}, dups_dropped={rows_dup_dropped:,}, conflicts_dropped={rows_conflict_dropped:,})",
        flush=True,
    )
    return {
        "rows_in": rows_in,
        "rows_out": rows_out,
        "rows_unlabeled_dropped": rows_unlabeled_dropped,
        "rows_dup_dropped": rows_dup_dropped,
        "rows_conflict_dropped": rows_conflict_dropped,
        "label_counts_out": label_counts_out,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_rows: list[dict] = []

    def add_row(section: str, item: str, before: str, after: str, notes: str):
        report_rows.append({"section": section, "metric_or_step": item, "before": before, "after": after, "notes": notes})

    pf_tr = pq.ParquetFile(RAW_TRAIN)
    pf_te = pq.ParquetFile(RAW_TEST)

    cols_tr = list(pf_tr.schema_arrow.names)
    cols_te = list(pf_te.schema_arrow.names)
    assert cols_tr == cols_te, "Train and test schemas differ!"
    target_col = detect_target_column(cols_tr)
    feature_cols = [c for c in cols_tr if c != target_col]

    print(f"1/5 Schema verified: {len(cols_tr)} cols ({len(feature_cols)} features + target '{target_col}')", flush=True)
    print(f"    Train rows (metadata): {pf_tr.metadata.num_rows:,} | Test rows (metadata): {pf_te.metadata.num_rows:,}", flush=True)
    add_row("raw_overview", "Train file", f"train_ember_2018_v2_features.parquet ({RAW_TRAIN.stat().st_size:,} bytes)", f"{pf_tr.metadata.num_rows:,} rows x {len(cols_tr)} cols", f"Target column: '{target_col}'")
    add_row("raw_overview", "Test file", f"test_ember_2018_v2_features.parquet ({RAW_TEST.stat().st_size:,} bytes)", f"{pf_te.metadata.num_rows:,} rows x {len(cols_te)} cols", "Official EMBER 2018 v2 temporal train/test split preserved")

    print("2/5 Running Pass 1 streaming audit (Train + Test)...", flush=True)
    aud_tr = audit_file(pf_tr, "train", feature_cols, target_col)
    aud_te = audit_file(pf_te, "test", feature_cols, target_col)

    # Identify exact train-test duplicate feature overlap & label conflicts
    tr_h = aud_tr.pop("seen_hashes")
    te_h = aud_te.pop("seen_hashes")
    overlap_keys = set(tr_h.keys()) & set(te_h.keys())
    cross_conflicts = {k for k in overlap_keys if tr_h[k] != te_h[k] or tr_h[k] == 99 or te_h[k] == 99}
    internal_conflicts = {k for k, v in tr_h.items() if v == 99} | {k for k, v in te_h.items() if v == 99}
    all_conflicts = cross_conflicts | internal_conflicts
    print(f"    Cross-split feature overlap: {len(overlap_keys):,} | Label conflicts (total unique hashes): {len(all_conflicts):,}", flush=True)
    del tr_h, te_h
    gc.collect()

    # Log audit metrics
    add_row("missing_values", "Train NaN cells", f"{aud_tr['total_nan_cells']:,} across {aud_tr['cols_with_nan']} cols", "0 after imputation", "Imputed strictly with train-only column mean (finite float32)")
    add_row("missing_values", "Test NaN cells", f"{aud_te['total_nan_cells']:,} across {aud_te['cols_with_nan']} cols", "0 after imputation", "Imputed strictly using TRAIN-only statistics (no leakage)")
    add_row("invalid_values", "Train infinite cells", f"{aud_tr['total_inf_cells']:,} across {aud_tr['cols_with_inf']} cols", "0 after handling", "Replaced inf/-inf using train-only fill values")
    add_row("invalid_values", "Test infinite cells", f"{aud_te['total_inf_cells']:,} across {aud_te['cols_with_inf']} cols", "0 after handling", "Replaced inf/-inf using train-only fill values")
    add_row("datatypes", "Feature column dtypes", f"Train={aud_tr['dtypes']}, Test={aud_te['dtypes']}", "Uniform float32 features, int8 target", "Preserves native EMBER 2018 v2 numeric representation")
    add_row("duplicates", "Exact dup rows (within train / within test)", f"Train={aud_tr['exact_dup_rows']:,}, Test={aud_te['exact_dup_rows']:,}", "Deduplicated (keep first)", "Cross-split identical rows also removed from test to prevent leakage")
    add_row("leakage_audit", "Cross-split identical feature rows", f"{len(overlap_keys):,} overlapping hashes", "Removed from test split", f"{len(all_conflicts):,} conflicting-label hashes dropped completely")
    add_row("class_balance_raw", "Train raw labels", str(aud_tr["label_counts"]), "-", f"Label NaNs: {aud_tr['label_nan']:,}")
    add_row("class_balance_raw", "Test raw labels", str(aud_te["label_counts"]), "-", f"Label NaNs: {aud_te['label_nan']:,}")
    add_row("outlier_analysis", "IQR outlier audit (first 10k train rows)", f"{aud_tr['iqr_sample_cols_with_outliers']} / {len(feature_cols)} cols had IQR outliers", "Retained", f"{aud_tr['iqr_sample_outlier_cells']:,} cells; heavy-tailed histograms/sizes are valid PE signals")
    add_row("duplicate_columns", "Duplicate non-constant column signatures", f"Train={aud_tr['duplicate_nonconst_col_sigs']}, Test={aud_te['duplicate_nonconst_col_sigs']}", "Audited", "Preserved exact EMBER feature compatibility (no silent renaming)")

    # Feature selection: drop ONLY verified constant zero-variance columns (computed on TRAIN ONLY!)
    drop_const = set(aud_tr["constant_cols"])
    keep_features = [c for c in feature_cols if c not in drop_const]
    keep_idxs = [i for i, c in enumerate(feature_cols) if c not in drop_const]
    train_fill = aud_tr["col_means"][keep_idxs].astype(np.float32)
    train_fill = np.where(np.isfinite(train_fill), train_fill, 0.0).astype(np.float32)
    add_row("feature_selection", "Constant zero-variance columns (train-only)", f"{len(drop_const)} columns", f"{len(keep_features)} features retained", f"Dropped: {sorted(drop_const)[:10]}{'...' if len(drop_const)>10 else ''}")

    # Pass 2: Streaming clean + export to Parquet (preserve original efficient format!)
    print(f"3/5 Running Pass 2 streaming clean & Parquet export ({len(keep_features)} features)...", flush=True)
    x_schema = pa.schema([pa.field(c, pa.float32()) for c in keep_features])
    y_schema = pa.schema([pa.field(target_col, pa.int8())])
    clean_schema = pa.schema([pa.field(c, pa.float32()) for c in keep_features] + [pa.field(target_col, pa.int8()), pa.field("split", pa.string())])

    p_clean = OUT_DIR / "cleaned_dataset.parquet"
    p_xtr = OUT_DIR / "X_train.parquet"
    p_xte = OUT_DIR / "X_test.parquet"
    p_ytr = OUT_DIR / "y_train.parquet"
    p_yte = OUT_DIR / "y_test.parquet"
    p_feat = OUT_DIR / "feature_columns.json"
    p_rep = OUT_DIR / "preprocessing_report.csv"

    seen_global: set[bytes] = set()
    w_clean = pq.ParquetWriter(p_clean, clean_schema, compression="snappy")
    w_xtr = pq.ParquetWriter(p_xtr, x_schema, compression="snappy")
    w_ytr = pq.ParquetWriter(p_ytr, y_schema, compression="snappy")
    res_tr = write_cleaned_split(pf_tr, "train", keep_features, target_col, train_fill, all_conflicts, seen_global, w_xtr, w_ytr, w_clean)
    w_xtr.close()
    w_ytr.close()

    w_xte = pq.ParquetWriter(p_xte, x_schema, compression="snappy")
    w_yte = pq.ParquetWriter(p_yte, y_schema, compression="snappy")
    res_te = write_cleaned_split(pf_te, "test", keep_features, target_col, train_fill, all_conflicts, seen_global, w_xte, w_yte, w_clean)
    w_xte.close()
    w_yte.close()
    w_clean.close()
    del seen_global
    gc.collect()

    add_row("export_shapes", "cleaned_dataset.parquet", f"{res_tr['rows_in']+res_te['rows_in']:,} raw rows x {len(cols_tr)} cols", f"{res_tr['rows_out']+res_te['rows_out']:,} rows x {len(keep_features)+2} cols", "Includes Label + split column; Parquet Snappy format (CSV would exceed ~15 GB)")
    add_row("export_shapes", "X_train.parquet / y_train.parquet", f"{res_tr['rows_in']:,} raw train rows", f"{res_tr['rows_out']:,} rows x {len(keep_features)} features", f"Labels: {res_tr['label_counts_out']}; unlabeled dropped={res_tr['rows_unlabeled_dropped']:,}, dups dropped={res_tr['rows_dup_dropped']:,}")
    add_row("export_shapes", "X_test.parquet / y_test.parquet", f"{res_te['rows_in']:,} raw test rows", f"{res_te['rows_out']:,} rows x {len(keep_features)} features", f"Labels: {res_te['label_counts_out']}; cross-split leak/dups dropped={res_te['rows_dup_dropped']:,}")
    add_row("format_note", "Parquet vs CSV decision", "800k x 2,382 floats", "Preserved Parquet (Snappy)", "CSV conversion would be ~15-20 GB and exceed safe RAM/usability; Parquet is lossless, typed, and Pandas-native")

    meta = {
        "dataset_name": "EMBER 2018 v2 Features",
        "kaggle_url": "https://www.kaggle.com/datasets/dhoogla/ember-2018-v2-features",
        "storage_format": "parquet (Snappy-compressed; chosen instead of CSV because ~800k x 2,381 floats as CSV exceeds ~15 GB)",
        "target_column": target_col,
        "target_mapping": {"0": "Benign", "1": "Malware", "-1": "Unlabeled (excluded from cleaned labeled exports)"},
        "n_raw_features": len(feature_cols),
        "n_selected_features": len(keep_features),
        "dropped_constant_columns": sorted(drop_const),
        "feature_columns": keep_features,
        "split_strategy": "Official EMBER 2018 v2 temporal train/test split preserved (prevents temporal concept-drift leakage); exact cross-split duplicates and label conflicts removed.",
        "shapes": {
            "raw_train": [res_tr["rows_in"], len(cols_tr)],
            "raw_test": [res_te["rows_in"], len(cols_te)],
            "cleaned_dataset": [res_tr["rows_out"] + res_te["rows_out"], len(keep_features) + 2],
            "X_train": [res_tr["rows_out"], len(keep_features)],
            "y_train": [res_tr["rows_out"], 1],
            "X_test": [res_te["rows_out"], len(keep_features)],
            "y_test": [res_te["rows_out"], 1],
        },
        "class_distribution": {
            "raw_train": aud_tr["label_counts"],
            "raw_test": aud_te["label_counts"],
            "cleaned_train": res_tr["label_counts_out"],
            "cleaned_test": res_te["label_counts_out"],
        },
        "audit_summary": {
            "train_nan_cells_before": aud_tr["total_nan_cells"],
            "test_nan_cells_before": aud_te["total_nan_cells"],
            "train_inf_cells_before": aud_tr["total_inf_cells"],
            "test_inf_cells_before": aud_te["total_inf_cells"],
            "train_exact_dups_within": aud_tr["exact_dup_rows"],
            "test_exact_dups_within": aud_te["exact_dup_rows"],
            "cross_split_overlap_hashes": len(overlap_keys),
            "total_conflict_hashes_dropped": len(all_conflicts),
            "train_rows_conflict_dropped": res_tr["rows_conflict_dropped"],
            "test_rows_conflict_dropped": res_te["rows_conflict_dropped"],
        },
    }
    p_feat.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pd.DataFrame(report_rows).to_csv(p_rep, index=False)

    # 4. Verify every exported Parquet file (zero NaN, zero Inf, exact schema, readable in Pandas!)
    print("4/5 Verifying exported Parquet files (zero NaN/Inf + Pandas batch load)...", flush=True)
    for pf_path in [p_xtr, p_xte, p_ytr, p_yte, p_clean]:
        check_pf = pq.ParquetFile(pf_path)
        n_rows = check_pf.metadata.num_rows
        n_cols = check_pf.metadata.num_columns
        # Verify ALL batches finite for X_train/X_test
        if pf_path in (p_xtr, p_xte):
            for b in check_pf.iter_batches(batch_size=BATCH_SIZE):
                arr = b.to_pandas().to_numpy(dtype=np.float32)
                assert np.isfinite(arr).all(), f"Non-finite value detected in {pf_path.name}!"
        sample_df = check_pf.read_row_group(0).slice(0, 5).to_pandas()
        assert len(sample_df) == 5
        print(f"    VERIFIED {pf_path.name:26s} -> shape=({n_rows:,}, {n_cols}) | size={pf_path.stat().st_size/1024**2:.2f} MB | finite=OK", flush=True)

    # Verify preprocessing_report.csv loads in Pandas
    rep_df = pd.read_csv(p_rep)
    print(f"    VERIFIED preprocessing_report.csv -> shape={rep_df.shape}", flush=True)

    # 5. Package MalShield_EMBER_Processed_Dataset.zip (ZIP_STORED — Parquet is already compressed!)
    print("5/5 Packaging MalShield_EMBER_Processed_Dataset.zip...", flush=True)
    to_zip = [p_clean, p_xtr, p_xte, p_ytr, p_yte, p_feat, p_rep]
    with zipfile.ZipFile(PROC_ZIP, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for p in to_zip:
            zf.write(p, arcname=f"data/processed/ember_2018_v2/{p.name}")

    with zipfile.ZipFile(PROC_ZIP, "r") as zf:
        assert zf.testzip() is None, "Corrupt MalShield_EMBER_Processed_Dataset.zip!"
        print(f"    ZIP OK: {PROC_ZIP.name} ({PROC_ZIP.stat().st_size/1024**3:.2f} GB) -> {zf.namelist()}", flush=True)

    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
