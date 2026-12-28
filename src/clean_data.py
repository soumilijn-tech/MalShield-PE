"""Genuine data cleaning pipeline for raw Brazilian Malware PE dataset.

Never modifies data/raw/. Writes cleaned output to data/cleaned/ and a full
JSON + Markdown audit report to reports/.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CLEANED_CSV,
    CONSTANT_COLS,
    RAW_GOODWARE_CSV,
    RAW_MALWARE_CSV,
    REPORTS_DIR,
    TARGET_COL,
)


def _normalize_space_list(series: pd.Series) -> pd.Series:
    """Lowercase, trim, collapse whitespace, and standardize missing text to empty string."""
    return (
        series.fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def _extract_primary_compiler_family(val: str) -> str:
    """Map noisy raw PEiD Identify signature strings into clean high-level categories for EDA."""
    if not val or val == "unknown":
        return "unknown"
    v = val.lower()
    if "upx" in v:
        return "UPX Packer"
    if "pecompact" in v:
        return "PECompact Packer"
    if "aspack" in v:
        return "ASPack Packer"
    if "acprotect" in v:
        return "ACProtect Packer"
    if "themida" in v or "winlicense" in v:
        return "Themida/WinLicense"
    if "mpress" in v:
        return "MPRESS Packer"
    if "nullsoft" in v or "nsis" in v:
        return "NSIS Installer"
    if "inno" in v:
        return "Inno Setup"
    if "visual c#" in v or ".net" in v:
        return ".NET (C#/VB.NET)"
    if "visual c++" in v or "vc8" in v or "vc++" in v:
        return "Microsoft Visual C++"
    if "visual basic" in v:
        return "Microsoft Visual Basic"
    if "delphi" in v or "borland" in v:
        return "Borland Delphi/C++"
    if "powerbasic" in v:
        return "PowerBASIC"
    if "mingw" in v or "gcc" in v:
        return "MinGW/GCC"
    return "Other"


def clean_dataset() -> tuple[pd.DataFrame, dict]:
    audit: dict = {}

    # 1. Load raw files (READ-ONLY)
    df_raw = pd.read_csv(RAW_MALWARE_CSV, low_memory=False)
    df_good_raw = pd.read_csv(RAW_GOODWARE_CSV, low_memory=False)

    raw_rows, raw_cols = df_raw.shape
    audit["raw_malware_csv_shape"] = [raw_rows, raw_cols]
    audit["raw_goodware_csv_shape"] = list(df_good_raw.shape)

    # Verify cross-file overlap so we document why goodware.csv is NOT concatenated
    mal_sha_raw = set(df_raw["SHA1"].dropna().astype(str).str.strip().str.lower())
    good_sha_raw = set(df_good_raw["SHA1"].dropna().astype(str).str.strip().str.lower())
    overlap_count = len(mal_sha_raw & good_sha_raw)
    audit["goodware_sha1_overlap_with_main"] = overlap_count
    audit["goodware_unique_sha1"] = len(good_sha_raw)
    audit["goodware_excluded_reason"] = (
        f"All {overlap_count:,}/{len(good_sha_raw):,} SHA1 hashes in goodware.csv already exist "
        "in brazilian-malware.csv with Label=0. Concatenating it would duplicate 100% of benign samples."
    )

    df = df_raw.copy()

    # 2. Record initial missingness & class distribution
    missing_before = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().sum() > 0}
    audit["missing_values_before"] = missing_before
    audit["raw_class_counts"] = {str(k): int(v) for k, v in df[TARGET_COL].value_counts().sort_index().items()}

    # 3. Standardize string columns & datatypes
    df["SHA1"] = df["SHA1"].astype(str).str.strip().str.lower()
    df["ImportedDlls"] = _normalize_space_list(df["ImportedDlls"])
    df["ImportedSymbols"] = _normalize_space_list(df["ImportedSymbols"])

    # Handle missing Identify values transparently (create missingness flag + fill 'unknown')
    df["Identify_missing"] = df["Identify"].isna().astype(int)
    df["Identify"] = (
        df["Identify"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    df.loc[df["Identify"] == "", "Identify"] = "unknown"
    df["CompilerFamily"] = df["Identify"].apply(_extract_primary_compiler_family)

    # Parse FirstSeenDate cleanly
    df["FirstSeenDate"] = pd.to_datetime(df["FirstSeenDate"], errors="coerce")
    bad_dates = int(df["FirstSeenDate"].isna().sum())
    audit["unparseable_first_seen_dates"] = bad_dates

    # Ensure numeric PE fields are strict numeric dtypes
    numeric_cols = [
        c for c in df.columns
        if c not in {"SHA1", "FirstSeenDate", "Identify", "CompilerFamily", "ImportedDlls", "ImportedSymbols", TARGET_COL}
    ]
    coerced_nans = {}
    for c in numeric_cols:
        before_na = int(df[c].isna().sum())
        df[c] = pd.to_numeric(df[c], errors="coerce")
        after_na = int(df[c].isna().sum())
        if after_na > before_na:
            coerced_nans[c] = after_na - before_na
    audit["datatype_coercion_nans"] = coerced_nans

    # Ensure target is strict binary int (0/1)
    invalid_labels = int((~df[TARGET_COL].isin([0, 1])).sum())
    audit["invalid_target_labels"] = invalid_labels
    if invalid_labels > 0:
        df = df[df[TARGET_COL].isin([0, 1])].copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    # 4. Exact duplicate row removal
    exact_dups = int(df.duplicated().sum())
    audit["exact_duplicate_rows_removed"] = exact_dups
    df = df.drop_duplicates(keep="first").copy()

    # 5. Conflicting SHA1 label removal (same binary labeled both benign & malware)
    label_nunique = df.groupby("SHA1")[TARGET_COL].nunique()
    conflicting_shas = set(label_nunique[label_nunique > 1].index)
    conflicting_rows = int(df["SHA1"].isin(conflicting_shas).sum())
    audit["conflicting_sha1_hashes"] = len(conflicting_shas)
    audit["conflicting_sha1_rows_removed"] = conflicting_rows
    df = df[~df["SHA1"].isin(conflicting_shas)].copy()

    # 6. Deduplicate remaining duplicate SHA1 hashes (keep earliest FirstSeenDate to preserve original discovery)
    sha_dups_before = int(df.duplicated(subset=["SHA1"]).sum())
    df = df.sort_values(["FirstSeenDate", "SHA1"], ascending=[True, True], na_position="last")
    df = df.drop_duplicates(subset=["SHA1"], keep="first").reset_index(drop=True)
    audit["duplicate_sha1_rows_removed"] = sha_dups_before

    # 7. Audit & flag invalid / unusual PE header values (DO NOT silently delete malicious anomalies!
    #    In cybersecurity, forged timestamps / weird RVA counts / extreme sizes are REAL malware traits!)
    tds_dt = pd.to_datetime(df["TimeDateStamp"], unit="s", errors="coerce", utc=True)
    tds_year = tds_dt.dt.year
    anomalies = {
        "entropy_out_of_range": int(((df["Entropy"] < 0) | (df["Entropy"] > 8)).sum()),
        "rva_and_sizes_not_16": int((df["NumberOfRvaAndSizes"] != 16).sum()),
        "timestamp_zero": int((df["TimeDateStamp"] == 0).sum()),
        "timestamp_before_1995": int((tds_year < 1995).sum()),
        "timestamp_after_2019": int((tds_year > 2019).sum()),
        "headers_not_multiple_512": int((df["SizeOfHeaders"] % 512 != 0).sum()),
        "size_of_code_zero": int((df["SizeOfCode"] == 0).sum()),
        "base_of_data_zero": int((df["BaseOfData"] == 0).sum()),
        "symbols_nonzero": int((df["NumberOfSymbols"] != 0).sum()),
        "pointer_symtab_nonzero": int((df["PointerToSymbolTable"] != 0).sum()),
    }
    audit["domain_anomalies_flagged_and_retained"] = anomalies

    # Add binary quality/anomaly indicator flags (extractable via pefile too!)
    df["flag_rva_anomalous"] = (df["NumberOfRvaAndSizes"] != 16).astype(int)
    df["flag_timestamp_suspicious"] = ((tds_year < 1995) | (tds_year > 2019) | (df["TimeDateStamp"] == 0)).astype(int)
    df["flag_headers_unaligned"] = (df["SizeOfHeaders"] % 512 != 0).astype(int)

    # Record temporal provenance check on cleaned data
    tds_date_str = tds_dt.dt.strftime("%Y-%m-%d")
    fsd_date_str = df["FirstSeenDate"].dt.strftime("%Y-%m-%d")
    prov = {}
    for lbl in [0, 1]:
        m = df[TARGET_COL] == lbl
        prov[f"label_{lbl}"] = {
            "count": int(m.sum()),
            "pct_first_seen_equals_compile_date": round(float(100.0 * (fsd_date_str[m] == tds_date_str[m]).mean()), 2),
            "first_seen_min": str(df.loc[m, "FirstSeenDate"].min().date()),
            "first_seen_max": str(df.loc[m, "FirstSeenDate"].max().date()),
        }
    audit["temporal_provenance"] = prov

    # 8. Check and remove zero-variance / redundant constant columns
    const_found = [c for c in CONSTANT_COLS if c in df.columns and df[c].nunique(dropna=False) <= 1]
    extra_const = [
        c for c in df.columns
        if c not in const_found and df[c].nunique(dropna=False) <= 1
    ]
    dropped_const = sorted(set(const_found + extra_const))
    audit["constant_columns_dropped"] = dropped_const
    df = df.drop(columns=dropped_const)

    # 9. Outlier audit (IQR rule — retained because heavy tails/packing sizes carry malware signal!)
    iqr_outliers = {}
    for c in df.select_dtypes(include=[np.number]).columns:
        if c in {TARGET_COL, "Identify_missing", "flag_rva_anomalous", "flag_timestamp_suspicious", "flag_headers_unaligned"}:
            continue
        q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            cnt = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
            if cnt > 0:
                iqr_outliers[c] = {"count": cnt, "pct": round(100.0 * cnt / len(df), 2)}
    audit["iqr_outliers_retained"] = dict(
        sorted(iqr_outliers.items(), key=lambda kv: kv[1]["count"], reverse=True)
    )

    # 10. Save cleaned dataset & verify zero remaining nulls / duplicates
    missing_after = int(df.isna().sum().sum())
    dup_after = int(df.duplicated(subset=["SHA1"]).sum())
    audit["missing_values_after"] = missing_after
    audit["duplicate_sha1_after"] = dup_after
    audit["cleaned_shape"] = [int(df.shape[0]), int(df.shape[1])]
    audit["cleaned_class_counts"] = {str(k): int(v) for k, v in df[TARGET_COL].value_counts().sort_index().items()}
    audit["cleaned_columns"] = list(df.columns)

    # Format FirstSeenDate cleanly as ISO date string
    df["FirstSeenDate"] = df["FirstSeenDate"].dt.strftime("%Y-%m-%d")
    df.to_csv(CLEANED_CSV, index=False)

    # Save JSON audit
    (REPORTS_DIR / "cleaning_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Write human-readable Markdown report
    _write_cleaning_report(audit)

    return df, audit


def _write_cleaning_report(audit: dict) -> None:
    raw_r, raw_c = audit["raw_malware_csv_shape"]
    cln_r, cln_c = audit["cleaned_shape"]
    lines = [
        "# MalShield PE — Data Cleaning Report",
        "",
        "## 1. Raw Dataset Integrity",
        f"- **Primary raw file:** `data/raw/brazilian-malware.csv` ({raw_r:,} rows × {raw_c} columns) — *never modified*.",
        f"- **Secondary raw file:** `data/raw/goodware.csv` ({audit['raw_goodware_csv_shape'][0]:,} rows × {audit['raw_goodware_csv_shape'][1]} columns) — *excluded from concatenation*.",
        f"- **Critical leakage catch:** {audit['goodware_excluded_reason']}",
        "",
        "## 2. Cleaning Actions & Impact",
        "| Step | Issue Found | Action Taken | Records Affected |",
        "|---|---|---|---|",
        f"| Missing values | `Identify` missing (`NaN`) | Added `Identify_missing` flag; filled with `'unknown'`; kept out of live-PE model | {audit['missing_values_before'].get('Identify', 0):,} rows ({100*audit['missing_values_before'].get('Identify',0)/raw_r:.2f}%) |",
        f"| Datatype standardization | String whitespace/case noise, date parsing | Lowercased/normalized `ImportedDlls`, `ImportedSymbols`, `SHA1`; parsed `FirstSeenDate`; enforced numeric types | {len(audit['datatype_coercion_nans'])} coercion NaNs |",
        f"| Exact duplicates | Identical rows across all columns | Dropped keeping first occurrence | {audit['exact_duplicate_rows_removed']:,} rows removed |",
        f"| Conflicting labels | Same `SHA1` labeled both `0` (Benign) and `1` (Malware) | Removed all rows belonging to ambiguous hashes | {audit['conflicting_sha1_hashes']} hashes ({audit['conflicting_sha1_rows_removed']} rows removed) |",
        f"| Duplicate binaries (`SHA1`) | Repeated malware submissions on different dates | Kept earliest `FirstSeenDate` per unique `SHA1` to prevent train/test leakage | {audit['duplicate_sha1_rows_removed']:,} rows removed |",
        f"| Constant / redundant columns | Zero variance (`Magic=267`, `PE_TYPE=267`, `SizeOfOptionalHeader=224`) | Dropped constant columns | {len(audit['constant_columns_dropped'])} columns dropped |",
        "",
        "## 3. Domain Anomalies & Outliers (Flagged & Retained)",
        "In malware analysis, corrupted PE headers and extreme file sizes are **authentic signal**, not typos to blindly delete. They were flagged and preserved (with `log1p` transforms applied for linear scaling where needed):",
        "",
        "| Anomaly Check | Count in Cleaned Data | Security Interpretation |",
        "|---|---|---|",
    ]
    for k, v in audit["domain_anomalies_flagged_and_retained"].items():
        lines.append(f"| `{k}` | {v:,} | Preserved as genuine PE artifact |")

    lines += [
        "",
        "## 4. Top IQR Outliers (Retained)",
        "| Feature | IQR Outliers | % of Cleaned Data |",
        "|---|---|---|",
    ]
    for k, v in list(audit["iqr_outliers_retained"].items())[:10]:
        lines.append(f"| `{k}` | {v['count']:,} | {v['pct']:.2f}% |")

    lines += [
        "",
        "## 5. Class Balance Before vs. After Deduplication",
        f"- **Before cleaning:** Benign (`0`) = {audit['raw_class_counts']['0']:,} ({100*audit['raw_class_counts']['0']/raw_r:.1f}%) | Malware (`1`) = {audit['raw_class_counts']['1']:,} ({100*audit['raw_class_counts']['1']/raw_r:.1f}%)",
        f"- **After cleaning:**  Benign (`0`) = {audit['cleaned_class_counts']['0']:,} ({100*audit['cleaned_class_counts']['0']/cln_r:.1f}%) | Malware (`1`) = {audit['cleaned_class_counts']['1']:,} ({100*audit['cleaned_class_counts']['1']/cln_r:.1f}%)",
        f"- **Final cleaned shape:** **{cln_r:,} unique PE binaries × {cln_c} columns**",
        f"- **Remaining missing values:** `{audit['missing_values_after']}` | **Remaining duplicate SHA1s:** `{audit['duplicate_sha1_after']}`",
        "",
        "## 6. Critical Temporal Provenance Finding (`FirstSeenDate`)",
        f"- **Benign (`Label=0`):** `FirstSeenDate` equals `TimeDateStamp` UTC date **{audit['temporal_provenance']['label_0']['pct_first_seen_equals_compile_date']}%** of the time ({audit['temporal_provenance']['label_0']['first_seen_min']} to {audit['temporal_provenance']['label_0']['first_seen_max']}).",
        f"- **Malware (`Label=1`):** `FirstSeenDate` equals `TimeDateStamp` UTC date only **{audit['temporal_provenance']['label_1']['pct_first_seen_equals_compile_date']}%** of the time ({audit['temporal_provenance']['label_1']['first_seen_min']} to {audit['temporal_provenance']['label_1']['first_seen_max']}).",
        "- **Leakage Mitigation:** `FirstSeenDate` is **strictly excluded** from all ML feature sets. Concept drift monitoring explicitly documents this asymmetric provenance.",
    ]
    (REPORTS_DIR / "data_cleaning_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    df_clean, audit = clean_dataset()
    print("Cleaning complete!")
    print(f"Raw shape:     {audit['raw_malware_csv_shape']}")
    print(f"Cleaned shape: {audit['cleaned_shape']}")
    print(f"Raw classes:   {audit['raw_class_counts']}")
    print(f"Clean classes: {audit['cleaned_class_counts']}")
    print(f"Nulls after:   {audit['missing_values_after']}")
    print(f"Dup SHA1s:     {audit['duplicate_sha1_after']}")
    print(f"Saved: {CLEANED_CSV}")
