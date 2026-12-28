"""Deep read-only inspection of the raw Kaggle Brazilian Malware + Goodware CSVs."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\LENOVO\.gemini\antigravity\scratch\MalShield-PE")
RAW_DIR = BASE / "data" / "raw"
REPORTS_DIR = BASE / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def inspect_csv(path: Path, name: str) -> pd.DataFrame:
    print("\n" + "=" * 80)
    print(f"FILE: {name} ({path.stat().st_size / (1024*1024):.2f} MB)")
    print("=" * 80)
    df = pd.read_csv(path, low_memory=False)
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} cols")
    print("Columns:")
    for i, c in enumerate(df.columns, 1):
        nn = int(df[c].notna().sum())
        miss = int(df[c].isna().sum())
        mpct = 100.0 * miss / len(df)
        nunq = int(df[c].nunique(dropna=True))
        print(f"  {i:2d}. {c:35s} | dtype={str(df[c].dtype):10s} | non_null={nn:6,d} | missing={miss:6,d} ({mpct:5.2f}%) | nunique={nunq:,d}")

    print(f"\nExact duplicate rows: {int(df.duplicated().sum()):,}")
    for hcol in ["SHA1", "SHA256", "MD5"]:
        if hcol in df.columns:
            print(f"Duplicate {hcol} values (non-null): {int(df[df[hcol].notna()].duplicated(subset=[hcol]).sum()):,}")

    # Sample values for object columns
    print("\nSample values for non-numeric columns:")
    for c in df.columns:
        if df[c].dtype == "object" or str(df[c].dtype) == "str":
            vals = df[c].dropna().astype(str).head(2).tolist()
            vals = [v[:120] + ("..." if len(v) > 120 else "") for v in vals]
            print(f"  {c}: {vals}")

    # Check label-like columns
    for cand in ["Label", "label", "Malware", "malware", "Class", "class", "target"]:
        if cand in df.columns:
            print(f"\nValue counts for '{cand}':")
            print(df[cand].value_counts(dropna=False).head(10).to_dict())

    # Check date-like columns
    for c in df.columns:
        if any(k in c.lower() for k in ["date", "time", "seen"]):
            s = df[c]
            print(f"\nTemporal field '{c}': missing={int(s.isna().sum()):,}, nunique={int(s.nunique(dropna=True)):,}")
            if pd.api.types.is_numeric_dtype(s):
                print(f"  min={s.min()}, max={s.max()}, median={s.median()}")
                # Check unix epoch interpretation
                dt = pd.to_datetime(s, unit="s", errors="coerce", utc=True)
                valid_yr = dt.dt.year.value_counts().sort_index()
                print(f"  year range (as unix sec): {dt.min()} to {dt.max()}")
                print(f"  years < 1995: {int((dt.dt.year < 1995).sum()):,}, years > 2026: {int((dt.dt.year > 2026).sum()):,}")
            else:
                dt = pd.to_datetime(s, errors="coerce")
                print(f"  parsed valid={int(dt.notna().sum()):,}, failed={int((s.notna() & dt.isna()).sum()):,}")
                print(f"  range: {dt.min()} to {dt.max()}")
                print(f"  year counts: {dt.dt.year.value_counts().sort_index().to_dict()}")

    return df


def main():
    mal_path = RAW_DIR / "brazilian-malware.csv"
    good_path = RAW_DIR / "goodware.csv"

    df_mal = inspect_csv(mal_path, "brazilian-malware.csv")
    df_good = inspect_csv(good_path, "goodware.csv")

    print("\n" + "=" * 80)
    print("SCHEMA COMPARISON")
    print("=" * 80)
    mal_cols = set(df_mal.columns)
    good_cols = set(df_good.columns)
    print("Only in brazilian-malware.csv:", sorted(mal_cols - good_cols))
    print("Only in goodware.csv:         ", sorted(good_cols - mal_cols))
    print("Common columns count:         ", len(mal_cols & good_cols))

    # Cross-file SHA1 overlap check
    if "SHA1" in mal_cols and "SHA1" in good_cols:
        mal_sha = set(df_mal["SHA1"].dropna().astype(str).str.strip().str.lower())
        good_sha = set(df_good["SHA1"].dropna().astype(str).str.strip().str.lower())
        overlap = mal_sha & good_sha
        print(f"Cross-file SHA1 overlap (label conflicts!): {len(overlap):,}")

    # Check mixed/weird values in numeric-like columns
    print("\n" + "=" * 80)
    print("NUMERIC QUALITY & ANOMALIES (Combined common cols)")
    print("=" * 80)
    common = [c for c in df_mal.columns if c in good_cols]
    df_m = df_mal[common].copy()
    df_g = df_good[common].copy()
    if "Label" not in common:
        df_m["__source_file__"] = "malware"
        df_g["__source_file__"] = "goodware"
    df_all = pd.concat([df_m, df_g], ignore_index=True)

    num_cols = df_all.select_dtypes(include=[np.number]).columns.tolist()
    for c in num_cols:
        s = df_all[c]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        out_cnt = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        neg_cnt = int((s < 0).sum())
        inf_cnt = int(np.isinf(s.dropna()).sum())
        zero_pct = 100.0 * (s == 0).sum() / len(s)
        print(
            f"  {c:32s} | min={s.min():15.4g} | med={s.median():12.4g} | max={s.max():15.4g} | "
            f"neg={neg_cnt:5d} | inf={inf_cnt:2d} | zero={zero_pct:5.1f}% | IQR_out={out_cnt:6,d}"
        )

    # Non-numeric columns with numbers or suspicious strings
    print("\nNon-numeric columns summary (combined):")
    for c in df_all.select_dtypes(exclude=[np.number]).columns:
        s = df_all[c]
        blank = int((s.dropna().astype(str).str.strip() == "").sum())
        print(f"  {c:32s} | dtype={str(s.dtype):10s} | miss={int(s.isna().sum()):6,d} | blank_str={blank:5d} | nunique={int(s.nunique(dropna=True)):,d}")

    summary = {
        "malware_shape": list(df_mal.shape),
        "goodware_shape": list(df_good.shape),
        "malware_only_cols": sorted(mal_cols - good_cols),
        "goodware_only_cols": sorted(good_cols - mal_cols),
        "common_cols": common,
        "malware_exact_dups": int(df_mal.duplicated().sum()),
        "goodware_exact_dups": int(df_good.duplicated().sum()),
    }
    (REPORTS_DIR / "raw_inspection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved raw_inspection_summary.json")


if __name__ == "__main__":
    main()
