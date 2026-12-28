# MalShield PE — Data Cleaning Report

## 1. Raw Dataset Integrity
- **Primary raw file:** `data/raw/brazilian-malware.csv` (50,181 rows × 28 columns) — *never modified*.
- **Secondary raw file:** `data/raw/goodware.csv` (21,116 rows × 29 columns) — *excluded from concatenation*.
- **Critical leakage catch:** All 21,116/21,116 SHA1 hashes in goodware.csv already exist in brazilian-malware.csv with Label=0. Concatenating it would duplicate 100% of benign samples.

## 2. Cleaning Actions & Impact
| Step | Issue Found | Action Taken | Records Affected |
|---|---|---|---|
| Missing values | `Identify` missing (`NaN`) | Added `Identify_missing` flag; filled with `'unknown'`; kept out of live-PE model | 14,223 rows (28.34%) |
| Datatype standardization | String whitespace/case noise, date parsing | Lowercased/normalized `ImportedDlls`, `ImportedSymbols`, `SHA1`; parsed `FirstSeenDate`; enforced numeric types | 0 coercion NaNs |
| Exact duplicates | Identical rows across all columns | Dropped keeping first occurrence | 2,480 rows removed |
| Conflicting labels | Same `SHA1` labeled both `0` (Benign) and `1` (Malware) | Removed all rows belonging to ambiguous hashes | 18 hashes (48 rows removed) |
| Duplicate binaries (`SHA1`) | Repeated malware submissions on different dates | Kept earliest `FirstSeenDate` per unique `SHA1` to prevent train/test leakage | 4,260 rows removed |
| Constant / redundant columns | Zero variance (`Magic=267`, `PE_TYPE=267`, `SizeOfOptionalHeader=224`) | Dropped constant columns | 3 columns dropped |

## 3. Domain Anomalies & Outliers (Flagged & Retained)
In malware analysis, corrupted PE headers and extreme file sizes are **authentic signal**, not typos to blindly delete. They were flagged and preserved (with `log1p` transforms applied for linear scaling where needed):

| Anomaly Check | Count in Cleaned Data | Security Interpretation |
|---|---|---|
| `entropy_out_of_range` | 0 | Preserved as genuine PE artifact |
| `rva_and_sizes_not_16` | 43 | Preserved as genuine PE artifact |
| `timestamp_zero` | 32 | Preserved as genuine PE artifact |
| `timestamp_before_1995` | 9,100 | Preserved as genuine PE artifact |
| `timestamp_after_2019` | 18 | Preserved as genuine PE artifact |
| `headers_not_multiple_512` | 103 | Preserved as genuine PE artifact |
| `size_of_code_zero` | 143 | Preserved as genuine PE artifact |
| `base_of_data_zero` | 126 | Preserved as genuine PE artifact |
| `symbols_nonzero` | 159 | Preserved as genuine PE artifact |
| `pointer_symtab_nonzero` | 184 | Preserved as genuine PE artifact |

## 4. Top IQR Outliers (Retained)
| Feature | IQR Outliers | % of Cleaned Data |
|---|---|---|
| `TimeDateStamp` | 9,214 | 21.23% |
| `Size` | 5,945 | 13.70% |
| `SizeOfInitializedData` | 5,595 | 12.89% |
| `SizeOfImage` | 5,475 | 12.62% |
| `SizeOfCode` | 4,750 | 10.95% |
| `BaseOfData` | 4,698 | 10.83% |
| `ImageBase` | 3,776 | 8.70% |
| `Entropy` | 791 | 1.82% |
| `NumberOfSections` | 88 | 0.20% |

## 5. Class Balance Before vs. After Deduplication
- **Before cleaning:** Benign (`0`) = 21,116 (42.1%) | Malware (`1`) = 29,065 (57.9%)
- **After cleaning:**  Benign (`0`) = 21,098 (48.6%) | Malware (`1`) = 22,295 (51.4%)
- **Final cleaned shape:** **43,393 unique PE binaries × 30 columns**
- **Remaining missing values:** `0` | **Remaining duplicate SHA1s:** `0`

## 6. Critical Temporal Provenance Finding (`FirstSeenDate`)
- **Benign (`Label=0`):** `FirstSeenDate` equals `TimeDateStamp` UTC date **100.0%** of the time (1970-01-01 to 2100-02-26).
- **Malware (`Label=1`):** `FirstSeenDate` equals `TimeDateStamp` UTC date only **14.74%** of the time (2013-01-02 to 2019-07-08).
- **Leakage Mitigation:** `FirstSeenDate` is **strictly excluded** from all ML feature sets. Concept drift monitoring explicitly documents this asymmetric provenance.