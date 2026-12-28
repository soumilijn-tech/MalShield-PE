# MalShield PE — Final Independent Dataset Audit (EMBER 2018 v2)

**Audit Status:** ✅ **PASSED (No Datasets Modified or Recreated)**  
**Source Dataset:** [`dhoogla/ember-2018-v2-features`](https://www.kaggle.com/datasets/dhoogla/ember-2018-v2-features)  
**Audit Method:** Independent read-only PyArrow streaming scan directly against saved Parquet files and ZIP archives on disk (no reliance on prior summary logs).

---

## 1. Actual `Label` Values & Meanings

| File | Column | Dtype | Unique Values Present | Meaning |
|---|---|---|---|---|
| `data/raw/train_ember_2018_v2_features.parquet` | `Label` | `float32` (`float`) | `-1`, `0`, `1` | `-1` = Unlabeled, `0` = Benign, `1` = Malware |
| `data/raw/test_ember_2018_v2_features.parquet` | `Label` | `float32` (`float`) | `0`, `1` | `0` = Benign, `1` = Malware |
| `data/processed/ember_2018_v2/y_train.parquet` | `Label` | `int8` | `0`, `1` | `0` = Benign, `1` = Malware *(unlabeled `-1` excluded)* |
| `data/processed/ember_2018_v2/y_test.parquet` | `Label` | `int8` | `0`, `1` | `0` = Benign, `1` = Malware |
| `data/processed/ember_2018_v2/cleaned_dataset.parquet` | `Label` | `int8` | `0`, `1` | `0` = Benign, `1` = Malware *(plus `split`: `'train'`/`'test'`)* |

- **Target nulls (`NaN`):** `0` in raw train, `0` in raw test, `0` in `y_train.parquet`, `0` in `y_test.parquet`.

---

## 2. Benign & Malicious Sample Counts (Raw vs. Cleaned vs. Train/Test)

| Dataset | Total Rows | Benign (`0`) | Malware (`1`) | Unlabeled (`-1`) | Class Balance (`0` / `1`) |
|---|---|---|---|---|---|
| **Raw Train** | `799,912` | `299,991` | `299,929` | `199,992` | `50.01%` / `49.99%` *(among labeled)* |
| **Raw Test** | `199,956` | `99,985` | `99,971` | `0` | `50.00%` / `50.00%` |
| **Raw Combined** | `999,868` | `399,976` | `399,900` | `199,992` | `50.00%` / `50.00%` *(among labeled)* |
| **Processed `X_train` / `y_train`** | `599,920` | `299,991` | `299,929` | `0` | `50.01%` / `49.99%` |
| **Processed `X_test` / `y_test`** | `199,939` | `99,982` | `99,957` | `0` | `50.01%` / `49.99%` |
| **Processed `cleaned_dataset.parquet`** | `799,859` | `399,973` | `399,886` | `0` | `50.01%` / `49.99%` |

*(Difference between raw test and processed test: `17` cross-split duplicate rows removed — `3` benign and `14` malware.)*

---

## 3. Original EMBER Train/Test Split Preservation & Leakage Check

- **Original temporal split preserved:** `cleaned_dataset.parquet` contains `split='train'` (`599,920` rows) and `split='test'` (`199,939` rows), matching the official EMBER 2018 v2 train/test partition rather than re-randomizing across time.
- **Independent 128-bit row-hash audit executed directly on saved `X_train.parquet` and `X_test.parquet`:**
  - Internal duplicate rows inside `X_train.parquet`: **`0`** (`0` label conflicts)
  - Internal duplicate rows inside `X_test.parquet`: **`0`**
  - Cross-split identical rows between `X_train.parquet` and `X_test.parquet`: **`0`** (`0` label conflicts)
- **Result:** ✅ **Zero duplicate or cross-split feature leakage detected.**

---

## 4. Why the Processed Feature Count Is `2,342` Instead of `2,382`

Exact arithmetic breakdown:
- Raw Parquet total columns: **`2,382`**
  - Minus **`1`** target column (`Label`) → **`2,381`** raw feature columns (`F1`–`F2381`)
  - Minus **`39`** zero-variance constant columns (identified strictly on `raw_train`) → **`2,342`** processed feature columns

All **39 dropped constant columns** (verified `min == max == 0.0` in sampled audit check; zero of them varied in `raw_test`):
```text
F628, F637, F639, F649, F651, F653, F660, F664, F667, F668,
F670, F671, F673, F675, F676, F677, F895, F897, F899, F900,
F901, F905, F906, F909, F910, F911, F913, F918, F920, F921,
F923, F924, F925, F927, F932, F933, F935, F937, F938
```
- **Independent check:** `raw_test` had `40` constant columns total, and **0** of the `39` train-dropped columns varied in `raw_test` (`dropped_but_varying_in_test = []`). The 1 extra column constant only in `test` was **intentionally retained** because feature selection was fit on **train only**.

---

## 5. Actual Missing Values, Duplicates, Invalid Values & Outliers Before Cleaning

| Check | Raw Train (`799,912 × 2,381`) | Raw Test (`199,956 × 2,381`) | Processed (`X_train` / `X_test`) |
|---|---|---|---|
| **Missing values (`NaN` in features)** | **`0`** | **`0`** | **`0`** / **`0`** |
| **Missing values (`NaN` in `Label`)** | **`0`** | **`0`** | **`0`** / **`0`** |
| **Infinite values (`inf`/`-inf`)** | **`0`** | **`0`** | **`0`** / **`0`** |
| **Feature dtypes** | `float32` (`float`) | `float32` (`float`) | `float32` (`float`) |
| **Exact duplicates (within split)** | `44` *(all involving `-1` conflicts)* | `0` | **`0`** / **`0`** |
| **Cross-split overlapping hashes** | `20` hashes (`3` unlabeled, `17` labeled) | — | **`0`** *(17 labeled dropped from test)* |
| **Duplicate non-constant columns** | `0` *(from preprocessing report)* | `0` | Audited — none dropped |
| **IQR outliers (first `10,000` train rows)** | `659 / 2,381` cols (`548,287` cells) | Not dropped | **Retained** *(valid heavy-tailed PE byte histograms/sizes)* |

---

## 6. Target / Label Leakage Check in `X_train` and `X_test`

- Scanned all `2,342` column names in both `X_train.parquet` and `X_test.parquet` for substrings `label`, `target`, `class`, `split`, `malware`, `benign`, `sha`, `hash`, `date`, `time`.
- **Result:** `[]` — **zero** target, label, split, identifier, or timestamp columns exist in `X_train.parquet` or `X_test.parquet`.
- `Label` and `split` exist only inside `cleaned_dataset.parquet` (and `Label` alone in `y_train.parquet` / `y_test.parquet`).

---

## 7. Confirmation That Transformations Were Fitted Only on Training Data

- **Constant-column removal:** Computed strictly from `train` (`39` cols); applied identically to `test` (`dropped_but_varying_in_test = []`).
- **Imputation fill values:** Computed strictly from `train` column means (note: raw data actually had `0` NaN and `0` Inf cells, so zero cells required imputation).
- **Duplicate/conflict resolution:** First occurrence retained in `train`; any exact match appearing in `test` was removed from `test` only.

---

## 8. Train/Test Feature Compatibility & Model Input Schema

- **Internal EMBER compatibility:** ✅ `list(X_train.columns) == list(X_test.columns) == feature_columns.json["feature_columns"]` (`True` — exact order across all `2,342` `float32` columns).
- **Compatibility with existing `models/best_model.joblib`:** ❌ **Incompatible (expected).**
  - Existing `models/best_model.joblib` expects **`80` features** (Brazilian Malware PE32 schema).
  - EMBER `X_train.parquet` / `X_test.parquet` contain **`2,342` features** (EMBER 2018 v2 LIEF vector schema).
  - **Action required when approved:** Train a **new, dedicated EMBER 2018 v2 model** (e.g., memory-safe LightGBM / XGBoost using `float32` or chunked/subsample training appropriate for `7.73 GB` total system RAM) — do not feed EMBER vectors into the 80-feature model, and note that raw `.exe` upload for an EMBER model would require the legacy `LIEF 0.9.0` EMBER v2 feature extractor (unavailable/incompatible on Python 3.13 without legacy wheels).

---

## 9. Independent ZIP Archive Verification

| Archive | Size | `testzip()` Result | Entries |
|---|---|---|---|
| `MalShield_EMBER_Raw_Dataset.zip` | `2,397,694,192` bytes (`2.233 GB`) | `None` (**OK**) | `2` (`test_ember_2018_v2_features.parquet`: `564,867,763` B; `train_ember_2018_v2_features.parquet`: `2,093,682,367` B) |
| `MalShield_EMBER_Processed_Dataset.zip` | `4,770,606,504` bytes (`4.443 GB`) | `None` (**OK**) | `7` (`cleaned_dataset.parquet`, `X_train.parquet`, `X_test.parquet`, `y_train.parquet`, `y_test.parquet`, `feature_columns.json`, `preprocessing_report.csv`) |

*(Note: `MalShield_EMBER_Processed_Dataset.zip` uses `ZIP_STORED` because Parquet files are already Snappy-compressed internally.)*

---

## 10. Overall Audit Verdict

**READY FOR MODEL TRAINING — Awaiting User Approval.**  
Recommended next step once approved: train a **dedicated memory-safe LightGBM (and optional XGBoost / SGD Logistic Regression)** baseline on `data/processed/ember_2018_v2/` without modifying or overwriting the existing 80-feature Brazilian Malware artifacts. Because system RAM is **`7.73 GB` (~2 GB free)**, full in-memory training of `599,920 × 2,342` `float32` (`~5.6 GB`) requires either a **stratified subsample / chunked SGD + LightGBM `Dataset` from binary/batch** or training on Google Colab / Kaggle GPU with `16–32 GB` RAM.
