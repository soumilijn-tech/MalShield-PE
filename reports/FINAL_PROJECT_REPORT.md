# MalShield PE — Final Project Report

**Project Title:** MalShield PE – An Explainable AI-Based Windows Malware Detection System with Concept Drift Analysis  
**Primary Benchmark Dataset:** [EMBER 2018 v2 Features (`dhoogla/ember-2018-v2-features`)](https://www.kaggle.com/datasets/dhoogla/ember-2018-v2-features)  
**Hardware Envelope:** `7.73 GB` total RAM (CPU-only, Windows)  
**Status:** Production-ready locally · GitHub-ready (`22.3 MB` tracked footprint) · Cloud deployment config verified (live deployment pending user GitHub push)

---

## 1. Executive Summary
MalShield PE delivers an end-to-end, leakage-free Windows PE malware detection and explainability system built on **999,868** raw EMBER 2018 v2 vectors (`2,382` columns). Through low-RAM streaming PyArrow preprocessing, out-of-core incremental training, validation-based hyperparameter tuning, exact SHAP `TreeExplainer` attributions, False Positive root-cause auditing, honest concept drift reporting, and an 8-page dark cybersecurity Streamlit web application, the final tuned **LightGBM** model achieves:

- **Test ROC-AUC:** **`0.9918`** *(evaluated across ALL `199,939` untouched test binaries)*
- **Test PR-AUC:** **`0.9928`**
- **Test F1-Score:** **`0.9588`** | **Accuracy:** **`95.87%`** | **Precision:** **`95.63%`** | **Recall:** **`96.12%`**
- **False Positive Rate (FPR @ 0.50):** **`4.39%`** (`4,391` / `99,982` benign test files)
- **TPR @ 0.1% FPR:** **`70.54%`** | **TPR @ 1.0% FPR:** **`90.11%`**

---

## 2. Dataset Audit & Preprocessing Highlights
- Full forensic audit: [final_dataset_audit.md](final_dataset_audit.md)
- Raw files SHA-256 verified byte-for-byte against the Kaggle API:
  - `train_ember_2018_v2_features.parquet`: `799,912 × 2,382` (`2,093,682,367` bytes)
  - `test_ember_2018_v2_features.parquet`: `199,956 × 2,382` (`564,867,763` bytes)
- **Cleaning actions (fit strictly on train):**
  - Dropped `199,992` unlabeled train rows (`Label = -1`) → `599,920` labeled train binaries.
  - Dropped `17` exact cross-split duplicate rows from `test` (`3` benign, `14` malware) → `199,939` untouched test binaries.
  - Dropped `39` train-constant zero-variance columns (`F628`..`F938`) → **`2,342`** exact `float32` features (`0` of those varied in `test`).
  - Verified **`0` NaNs**, **`0` infs**, **`0` internal duplicates**, **`0` cross-split overlaps**, and **`0` label/split columns** inside `X_train` and `X_test`.
  - Preserved Snappy-compressed Parquet format instead of ~15–20 GB CSV for RAM safety.

---

## 3. Model Comparison & Hyperparameter Tuning
Detailed report: [ember_model_comparison_report.md](ember_2018_v2/ember_model_comparison_report.md)

| Model | Training Set | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR | TPR @ 0.1% FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SGD Logistic Regression | `599,920` *(full)* | `0.8850` | `0.8996` | `0.8666` | `0.8828` | `0.9346` | `9.67%` | `0.00%` |
| Random Forest | `60,000` | `0.9188` | `0.9147` | `0.9236` | `0.9192` | `0.9788` | `8.61%` | `57.36%` |
| XGBoost (`hist`) | `60,000` | `0.9459` | `0.9360` | `0.9572` | `0.9465` | `0.9881` | `6.55%` | `60.51%` |
| LightGBM (baseline) | `60,000` | `0.9537` | `0.9478` | `0.9603` | `0.9540` | `0.9901` | `5.29%` | `68.78%` |
| **Tuned LightGBM ⭐** | **`75,000`** *(refit)* | **`0.9587`** | **`0.9563`** | **`0.9612`** | **`0.9588`** | **`0.9918`** | **`4.39%`** | **`70.54%`** |

Winning hyperparameters (selected strictly on the `15,000`-row validation split):
`n_estimators=600, num_leaves=127, learning_rate=0.04, colsample_bytree=0.4, subsample=0.85, min_child_samples=30`.

---

## 4. Explainability, False Positives & Concept Drift
- **SHAP (`TreeExplainer`, 1,000 test binaries):** Top individual drivers are `F2360` (Data Directories, `0.697`), `F692` (Section Info, `0.639`), `F638` (Header File Info, `0.529`), `F931` (Section Info, `0.332`), and `F656` (Header File Info, `0.319`). Top feature groups are `Byte Histogram` (`3.13`), `String Features` (`2.38`), and `Data Directories` (`2.34`).
- **False Positives:** `4,391` / `99,982` benign test files (`4.392%` FPR; `1,934` scored `≥ 0.80`; mean prob `0.7592`).
- **Concept Drift:** Verified `0` timestamp/`appeared` columns exist in the Kaggle EMBER 2018 v2 Parquet files. Real calendar-time drift curves are **not fabricated**; instead, the app leverages EMBER's official chronological split and presents a **clearly labelled simulated perturbation sensitivity demo**. *(The preserved secondary Brazilian Malware module includes a verified 2015–2019 malware recall-decay analysis: `88.9%` → `73.5%`.)*

---

## 5. Runtime Performance, Memory & Security Verification
- **App Load + SHAP Init:** `8.80 s` | **Current Python RAM:** `16.8 MB` | **Peak Load RAM:** `131.5 MB` (comfortably fits Streamlit Community Cloud's `1 GB` RAM free tier).
- **Live Prediction Parity:** `max |live - saved| = 0.000005` across all `1,200` UI samples.
- **Security Controls:** Zero binary execution, zero hardcoded paths/secrets, strict `10 MB` feature-vector validation (empty, extension, missing cols, `NaN`/`inf` rejected), and explicit refusal of raw `.exe` upload on the EMBER model to prevent incompatible feature substitution.
- **Automated Tests:** Full `pytest` suite passes (cleaning, dataset exports, ZIP integrity, EMBER pipeline, detection edge cases, PE32 extractor, preserved legacy model, and Streamlit 8-page `AppTest`).

---

## 6. Known Limitations & Future Work
1. **Subsampled Tree Training:** Tree models trained on `60k–75k` stratified rows to stay within `7.73 GB` RAM; retraining LightGBM on all `599,920` rows on a `16–32 GB` machine or GPU would further improve TPR @ 0.1% FPR.
2. **Raw EXE Extraction:** EMBER 2018 v2 requires legacy `LIEF 0.9.0` wheels incompatible with Python 3.13; raw `.exe` scoring requires running `elastic/ember` in an isolated Python 3.7–3.8 Linux extractor and uploading the resulting `2,342`-feature vector.
3. **Temporal Metadata:** True monthly EMBER drift requires the raw JSONL release containing `appeared` timestamps (or BODMAS).
