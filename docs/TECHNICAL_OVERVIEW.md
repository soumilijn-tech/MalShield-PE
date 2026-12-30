# MalShield PE — Technical Overview

Concise technical reference for the **MalShield PE** Machine Learning-Based Malware Detection Platform.

---

## 1. Problem Statement & Objective
Windows executable files (`.exe`, `.dll`, `.sys`, `.scr`) are the most common target for malware. Signature-based antivirus tools miss newly packed or slightly modified malware. **MalShield PE** uses **static machine learning** to classify Windows PE files as **Malware** or **Goodware** *before execution*, safely inside memory.

---

## 2. Project Workflow Diagram

```mermaid
flowchart LR
    subgraph Offline["Offline ML Pipeline (Notebooks 01–05)"]
        A["1. Raw EMBER 2018 v2\n799,912 train · 199,956 test\n2,381 features + Label"]
        B["2. Cleaning & Feature Selection\nDrop Label=-1 · Dedup\nDrop 39 zero-variance cols\n→ 2,342 features"]
        C["3. Stratified Training\n60k train + 15k val\nTuned LightGBM\n(n_est=600, leaves=127)"]
        D["4. Untouched Evaluation\n199,939 test samples\nAcc: 95.87% · AUC: 0.9918"]
        E["5. SHAP Explainability\nTreeExplainer\nGlobal · Groups · Local"]
        A --> B --> C --> D --> E
    end

    subgraph Live["Live Streamlit Platform (5 Core Modules · Static Only)"]
        U["Upload .exe/.dll\n(max 10 MB · never executed)"]
        V["PE Validation + Extraction\nLIEF 0.17.x bitmask map\n2,381 → 2,342 vector"]
        M["LightGBM Inference\nbest_model.joblib\n~1 ms CPU latency"]
        O["Verdict + Probability\n+ PE Header Metadata"]
        U --> V --> M --> O
    end

    C -. "best_model.joblib\n+ feature schema" .-> M
```

*(Visual PNG version saved at [screenshots/project_workflow_diagram.png](../screenshots/project_workflow_diagram.png).)*

---

## 3. Dataset Summary — EMBER 2018 v2
- **Source:** Kaggle [`dhoogla/ember-2018-v2-features`](https://www.kaggle.com/datasets/dhoogla/ember-2018-v2-features) (Anderson & Roth, 2018)
- **Format:** Snappy-compressed Parquet (`train`: `2.09 GB`, `test`: `564.9 MB`), untouched in `data/raw/`.
- **Target column:** `Label` (`0` = Goodware, `1` = Malware, `-1` = Unlabeled).
- **Exact cleaning steps (`src/process_ember.py` & Notebook `02`):**
  1. Preserved the **official chronological EMBER train/test split** (prevents future-to-past leakage).
  2. Verified **0 NaN** and **0 Inf** feature cells in raw train and test.
  3. Excluded **199,992 unlabeled rows (`Label == -1`)** from training.
  4. Removed **44 within-train duplicate rows** (0 within-test) and **20 cross-split overlapping hashes** from test so train and test are completely disjoint.
  5. Identified **39 constant (zero-variance) columns strictly on the training set** and dropped the exact same 39 columns from both splits (`2,381 → 2,342`).
- **Final shapes:** `X_train`: **`599,920 × 2,342`** (`299,991` Goodware / `299,929` Malware) · `X_test`: **`199,939 × 2,342`** (`99,982` Goodware / `99,957` Malware).

---

## 4. Feature Representation (Official EMBER v2 Layout)
Every binary is mapped into **9 static PE feature groups** (`2,381` raw → `2,342` selected):
1. Byte Histogram (`F1–F256`)
2. Byte-Entropy Histogram (`F257–F512`)
3. Printable String Statistics (`F513–F616`)
4. General File Info (`F617–F626`)
5. PE Header Info (`F627–F688`)
6. Section Info (`F689–F943`)
7. Imports Info (`F944–F2223`)
8. Exports Info (`F2224–F2351`)
9. Data Directories (`F2352–F2381`)

---

## 5. Model Comparison & Final Selection
All models were evaluated on the **untouched `199,939`-row test set** using chunked inference (`10,000`-row batches):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|
| SGD Logistic Regression (Full `599,920`) | `88.50%` | `89.96%` | `86.66%` | `88.28%` | `0.9346` | `9.67%` |
| Random Forest (`60k`) | `91.88%` | `91.47%` | `92.36%` | `91.92%` | `0.9788` | `8.61%` |
| XGBoost (`60k`, `max_bin=128`) | `94.59%` | `93.60%` | `95.72%` | `94.65%` | `0.9881` | `6.55%` |
| LightGBM baseline (`60k`) | `95.37%` | `94.78%` | `96.03%` | `95.40%` | `0.9901` | `5.29%` |
| **Tuned LightGBM ⭐ (`75k` refit)** | **`95.87%`** | **`95.63%`** | **`96.12%`** | **`95.88%`** | **`0.9918`** | **`4.39%`** |

- **Selected confusion matrix (threshold `0.50`):** `TN = 95,591`, `FP = 4,391`, `FN = 3,875`, `TP = 96,082`
- **PR-AUC:** `0.99275` · **TPR @ 0.1% FPR:** `70.54%`
- **Winning hyperparameters (`models/ember_2018_v2/model_metadata.json`):** `n_estimators=600`, `num_leaves=127`, `learning_rate=0.04`, `colsample_bytree=0.4`, `subsample=0.85`, `min_child_samples=30`, `max_bin=255`, `random_state=42`.
- **Why LightGBM:** Histogram-based leaf-wise boosting is fast on CPU, handles 2,342 unscaled numeric features natively, uses compact storage (`3.75 MB`), and delivers the best Accuracy, Recall, F1, ROC-AUC, and lowest FPR.

---

## 6. Explainability (SHAP `TreeExplainer`)
Using exact TreeSHAP on LightGBM (Notebook `05` and `models/ember_2018_v2/shap_global.json`):
- **Top global individual drivers:** `F2360` (Data Directories), `F692` (Section Info), `F638` (Header File Info), `F931` (Section Info), `F656` (Header File Info).
- **Strongest PE feature groups (summed mean `|SHAP|`):** Byte Histogram (`3.13`), String Features (`2.38`), Data Directories (`2.34`), Byte-Entropy Histogram (`2.24`), Imports Info (`2.16`), Header File Info (`2.12`), Section Info (`2.10`).
- This confirms the model relies on realistic PE structural & byte-level anomalies rather than any single shortcut feature.

---

## 7. Security Boundaries & Honest Limitations
1. **Never executes uploaded files:** `.exe`/`.dll`/`.sys`/`.scr` uploads are strictly parsed in memory (10 MB limit, `MZ` magic check).
2. **Static analysis limit:** Packed, encrypted, or runtime-only payloads may evade static features — a Goodware prediction is **never** a 100% guarantee of safety.
3. **LIEF version caveat:** Historical EMBER 2018 v2 vectors were extracted using legacy `LIEF 0.9.0`; this project uses modern `LIEF >= 0.16.0, < 1.0.0` with explicit PE bitmask normalization matching the enum names. Minor discrepancies can occur on unusual binaries.
4. **No timestamps for real drift:** The Kaggle Parquet files do not carry file-seen timestamps, so real-world chronological concept drift cannot be measured directly from them.
5. **Memory-safe training sample:** Tree models were trained on a balanced `75k` sample (rather than all `600k` rows) to stay safe within `7.73 GB` RAM.

---

## 8. Notebooks Index (`notebooks/`)
1. `01_EMBER_Data_Inspection.ipynb` — Load raw Parquet files, inspect dimensions, dtypes, `Label`, NaN/Inf, duplicates, and class distribution.
2. `02_EMBER_Data_Preprocessing.ipynb` — Cleaning, `2,381 → 2,342` feature selection, zero-leakage verification, and final label balance.
3. `03_LightGBM_Model_Training.ipynb` — Exact `60k + 15k` stratified sampling, LightGBM training, chunked test evaluation, Confusion Matrix, ROC curve, and safe separate model save (`notebook_lightgbm_repro.joblib`).
4. `04_Model_Evaluation.ipynb` — Load production `best_model.joblib`, run chunked evaluation on `199,939` test rows, print classification report, plot Confusion Matrix, and compare actual vs. predicted labels.
5. `05_SHAP_Explainability.ipynb` — Compute live TreeSHAP values, plot global top-15 features, 9 EMBER group totals, beeswarm summary, and local Malware vs. Goodware explanations.
