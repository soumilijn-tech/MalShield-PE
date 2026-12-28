# 🛡️ MalShield PE — Explainable AI-Based Windows Malware Detection System (EMBER 2018 v2)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Dataset](https://img.shields.io/badge/Dataset-EMBER%202018%20v2-22D3EE)](https://www.kaggle.com/datasets/dhoogla/ember-2018-v2-features)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-A78BFA)](https://shap.readthedocs.io)
[![Security](https://img.shields.io/badge/Security-Zero%20Execution-10B981)](#security-guarantees--limitations)

**MalShield PE** is an end-to-end, research-grade cybersecurity machine learning system built on the benchmark **[EMBER 2018 v2 Features](https://www.kaggle.com/datasets/dhoogla/ember-2018-v2-features)** dataset (**`999,868`** raw Windows PE feature vectors → **`799,859`** verified labeled binaries, **`2,342`** features) — engineered to train, tune, explain, and evaluate safely on a **`7.73 GB` RAM laptop** with **zero data leakage**.

---

## 🏗️ Project Architecture

```mermaid
flowchart TD
    A["Kaggle EMBER 2018 v2 Parquet\n(999,868 rows x 2,382 cols, SHA-256 verified)"] --> B["Streaming PyArrow Audit (10k-row batches)\n(src/process_ember.py)"]
    B --> C["Cleaned Labeled Parquet\n799,859 rows x 2,342 features\n0 NaNs · 0 Infs · 0 Cross-Split Leakage"]
    C --> D["Memory-Safe Training (src/finalize_ember.py)\nSGD LogReg (Full 599,920 rows)\nRF · XGBoost · LightGBM (60k stratified)"]
    D --> E["Validation Tuning (15k split)\nRefit Winning LightGBM on 75k rows"]
    E --> F["Chunked Evaluation on ALL\n199,939 Untouched Test Binaries"]
    F --> G["SHAP TreeExplainer\nGlobal · Groups · Local Explanations"]
    F --> H["False Positive Deep-Dive\nFP/TN Score & Feature Analysis"]
    F --> I["Honest Concept Drift Check\nNo timestamps in Parquet ->\nDocumented + Simulated Sensitivity Demo"]
    G & H & I --> J["8-Page Streamlit Web App (app.py)\nDark Cybersecurity UI + Vector Upload"]
```

---

## 📊 Model Comparison (ALL `199,939` Untouched EMBER Test Binaries)

| Model | Training Rows | Accuracy | Precision | Recall (TPR) | F1-Score | ROC-AUC | FPR | TPR @ 0.1% FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SGD Logistic Regression | `599,920` *(full)* | `0.8850` | `0.8996` | `0.8666` | `0.8828` | `0.9346` | `9.67%` | `0.00%` |
| Random Forest | `60,000` | `0.9188` | `0.9147` | `0.9236` | `0.9192` | `0.9788` | `8.61%` | `57.36%` |
| XGBoost (`hist`) | `60,000` | `0.9459` | `0.9360` | `0.9572` | `0.9465` | `0.9881` | `6.55%` | `60.51%` |
| LightGBM (baseline) | `60,000` | `0.9537` | `0.9478` | `0.9603` | `0.9540` | `0.9901` | `5.29%` | `68.78%` |
| **Tuned LightGBM ⭐** | **`75,000`** *(refit)* | **`0.9587`** | **`0.9563`** | **`0.9612`** | **`0.9588`** | **`0.9918`** | **`4.39%`** | **`70.54%`** |

- **TPR @ 1.0% FPR (Tuned LightGBM):** **`90.11%`** | **PR-AUC:** **`0.9928`** | **Brier Score:** **`0.03177`** | **Log Loss:** **`0.11487`**
- **CPU Inference Latency:** **`1.02 ms`** / single sample (median) · **`0.030 ms`** / sample batched
- **Cross-Split Leakage Audit:** **`0`** exact `float32` duplicates; **`8,621` / `199,939` (`4.312%`)** 2-decimal quantized near-duplicates disclosed honestly (see [ml_quality_audit.md](reports/ember_2018_v2/ml_quality_audit.md)).
- **Winning Hyperparameters:** `n_estimators=600, num_leaves=127, learning_rate=0.04, colsample_bytree=0.4, subsample=0.85, min_child_samples=30`
- **Full reports:** [ember_model_comparison_report.md](reports/ember_2018_v2/ember_model_comparison_report.md) · [ml_quality_audit.md](reports/ember_2018_v2/ml_quality_audit.md) · [final_dataset_audit.md](reports/final_dataset_audit.md) · [FINAL_PROJECT_REPORT.md](reports/FINAL_PROJECT_REPORT.md) · [DEPLOYMENT.md](DEPLOYMENT.md)

---

## 🧠 Top Global SHAP Feature Groups & Indicators

- **Top EMBER Feature Groups (Cumulative Mean `|SHAP|`):**
  `Byte Histogram` (`3.13`) · `String Features` (`2.38`) · `Data Directories` (`2.34`) · `Byte-Entropy Histogram` (`2.24`) · `Imports Info` (`2.16`) · `Header File Info` (`2.12`) · `Section Info` (`2.10`)
- **Top Individual Features:** `F2360` (Data Directories), `F692` (Section Info), `F638` (Header File Info), `F931` (Section Info), `F656` (Header File Info)
- **False Positive Audit (`Threshold = 0.50`):** `4,391` FPs out of `99,982` benign test binaries (`4.39%` FPR; `1,934` scored `≥ 0.80`); `3,875` FNs out of `99,957` malware (`96,082` TP).

---

## 📉 Concept Drift Status (Honest Reporting)

- The Kaggle EMBER 2018 v2 Parquet files (`dhoogla/ember-2018-v2-features`) contain **`F1`–`F2381` + `Label` only** — **no `appeared` timestamp column exists**.
- Therefore, **no calendar-dated drift curve is fabricated**. Instead, MalShield PE explicitly documents the limitation, leverages EMBER's **official chronological train/test split**, and provides a clearly labelled **`SIMULATED DEMONSTRATION ONLY`** feature-perturbation sensitivity curve.
- *(Note: The preserved earlier Brazilian Malware module in `reports/concept_drift.json` contains a verified real temporal recall-decay study across `2015–2019`.)*

---

## 🖥️ Streamlit Web Application (8 Pages)

1. **Home Dashboard** — Executive KPIs, full `199,939`-sample leaderboard, SHAP group overview
2. **Malware Detection** — Untouched EMBER test binary analyzer, **custom `2,342`-feature vector upload** (strict schema & finiteness validation), and transparent **raw `.exe` upload compatibility policy**
3. **Model Performance** — Interactive ROC/PR curves, threshold slider, confusion matrix & tuning log
4. **SHAP Explainability** — Top 15 features + EMBER groups, beeswarm summary, and local per-sample waterfall/bars
5. **Data Analysis** — Raw vs. cleaned forensic audit, class balance charts, dropped constant columns & Parquet rationale
6. **False Positive Analysis** — FP/TN score histograms, feature comparison, and interactive root-cause SHAP inspector
7. **Concept Drift Monitoring** — Verified no-timestamp limitation + clearly labelled simulated sensitivity curve
8. **About Project** — Architecture diagram, citations, memory-safe design notes & security guarantees

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional — to reproduce from raw Kaggle files)
python src/download_ember.py
python src/process_ember.py
python -m src.finalize_ember

# 3. Run ALL 18 automated tests
pytest -v

# 4. Launch the Streamlit app
streamlit run app.py
```

---

## ☁️ Free Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub (`.gitignore` excludes all multi-GB `.zip`, raw/cleaned `.csv`, and full EMBER `.parquet` splits automatically while keeping compact `models/ember_2018_v2/`, `reports/ember_2018_v2/`, and `data/processed/ember_2018_v2/ui_samples.parquet`!).
2. Open [share.streamlit.io](https://share.streamlit.io), connect your GitHub repo, set main file to `app.py`, and click **Deploy**.

---

## 🔒 Security Guarantees & Limitations

- **Zero Binary Execution:** Uploaded PE files (`.exe`, `.dll`, `.sys`, `.scr`, max `10 MB`) are parsed **strictly in memory** via `src/ember_v2_extractor.py` (`LIEF >= 0.16.0, < 1.0.0`) and are **never executed**.
- **Validated Official EMBER v2 Extraction (`2,381 → 2,342`):** Implements the official `elastic/ember` `feature_version=2` layout with explicit PE COFF/DLL bitmask normalization (`CHARA_32BIT_MACHINE`, `HIGH_ENTROPY_VA`, `DYNAMIC_BASE`, `NX_COMPAT`, etc.) to match legacy LIEF 0.9.0 enum names, programmatically validated against `feature_columns.json` and `model_metadata.json`.
- **LIEF Version Caveat:** Historical EMBER 2018 v2 training vectors used legacy `LIEF 0.9.0` (incompatible with Python 3.11–3.13). Minor parser differences can exist on heavily packed or malformed binaries.
- **Not a Safety Guarantee:** Predictions are ML triage signals only — always verify with EDR/sandboxing.
- **RAM Trade-off:** Tree models trained on `60k–75k` stratified samples (SGD LogReg on full `599,920`) to stay safely within `7.73 GB` RAM; full-dataset tree training is recommended on a `16–32 GB` RAM machine or GPU notebook.

---

## 📚 Citations

- **EMBER 2018 v2:** H. S. Anderson and P. Roth, *"EMBER: An Open Dataset for Training Static PE Malware Machine Learning Models,"* arXiv:1804.04637, 2018. Kaggle mirror: [`dhoogla/ember-2018-v2-features`](https://www.kaggle.com/datasets/dhoogla/ember-2018-v2-features) (`CC BY-NC-SA 4.0`).
- **Preserved Secondary Dataset:** F. Ceschin et al., *"The Need for Speed: An Analysis of Brazilian Malware Classifiers,"* IEEE Security & Privacy, 2018. doi:10.1109/MSEC.2018.2875369.
