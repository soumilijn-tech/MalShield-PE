# 🛡️ MalShield PE — Windows Malware Detection System

A clean, beginner-friendly **B.Tech CSE-AIML** cybersecurity project that detects malicious Windows executable files (`.exe`, `.dll`, `.sys`, `.scr`) using **static machine learning analysis** with **LightGBM** and the **EMBER 2018 v2** dataset — **without ever executing uploaded files**.

---

## Viva Guide — Key Questions Explained Simply

### 1. What is MalShield PE?
**MalShield PE** is a Streamlit web application powered by a trained **LightGBM** classifier. A user uploads a Windows PE file (`.exe` / `.dll`), the app safely reads its bytes in memory, extracts numeric features, and predicts whether the file looks like **Malware** or **Goodware**, along with the predicted probability.

### 2. What is the EMBER Dataset?
**EMBER 2018 v2** (*Elastic Malware Benchmark for Empowering Researchers*) is a well-known public research dataset of static features extracted from nearly **1 million Windows PE files** (Anderson & Roth, 2018).
- **Kaggle Source:** [`dhoogla/ember-2018-v2-features`](https://www.kaggle.com/datasets/dhoogla/ember-2018-v2-features)
- **Raw Size:** `799,912` train rows + `199,956` test rows (`2,381` numeric features + `Label`)
- **Labels:** `0` = Goodware (Benign), `1` = Malware, `-1` = Unlabeled (removed before training)
- **After Cleaning:** `599,920` labeled train rows, `199,939` untouched test rows, and **`2,342`** selected features (`39` constant zero-variance columns removed).

### 3. What is a PE File?
**PE** stands for **Portable Executable** — the standard file format used by Windows for programs and libraries (`.exe`, `.dll`, `.sys`, `.scr`). It starts with the DOS signature `MZ` and contains headers, sections (`.text`, `.data`, `.rsrc`), imported DLLs/functions, exported functions, and data directories.

### 4. What is Static Malware Analysis?
- **Static analysis** inspects a file **without running it** (checking headers, byte patterns, strings, entropy, sections, and imports). It is fast and much safer than dynamic execution.
- **Dynamic analysis** runs a file inside an isolated sandbox to watch its behavior. Static ML cannot observe runtime-only payloads, so a **Goodware** score is never a 100% guarantee of safety.

### 5. Why LightGBM?
- **Fast on CPU** using histogram-based gradient boosted decision trees.
- **Works well on large numeric tabular data** (`2,342` features) without requiring feature scaling.
- **Stronger accuracy and much faster training** than Logistic Regression, Random Forest, and default XGBoost in our benchmark:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| SGD Logistic Regression (`600k`) | `88.50%` | `89.96%` | `86.66%` | `88.28%` | `0.9346` |
| Random Forest (`60k`) | `91.88%` | `91.47%` | `92.36%` | `91.92%` | `0.9788` |
| XGBoost (`60k`) | `94.59%` | `93.60%` | `95.72%` | `94.65%` | `0.9881` |
| **Tuned LightGBM ⭐ (`75k`)** | **`95.87%`** | **`95.63%`** | **`96.12%`** | **`95.88%`** | **`0.9918`** |

*(All models evaluated on the untouched `199,939`-row EMBER 2018 v2 test set.)*

### 6. How Does Feature Extraction Work?
`src/ember_v2_extractor.py` implements the official **EMBER v2 (`2,381`-feature)** static layout in memory using **LIEF**:
1. Byte Histogram (`256`) & Byte-Entropy Histogram (`256`)
2. Printable String Statistics (`104`)
3. General File Info (`10`) & PE Header Info (`62`)
4. Section Info (`255`), Imports (`1,280`), Exports (`128`), and Data Directories (`30`)
5. Selects the exact **`2,342`** features matching `models/ember_2018_v2/model_metadata.json` (`39` train-constant columns removed).

> **LIEF Compatibility Note:** The original EMBER 2018 v2 dataset was extracted using legacy `LIEF 0.9.0` (which does not support Python 3.11–3.13). This project uses **`LIEF >= 0.16.0, < 1.0.0`** with explicit PE COFF and DLL bitmask normalization to match the enum names; minor differences may still occur on heavily packed or malformed binaries.

### 7. How Does Prediction Work?
1. User uploads a `.exe`, `.dll`, `.sys`, or `.scr` file (max **10 MB**).
2. Validator checks file size, extension, `MZ` header, and safe PE structure (**never executes the file**).
3. `EmberV2PEFeatureExtractor` builds the `2,381`-feature vector and maps it to the exact `2,342` model columns.
4. `models/ember_2018_v2/best_model.joblib` (LightGBM) outputs `malware_prob = model.predict_proba(X)[0, 1]`.
5. If `malware_prob >= threshold` (default `0.50`), predict **Malware**; otherwise **Goodware**.

### 8. How to Run the Simplified Web App & Notebooks

```bash
# Install dependencies
pip install -r requirements.txt

# Run the 5-page Streamlit web app
streamlit run app.py

# Run all automated tests
pytest -v
```

**Jupyter Notebooks (`notebooks/`):**
1. `01_EMBER_Data_Inspection.ipynb` — Load raw Parquet files, inspect dimensions, dtypes, `Label`, missing values, duplicates, and class balance.
2. `02_EMBER_Data_Preprocessing.ipynb` — Verify/run cleaning, constant-column removal (`2,381 → 2,342`), zero-leakage checks, and saved Parquet splits.
3. `03_LightGBM_Model_Training.ipynb` — Train LightGBM on the exact memory-safe `60k + 15k` stratified sample, evaluate on all `199,939` test rows, plot Confusion Matrix & ROC curve, and save a separate reproduction model.
4. `04_Model_Evaluation.ipynb` — Load `models/ember_2018_v2/best_model.joblib`, print the classification report, plot Confusion Matrix, and compare actual vs. predicted labels.
5. `05_SHAP_Explainability.ipynb` — Run SHAP `TreeExplainer` to visualize top features, 9 EMBER v2 feature-group totals, summary beeswarm plot, and local Malware vs. Goodware explanations.

*(See [docs/VIVA_TECHNICAL_GUIDE.md](docs/VIVA_TECHNICAL_GUIDE.md) for the concise technical explanation and viva Q&A.)*

---

## Project Workflow Diagram

```mermaid
flowchart LR
    A["1. Raw EMBER 2018 v2\n(data/raw/*.parquet)"] --> B["2. Cleaning & Selection\n(Drop Label=-1, dedup,\n2,381 → 2,342 features)"]
    B --> C["3. LightGBM Training\n(75k stratified sample)"]
    C --> D["4. Evaluation\n(199,939 test rows\n95.87% Acc · 0.9918 AUC)"]
    D --> E["5. SHAP XAI\n(Global & local drivers)"]
    U["Upload .exe/.dll\n(never executed)"] --> V["Static PE Extraction\n(LIEF → 2,342 vector)"]
    V --> M["best_model.joblib\n(Malware / Goodware)"]
    C -. "saved model" .-> M
```

![MalShield PE Project Workflow](screenshots/project_workflow_diagram.png)

---

## Website Pages
1. **Home Dashboard** — Project intro, dataset info, active ML model, and key metrics
2. **Malware Detection** — Safe static `.exe`/`.dll` upload, EMBER v2 extraction, Benign/Malware prediction & confidence
3. **Model Performance** — Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix, ROC curves & comparison
4. **SHAP Explainability** — Global feature & group importance plus simple live single-sample explanations
5. **About Project** — Problem statement, EMBER 2018 v2 dataset, preprocessing, selected features, tech stack & limitations
