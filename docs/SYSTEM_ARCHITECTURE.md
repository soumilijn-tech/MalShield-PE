# MalShield PE — System Architecture

## 1. End-to-End Architecture Diagram

```mermaid
flowchart LR
    subgraph Raw["Data Ingestion (Untouched)"]
        K["Kaggle EMBER 2018 v2\n(dhoogla/ember-2018-v2-features)"] --> R["data/raw/*.parquet\n(SHA-256 verified)"]
    end

    subgraph Clean["Low-RAM Streaming Pipeline (10k-row batches)"]
        R --> A["src/process_ember.py\nAudit · Dedup · Zero-Var Drop"]
        A --> P["data/processed/ember_2018_v2/\nX_train (599,920x2,342)\nX_test (199,939x2,342)"]
    end

    subgraph ML["Training, Tuning & XAI"]
        P --> S["Incremental SGD LogReg\n(Full 599,920 rows)"]
        P --> T["RF · XGBoost · LightGBM\n(60k Stratified Sample)"]
        T --> H["Validation Tuning (15k)\nRefit Best LightGBM (75k)"]
        H --> E["Chunked Eval (199,939 Test)\nROC · PR · CM · TPR@0.1%FPR"]
        H --> X["SHAP TreeExplainer\nGlobal · Groups · Local"]
        H --> D["Drift Limitation Check +\nSimulated Sensitivity Demo"]
    end

    subgraph App["Serving Layer (Peak RAM ~132 MB)"]
        E & X & D --> M["Compact Artifacts (~8.5 MB)\nbest_model.joblib (3.75 MB)\nui_samples.parquet (4.68 MB)"]
        M --> UI["Streamlit Dark UI (8 Pages)\napp.py + app_pages/*.py"]
        U["User CSV/Parquet\n2,342-Feature Vector"] --> V["Strict Schema Validator\n(Zero Execution · 10 MB Limit)"]
        V --> UI
    end
```

## 2. Security & Reliability Boundaries
- **Zero Execution:** No uploaded file or external payload is ever executed or passed to `subprocess`/`os.system`/`eval`/`exec`.
- **No Silent Feature Substitution:** Raw `.exe` upload is explicitly disabled for EMBER 2018 v2 because `pefile` cannot generate legacy `LIEF 0.9.0` hashed feature vectors.
- **No Fabricated Drift:** Because no timestamp column exists in the Parquet files, drift monitoring explicitly states the limitation and labels the perturbation curve as simulated.
- **Cloud-Safe Paths:** All UI paths resolve dynamically via `Path(__file__).resolve().parent.parent`.

## 3. Memory Budget (`7.73 GB` Local / `1 GB` Streamlit Cloud)
| Stage | Peak RAM | Notes |
|---|---:|---|
| Streaming Audit & Export (`process_ember.py`) | `~380 MB` | `10,000`-row PyArrow batches |
| SGD Logistic Regression (`partial_fit`) | `~450 MB` | Full `599,920` rows out-of-core |
| Tree Model Training (`60k + 15k`) | `~1.1–1.5 GB` | `float32`, `n_jobs=2` for RF/XGB |
| **Streamlit App Load + Live SHAP** | **`131.5 MB`** | Comfortably inside `1 GB` free tier |
