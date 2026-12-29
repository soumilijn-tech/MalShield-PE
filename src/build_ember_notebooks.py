"""Generate 5 clean, beginner-friendly, top-to-bottom executable Jupyter notebooks
for the MalShield PE EMBER 2018 v2 pipeline.

IMPORTANT:
- Zero fabricated execution outputs (generator creates clean notebooks; outputs come only from real execution).
- Uses real project paths, exact preprocessing logic, exact training sample order & hyperparameters, and real SHAP TreeExplainer logic.
- Uses low-RAM streaming PyArrow batches (safe on 7-8 GB RAM laptops).
"""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def _new_nb(cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.13",
        },
    }
    return nb


def build_01_inspection():
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    return _new_nb([
        md(
            "# 01 — EMBER 2018 v2 Data Inspection\n\n"
            "This notebook inspects the **original raw EMBER 2018 v2 Parquet files** before any cleaning or modeling.\n\n"
            "### Required Setup\n"
            "Place the unmodified Kaggle dataset files (`dhoogla/ember-2018-v2-features`) inside:\n"
            "- `data/raw/train_ember_2018_v2_features.parquet`\n"
            "- `data/raw/test_ember_2018_v2_features.parquet`\n\n"
            "### What We Check\n"
            "1. File sizes, number of rows, and number of columns\n"
            "2. Feature data types and identifying the `Label` target column\n"
            "3. Missing (`NaN`) and infinite (`inf` / `-inf`) values\n"
            "4. Duplicate rows using low-RAM streaming hashes\n"
            "5. Class distribution (`0` = Goodware, `1` = Malware, `-1` = Unlabeled)"
        ),
        md("## Step 1 — Import Libraries & Set Project Paths\nWe use `pyarrow.parquet` so we can read the dataset in small **10,000-row batches** instead of loading ~6 GB into RAM all at once."),
        code(
            "from pathlib import Path\n"
            "import gc\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import pyarrow.parquet as pq\n\n"
            "# Resolve project root whether launched from repo root or notebooks/ folder\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "RAW_TRAIN = PROJECT_ROOT / 'data' / 'raw' / 'train_ember_2018_v2_features.parquet'\n"
            "RAW_TEST = PROJECT_ROOT / 'data' / 'raw' / 'test_ember_2018_v2_features.parquet'\n\n"
            "assert RAW_TRAIN.exists(), f'Missing raw train file: {RAW_TRAIN}'\n"
            "assert RAW_TEST.exists(), f'Missing raw test file: {RAW_TEST}'\n\n"
            "print(f'Train file size: {RAW_TRAIN.stat().st_size / (1024**3):.2f} GB')\n"
            "print(f'Test  file size: {RAW_TEST.stat().st_size / (1024**2):.2f} MB')"
        ),
        md("## Step 2 — Inspect Shape, Columns & Data Types\nReading Parquet metadata uses almost zero RAM."),
        code(
            "pf_train = pq.ParquetFile(RAW_TRAIN)\n"
            "pf_test = pq.ParquetFile(RAW_TEST)\n\n"
            "train_cols = list(pf_train.schema_arrow.names)\n"
            "test_cols = list(pf_test.schema_arrow.names)\n\n"
            "print(f'Raw train shape: ({pf_train.metadata.num_rows:,}, {len(train_cols)})')\n"
            "print(f'Raw test  shape: ({pf_test.metadata.num_rows:,}, {len(test_cols)})')\n"
            "print('Schemas identical:', train_cols == test_cols)\n"
            "print('First 5 columns:', train_cols[:5])\n"
            "print('Last  5 columns:', train_cols[-5:])\n\n"
            "# Identify target column and unique data types\n"
            "TARGET_COL = 'Label'\n"
            "FEATURE_COLS = [c for c in train_cols if c != TARGET_COL]\n"
            "dtypes = sorted({str(f.type) for f in pf_train.schema_arrow if f.name != TARGET_COL})\n"
            "print(f'Target column: {TARGET_COL} (dtype={pf_train.schema_arrow.field(TARGET_COL).type})')\n"
            "print(f'Number of raw features: {len(FEATURE_COLS)} | dtypes: {dtypes}')"
        ),
        md("## Step 3 — Preview First 5 Rows\nNote that `F1`–`F2381` are numeric PE features extracted using the EMBER v2 layout."),
        code(
            "sample_df = pf_train.read_row_group(0).slice(0, 5).to_pandas()\n"
            "sample_df[['F1', 'F2', 'F617', 'F627', 'F2381', 'Label']]"
        ),
        md("## Step 4 — Streaming Audit for Missing Values, Infinities, Class Balance & Duplicates\nWe iterate in **10,000-row batches** to keep peak RAM low (~350 MB). A 128-bit hash detects exact duplicate feature rows without keeping the entire table in memory."),
        code(
            "BATCH_SIZE = 10_000\n\n"
            "def hash_rows(arr: np.ndarray) -> bytes:\n"
            "    \"\"\"Fast deterministic 128-bit row hash (treats -0.0 and +0.0 identically).\"\"\"\n"
            "    c = np.ascontiguousarray(arr, dtype=np.float32)\n"
            "    c = np.where(c == 0.0, np.float32(0.0), c)\n"
            "    u8 = c.view(np.uint8).reshape(c.shape[0], -1)\n"
            "    pad = (-u8.shape[1]) % 8\n"
            "    if pad:\n"
            "        u8 = np.pad(u8, ((0, 0), (0, pad)), mode='constant')\n"
            "    u64 = u8.view(np.uint64).reshape(c.shape[0], -1)\n"
            "    h1 = np.full(c.shape[0], np.uint64(0x9E3779B97F4A7C15), dtype=np.uint64)\n"
            "    h2 = np.full(c.shape[0], np.uint64(0xBF58476D1CE4E5B9), dtype=np.uint64)\n"
            "    with np.errstate(over='ignore'):\n"
            "        for j in range(u64.shape[1]):\n"
            "            v = u64[:, j]\n"
            "            h1 = (h1 ^ v) * np.uint64(0x94D049BB133111EB)\n"
            "            h2 = (h2 ^ (v + np.uint64(j))) * np.uint64(0xD6E8FEB86659FD93)\n"
            "    out = np.empty((len(h1), 2), dtype=np.uint64)\n"
            "    out[:, 0], out[:, 1] = h1, h2\n"
            "    return out.tobytes()\n\n"
            "def inspect_split(pf: pq.ParquetFile, split_name: str):\n"
            "    nan_cells = 0\n"
            "    inf_cells = 0\n"
            "    label_counts = {}\n"
            "    seen = set()\n"
            "    dup_count = 0\n"
            "    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=FEATURE_COLS + [TARGET_COL]):\n"
            "        df_b = batch.to_pandas()\n"
            "        y = df_b[TARGET_COL].to_numpy()\n"
            "        vals, cnts = np.unique(y[~pd.isna(y)], return_counts=True)\n"
            "        for v, c in zip(vals, cnts):\n"
            "            k = int(v)\n"
            "            label_counts[k] = label_counts.get(k, 0) + int(c)\n"
            "        X = df_b[FEATURE_COLS].to_numpy(dtype=np.float32, copy=False)\n"
            "        nan_cells += int(np.isnan(X).sum())\n"
            "        inf_cells += int(np.isinf(X).sum())\n"
            "        packed = hash_rows(X)\n"
            "        for i in range(len(X)):\n"
            "            key = packed[i * 16:(i + 1) * 16]\n"
            "            if key in seen:\n"
            "                dup_count += 1\n"
            "            else:\n"
            "                seen.add(key)\n"
            "        del df_b, X\n"
            "        gc.collect()\n"
            "    print(f'=== {split_name.upper()} ===')\n"
            "    print('  Class distribution:', label_counts)\n"
            "    print(f'  NaN cells: {nan_cells:,} | Inf cells: {inf_cells:,} | Exact duplicate rows: {dup_count:,}')\n"
            "    return label_counts\n\n"
            "train_labels = inspect_split(pf_train, 'train')\n"
            "test_labels = inspect_split(pf_test, 'test')"
        ),
        md("## Step 5 — Visualize Class Distribution\nNotice `Label = -1` represents unlabeled samples that exist only in the training split. They must be removed before supervised training."),
        code(
            "import matplotlib.pyplot as plt\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(10, 4))\n"
            "for ax, title, counts in [\n"
            "    (axes[0], 'Raw Train Labels', train_labels),\n"
            "    (axes[1], 'Raw Test Labels', test_labels),\n"
            "]:\n"
            "    keys = [str(k) for k in sorted(counts.keys())]\n"
            "    vals = [counts[k] for k in sorted(counts.keys())]\n"
            "    ax.bar(keys, vals, color=['#64748B' if k == '-1' else '#22D3EE' if k == '0' else '#F43F5E' for k in keys])\n"
            "    ax.set_title(title)\n"
            "    ax.set_xlabel('Label (-1=Unlabeled, 0=Goodware, 1=Malware)')\n"
            "    ax.set_ylabel('Samples')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        md("## Summary\nContinue to **`02_EMBER_Data_Preprocessing.ipynb`** to remove unlabeled rows, deduplicate across train/test, drop constant zero-variance columns (fit on train only), and save the clean processed Parquet files."),
    ])


def build_02_preprocessing():
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    return _new_nb([
        md(
            "# 02 — EMBER 2018 v2 Data Preprocessing\n\n"
            "This notebook mirrors the project's exact low-RAM preprocessing script (`src/process_ember.py`).\n\n"
            "### Required Setup\n"
            "- Input: `data/raw/train_ember_2018_v2_features.parquet` & `data/raw/test_ember_2018_v2_features.parquet` (**never modified**)\n"
            "- Output: `data/processed/ember_2018_v2/` (`X_train.parquet`, `X_test.parquet`, `y_train.parquet`, `y_test.parquet`, `feature_columns.json`)\n\n"
            "### Leakage-Prevention Rules\n"
            "1. Keep the **official EMBER chronological train/test split** (do not mix future test files into training).\n"
            "2. Drop **unlabeled rows (`Label == -1`)**.\n"
            "3. Find **constant (zero-variance) columns strictly on the training set**, then drop the exact same list from both train and test.\n"
            "4. Remove any **cross-split duplicate rows** from the test set.\n"
            "5. Keep **exact feature order** and save it in `feature_columns.json`."
        ),
        md("## Step 1 — Imports & Paths"),
        code(
            "from pathlib import Path\n"
            "import gc\n"
            "import json\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import pyarrow as pa\n"
            "import pyarrow.parquet as pq\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "RAW_TRAIN = PROJECT_ROOT / 'data' / 'raw' / 'train_ember_2018_v2_features.parquet'\n"
            "RAW_TEST = PROJECT_ROOT / 'data' / 'raw' / 'test_ember_2018_v2_features.parquet'\n"
            "OUT_DIR = PROJECT_ROOT / 'data' / 'processed' / 'ember_2018_v2'\n"
            "OUT_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "TARGET_COL = 'Label'\n"
            "BATCH_SIZE = 10_000\n"
            "print('Raw files exist:', RAW_TRAIN.exists(), RAW_TEST.exists())\n"
            "print('Output folder:', OUT_DIR)"
        ),
        md("## Step 2 — Run the Project's Tested Preprocessing Pipeline OR Inspect Saved Outputs\n"
           "Because writing ~2.3 GB of Parquet files takes several minutes, we provide a flag `RUN_FULL_REBUILD`:\n"
           "- Set `RUN_FULL_REBUILD = False` (default) to **verify the already-processed datasets safely** without overwriting anything.\n"
           "- Set `RUN_FULL_REBUILD = True` to **execute the full streaming preprocessing pipeline from scratch** using `src/process_ember.py`."),
        code(
            "import sys\n"
            "sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "RUN_FULL_REBUILD = False  # Change to True only if you want to regenerate processed files\n\n"
            "if RUN_FULL_REBUILD:\n"
            "    from src.process_ember import main as run_process_ember\n"
            "    run_process_ember()\n"
            "else:\n"
            "    print('Skipping full rebuild. Checking existing processed artifacts in:', OUT_DIR)\n"
            "    for fname in ['X_train.parquet', 'X_test.parquet', 'y_train.parquet', 'y_test.parquet', 'feature_columns.json']:\n"
            "        p = OUT_DIR / fname\n"
            "        print(f'  {fname:26s} | exists={p.exists()} | size={p.stat().st_size / (1024**2):.2f} MB' if p.exists() else f'  {fname:26s} | MISSING')"
        ),
        md("## Step 3 — Inspect Feature Selection (`2,381` -> `2,342`)\nWe dropped **39 zero-variance constant columns** computed strictly on `raw_train`. Keeping constant features adds zero signal and wastes memory."),
        code(
            "meta = json.loads((OUT_DIR / 'feature_columns.json').read_text(encoding='utf-8'))\n"
            "print('Target column:', meta['target_column'])\n"
            "print('Raw features :', meta['n_raw_features'])\n"
            "print('Selected     :', meta['n_selected_features'])\n"
            "print('Dropped const:', len(meta['dropped_constant_columns']))\n"
            "print('Dropped list :', meta['dropped_constant_columns'])\n"
            "print('Shapes       :', meta['shapes'])"
        ),
        md("## Step 4 — Verify Zero NaN / Infinite Values & Exact Feature Order\nWe stream through `X_train.parquet` and `X_test.parquet` to confirm every single cell is finite and column ordering matches `feature_columns.json`."),
        code(
            "expected_cols = meta['feature_columns']\n\n"
            "for name in ['X_train.parquet', 'X_test.parquet']:\n"
            "    pf = pq.ParquetFile(OUT_DIR / name)\n"
            "    assert list(pf.schema_arrow.names) == expected_cols, f'Column order mismatch in {name}!'\n"
            "    assert 'Label' not in pf.schema_arrow.names, f'Leakage! Label found in {name}!'\n"
            "    bad = 0\n"
            "    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=expected_cols):\n"
            "        arr = batch.to_pandas().to_numpy(dtype=np.float32, copy=False)\n"
            "        bad += int((~np.isfinite(arr)).sum())\n"
            "    print(f'{name:16s} | shape=({pf.metadata.num_rows:,}, {len(expected_cols)}) | non-finite cells={bad} | order_match=True')"
        ),
        md("## Step 5 — Check Final Label Distribution\nBoth splits are cleanly balanced (~50% Goodware / ~50% Malware)."),
        code(
            "y_train = pd.read_parquet(OUT_DIR / 'y_train.parquet')['Label']\n"
            "y_test = pd.read_parquet(OUT_DIR / 'y_test.parquet')['Label']\n"
            "print('y_train:', y_train.value_counts().sort_index().to_dict())\n"
            "print('y_test :', y_test.value_counts().sort_index().to_dict())"
        ),
        md("## Summary\nContinue to **`03_LightGBM_Model_Training.ipynb`** to train and evaluate the LightGBM malware classifier."),
    ])


def build_03_training():
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    return _new_nb([
        md(
            "# 03 — LightGBM Model Training (EMBER 2018 v2)\n\n"
            "This notebook trains a **LightGBM binary classifier** on the processed EMBER 2018 v2 dataset (`2,342` features) using the **exact same memory-safe hyperparameters** as the production model (`models/ember_2018_v2/best_model.joblib`).\n\n"
            "### Why LightGBM?\n"
            "- Very fast on CPU with histogram-based splitting\n"
            "- Handles high-dimensional numeric PE features (`2,342` columns) without feature scaling\n"
            "- Much lower memory usage and faster training than Random Forest or default XGBoost\n\n"
            "### Safety Note\n"
            "By default, this notebook saves any newly trained model to `models/ember_2018_v2/notebook_lightgbm_repro.joblib` so it **never overwrites** your existing production `best_model.joblib`."
        ),
        md("## Step 1 — Imports & Paths"),
        code(
            "from pathlib import Path\n"
            "import json\n"
            "import time\n"
            "import joblib\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import pyarrow.parquet as pq\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "from lightgbm import LGBMClassifier\n"
            "from sklearn.metrics import (\n"
            "    accuracy_score, precision_score, recall_score,\n"
            "    f1_score, roc_auc_score, confusion_matrix, roc_curve\n"
            ")\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "DATA_DIR = PROJECT_ROOT / 'data' / 'processed' / 'ember_2018_v2'\n"
            "MODELS_DIR = PROJECT_ROOT / 'models' / 'ember_2018_v2'\n"
            "MODELS_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "RANDOM_STATE = 42\n"
            "SAMPLE_SIZE = 75_000  # Memory-safe stratified sample (matches production 60k + 15k refit)"
        ),
        md("## Step 2 — Draw a Memory-Safe Stratified Sample from `X_train.parquet`\nReading only selected row indices in 10k-row batches avoids loading the full ~5.6 GB training matrix into RAM.\n\nThis cell uses the **exact same random seed (`42`), split (`60,000` train + `15,000` validation), and row ordering** as `src/finalize_ember.py` so results match the production model."),
        code(
            "feat_cols = json.loads((DATA_DIR / 'feature_columns.json').read_text(encoding='utf-8'))['feature_columns']\n"
            "y_train_all = pd.read_parquet(DATA_DIR / 'y_train.parquet')['Label'].to_numpy(dtype=np.int8)\n"
            "y_test_all = pd.read_parquet(DATA_DIR / 'y_test.parquet')['Label'].to_numpy(dtype=np.int8)\n\n"
            "TRAIN_SAMPLE_N = 60_000\n"
            "VAL_SAMPLE_N = 15_000\n\n"
            "def extract_rows(pq_path: Path, y_all: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:\n"
            "    order = np.argsort(indices)\n"
            "    sorted_idx = indices[order]\n"
            "    X_out = np.empty((len(indices), len(feat_cols)), dtype=np.float32)\n"
            "    pf = pq.ParquetFile(pq_path)\n"
            "    offset, pos = 0, 0\n"
            "    for batch in pf.iter_batches(batch_size=10_000, columns=feat_cols):\n"
            "        n = batch.num_rows\n"
            "        lo = np.searchsorted(sorted_idx, offset, side='left')\n"
            "        hi = np.searchsorted(sorted_idx, offset + n, side='left')\n"
            "        if hi > lo:\n"
            "            local = sorted_idx[lo:hi] - offset\n"
            "            df_b = batch.to_pandas()\n"
            "            X_out[order[lo:hi]] = df_b.iloc[local].to_numpy(dtype=np.float32)\n"
            "            pos += len(local)\n"
            "        offset += n\n"
            "    return X_out, y_all[indices]\n\n"
            "# Exact production draw: 60k train + 15k validation, stacked in the same order\n"
            "rng = np.random.default_rng(RANDOM_STATE)\n"
            "idx0 = np.where(y_train_all == 0)[0]\n"
            "idx1 = np.where(y_train_all == 1)[0]\n"
            "rng.shuffle(idx0)\n"
            "rng.shuffle(idx1)\n"
            "idx_tr_s = np.concatenate([idx0[:TRAIN_SAMPLE_N // 2], idx1[:TRAIN_SAMPLE_N // 2]])\n"
            "idx_va_s = np.concatenate([\n"
            "    idx0[TRAIN_SAMPLE_N // 2 : TRAIN_SAMPLE_N // 2 + VAL_SAMPLE_N // 2],\n"
            "    idx1[TRAIN_SAMPLE_N // 2 : TRAIN_SAMPLE_N // 2 + VAL_SAMPLE_N // 2],\n"
            "])\n\n"
            "X_tr_s, y_tr_s = extract_rows(DATA_DIR / 'X_train.parquet', y_train_all, idx_tr_s)\n"
            "X_va_s, y_va_s = extract_rows(DATA_DIR / 'X_train.parquet', y_train_all, idx_va_s)\n"
            "X_train = np.vstack([X_tr_s, X_va_s])\n"
            "y_train = np.concatenate([y_tr_s, y_va_s])\n"
            "del X_tr_s, X_va_s, y_tr_s, y_va_s\n\n"
            "print('X_train sample shape:', X_train.shape, '| dtype:', X_train.dtype)\n"
            "print('y_train balance:', pd.Series(y_train).value_counts().sort_index().to_dict())"
        ),
        md("## Step 3 — Train the LightGBM Model\nThese are the exact tuned hyperparameters used in MalShield PE."),
        code(
            "model = LGBMClassifier(\n"
            "    n_estimators=600,\n"
            "    num_leaves=127,\n"
            "    learning_rate=0.04,\n"
            "    colsample_bytree=0.4,\n"
            "    subsample=0.85,\n"
            "    min_child_samples=30,\n"
            "    max_bin=255,\n"
            "    n_jobs=-1,\n"
            "    random_state=RANDOM_STATE,\n"
            "    verbose=-1,\n"
            ")\n\n"
            "t0 = time.time()\n"
            "model.fit(X_train, y_train)\n"
            "print(f'Training finished in {time.time() - t0:.1f} seconds!')"
        ),
        md("## Step 4 — Evaluate on ALL Untouched Test Samples (Chunked Inference)\nWe score `X_test.parquet` in 10,000-row batches so peak memory stays low."),
        code(
            "pf_te = pq.ParquetFile(DATA_DIR / 'X_test.parquet')\n"
            "probs = np.empty(len(y_test_all), dtype=np.float32)\n"
            "pos = 0\n"
            "for batch in pf_te.iter_batches(batch_size=10_000, columns=feat_cols):\n"
            "    X_b = batch.to_pandas().to_numpy(dtype=np.float32, copy=False)\n"
            "    p = model.predict_proba(X_b)[:, 1].astype(np.float32)\n"
            "    probs[pos:pos + len(p)] = p\n"
            "    pos += len(p)\n\n"
            "preds = (probs >= 0.50).astype(np.int8)\n"
            "print(f'Accuracy : {accuracy_score(y_test_all, preds):.4f}')\n"
            "print(f'Precision: {precision_score(y_test_all, preds):.4f}')\n"
            "print(f'Recall   : {recall_score(y_test_all, preds):.4f}')\n"
            "print(f'F1-Score : {f1_score(y_test_all, preds):.4f}')\n"
            "print(f'ROC-AUC  : {roc_auc_score(y_test_all, probs):.4f}')"
        ),
        md("## Step 5 — Plot Confusion Matrix & ROC Curve"),
        code(
            "fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))\n\n"
            "# Confusion Matrix\n"
            "cm = confusion_matrix(y_test_all, preds)\n"
            "sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', cbar=False,\n"
            "            xticklabels=['Pred Goodware', 'Pred Malware'],\n"
            "            yticklabels=['Actual Goodware', 'Actual Malware'], ax=axes[0])\n"
            "axes[0].set_title('Confusion Matrix (Threshold = 0.50)')\n\n"
            "# ROC Curve\n"
            "fpr, tpr, _ = roc_curve(y_test_all, probs)\n"
            "auc = roc_auc_score(y_test_all, probs)\n"
            "axes[1].plot(fpr, tpr, lw=2.2, label=f'LightGBM (AUC = {auc:.4f})')\n"
            "axes[1].plot([0, 1], [0, 1], '--', color='gray', label='Random')\n"
            "axes[1].set_title('ROC Curve')\n"
            "axes[1].set_xlabel('False Positive Rate')\n"
            "axes[1].set_ylabel('True Positive Rate')\n"
            "axes[1].legend(loc='lower right')\n"
            "axes[1].grid(alpha=0.3)\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        md("## Step 6 — Save the Trained Model Safely\nWe save to a separate filename so the existing production `best_model.joblib` is preserved."),
        code(
            "SAVE_PATH = MODELS_DIR / 'notebook_lightgbm_repro.joblib'\n"
            "joblib.dump(model, SAVE_PATH, compress=3)\n"
            "print(f'Saved reproduced model to: {SAVE_PATH} ({SAVE_PATH.stat().st_size / (1024**2):.2f} MB)')"
        ),
    ])


def build_04_evaluation():
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    return _new_nb([
        md(
            "# 04 — Saved Model Evaluation (EMBER 2018 v2)\n\n"
            "This notebook loads the **existing saved production LightGBM model** (`models/ember_2018_v2/best_model.joblib`) and evaluates it directly on the **untouched test set** (`data/processed/ember_2018_v2/X_test.parquet`).\n\n"
            "### What We Show\n"
            "1. Loading the saved model and verifying the 2,342 feature schema\n"
            "2. Chunked test-set prediction (`199,939` rows)\n"
            "3. Complete `classification_report` (Goodware vs Malware)\n"
            "4. Confusion Matrix visualization\n"
            "5. Side-by-side comparison of actual vs. predicted labels on real samples"
        ),
        md("## Step 1 — Load Saved Model & Feature Schema"),
        code(
            "from pathlib import Path\n"
            "import json\n"
            "import joblib\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import pyarrow.parquet as pq\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "DATA_DIR = PROJECT_ROOT / 'data' / 'processed' / 'ember_2018_v2'\n"
            "MODELS_DIR = PROJECT_ROOT / 'models' / 'ember_2018_v2'\n\n"
            "model = joblib.load(MODELS_DIR / 'best_model.joblib')\n"
            "meta = json.loads((MODELS_DIR / 'model_metadata.json').read_text(encoding='utf-8'))\n"
            "feat_cols = meta['feature_columns']\n\n"
            "print('Loaded model:', meta['best_model_name'])\n"
            "print('Expected features:', len(feat_cols))"
        ),
        md("## Step 2 — Run Chunked Predictions on `X_test.parquet`"),
        code(
            "y_test = pd.read_parquet(DATA_DIR / 'y_test.parquet')['Label'].to_numpy(dtype=np.int8)\n"
            "pf_te = pq.ParquetFile(DATA_DIR / 'X_test.parquet')\n"
            "assert list(pf_te.schema_arrow.names) == feat_cols, 'Feature schema mismatch!'\n\n"
            "probs = np.empty(len(y_test), dtype=np.float32)\n"
            "pos = 0\n"
            "for batch in pf_te.iter_batches(batch_size=10_000, columns=feat_cols):\n"
            "    X_b = batch.to_pandas().to_numpy(dtype=np.float32, copy=False)\n"
            "    p = model.predict_proba(X_b)[:, 1].astype(np.float32)\n"
            "    probs[pos:pos + len(p)] = p\n"
            "    pos += len(p)\n\n"
            "preds = (probs >= 0.50).astype(np.int8)\n"
            "print(f'Evaluated {len(y_test):,} test samples | ROC-AUC = {roc_auc_score(y_test, probs):.5f}')"
        ),
        md("## Step 3 — Classification Report"),
        code(
            "print(classification_report(\n"
            "    y_test, preds,\n"
            "    target_names=['Goodware (0)', 'Malware (1)'],\n"
            "    digits=4\n"
            "))"
        ),
        md("## Step 4 — Confusion Matrix"),
        code(
            "cm = confusion_matrix(y_test, preds, labels=[0, 1])\n"
            "tn, fp, fn, tp = cm.ravel()\n"
            "fpr = fp / (fp + tn)\n"
            "print(f'TN={tn:,} | FP={fp:,} | FN={fn:,} | TP={tp:,} | FPR={100*fpr:.2f}%')\n\n"
            "plt.figure(figsize=(6, 4.8))\n"
            "sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', cbar=False,\n"
            "            xticklabels=['Predicted Goodware', 'Predicted Malware'],\n"
            "            yticklabels=['Actual Goodware', 'Actual Malware'])\n"
            "plt.title('MalShield PE — LightGBM Confusion Matrix')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        md("## Step 5 — Compare Actual vs. Predicted Labels on Sample Binaries"),
        code(
            "comparison = pd.DataFrame({\n"
            "    'Test Row': np.arange(20),\n"
            "    'Actual Label': np.where(y_test[:20] == 1, 'Malware (1)', 'Goodware (0)'),\n"
            "    'Predicted Label': np.where(preds[:20] == 1, 'Malware (1)', 'Goodware (0)'),\n"
            "    'Malware Probability': np.round(probs[:20], 5),\n"
            "    'Correct?': y_test[:20] == preds[:20],\n"
            "})\n"
            "comparison"
        ),
        md("## Summary\nContinue to **`05_SHAP_Explainability.ipynb`** to explain global feature importance, EMBER v2 feature-group contributions, and individual Malware vs. Goodware predictions using SHAP `TreeExplainer`."),
    ])


def build_05_shap():
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    return _new_nb([
        md(
            "# 05 — SHAP Explainability (EMBER 2018 v2 LightGBM)\n\n"
            "This notebook explains **why** the trained LightGBM model (`models/ember_2018_v2/best_model.joblib`) predicts **Malware** or **Goodware** using **SHAP** (*SHapley Additive exPlanations*) `TreeExplainer`.\n\n"
            "### What We Explain\n"
            "1. **Global Feature Importance** — Top 15 individual EMBER v2 features ranked by mean `|SHAP|` value\n"
            "2. **Feature-Group Importance** — Aggregated contribution of the 9 official EMBER v2 PE groups\n"
            "3. **SHAP Summary Beeswarm Plot** — Direction of impact (push toward Malware vs. Goodware)\n"
            "4. **Local Explanations** — Individual Malware sample vs. Goodware sample top drivers\n\n"
            "> We use the compact balanced `ui_samples.parquet` test subset (or stratified sample) so SHAP runs smoothly on low-RAM laptops without loading the full dataset."
        ),
        md("## Step 1 — Imports, Model Loading & EMBER v2 Feature Group Mapper"),
        code(
            "from pathlib import Path\n"
            "import json\n"
            "import joblib\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import shap\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "DATA_DIR = PROJECT_ROOT / 'data' / 'processed' / 'ember_2018_v2'\n"
            "MODELS_DIR = PROJECT_ROOT / 'models' / 'ember_2018_v2'\n\n"
            "model = joblib.load(MODELS_DIR / 'best_model.joblib')\n"
            "meta = json.loads((MODELS_DIR / 'model_metadata.json').read_text(encoding='utf-8'))\n"
            "feat_cols = meta['feature_columns']\n\n"
            "def ember_feature_group(col_name: str) -> str:\n"
            "    \"\"\"Map 1-indexed EMBER v2 column (F1..F2381) to its official feature group.\"\"\"\n"
            "    idx = int(col_name[1:]) - 1\n"
            "    if 0 <= idx <= 255: return 'Byte Histogram'\n"
            "    if 256 <= idx <= 511: return 'Byte-Entropy Histogram'\n"
            "    if 512 <= idx <= 615: return 'String Features'\n"
            "    if 616 <= idx <= 625: return 'General File Info'\n"
            "    if 626 <= idx <= 687: return 'Header File Info'\n"
            "    if 688 <= idx <= 942: return 'Section Info'\n"
            "    if 943 <= idx <= 2222: return 'Imports Info'\n"
            "    if 2223 <= idx <= 2350: return 'Exports Info'\n"
            "    if 2351 <= idx <= 2380: return 'Data Directories'\n"
            "    return 'Other'\n\n"
            "print('Loaded model:', meta['best_model_name'])\n"
            "print('Features    :', len(feat_cols))"
        ),
        md("## Step 2 — Load a Balanced Sample of Real Test Vectors & Compute SHAP Values\nWe pick **250 Goodware** (`Label = 0`) and **250 Malware** (`Label = 1`) real test samples from `ui_samples.parquet` and compute exact TreeSHAP values."),
        code(
            "ui_df = pd.read_parquet(DATA_DIR / 'ui_samples.parquet')\n"
            "rng = np.random.default_rng(42)\n"
            "good_df = ui_df[ui_df['Label'] == 0].sample(n=min(250, (ui_df['Label'] == 0).sum()), random_state=42)\n"
            "mal_df = ui_df[ui_df['Label'] == 1].sample(n=min(250, (ui_df['Label'] == 1).sum()), random_state=42)\n"
            "sample_df = pd.concat([good_df, mal_df], ignore_index=True)\n\n"
            "X_shap = sample_df[feat_cols].to_numpy(dtype=np.float32)\n"
            "y_shap = sample_df['Label'].to_numpy(dtype=np.int8)\n\n"
            "explainer = shap.TreeExplainer(model)\n"
            "raw_sv = explainer.shap_values(X_shap)\n"
            "if isinstance(raw_sv, list):\n"
            "    sv_mal = np.asarray(raw_sv[1])\n"
            "elif np.asarray(raw_sv).ndim == 3:\n"
            "    sv_mal = np.asarray(raw_sv)[:, :, 1]\n"
            "else:\n"
            "    sv_mal = np.asarray(raw_sv)\n\n"
            "print(f'Computed TreeSHAP matrix: {sv_mal.shape} (rows x features)')\n"
            "print(f'Expected base value (log-odds): {np.ravel(explainer.expected_value)[-1]:.4f}')"
        ),
        md("## Step 3 — Global Top-15 Feature Importance & Official Group Contributions\nMean `|SHAP|` measures the average magnitude by which each feature moves the model's log-odds output."),
        code(
            "mean_abs = np.mean(np.abs(sv_mal), axis=0)\n"
            "top_idx = np.argsort(mean_abs)[::-1][:15]\n"
            "top_df = pd.DataFrame({\n"
            "    'Feature': [feat_cols[i] for i in top_idx],\n"
            "    'EMBER Group': [ember_feature_group(feat_cols[i]) for i in top_idx],\n"
            "    'Mean |SHAP|': np.round(mean_abs[top_idx], 5),\n"
            "})\n"
            "display_cols = top_df.copy()\n\n"
            "# Aggregate across the 9 official EMBER v2 groups\n"
            "group_totals = {}\n"
            "for i, col in enumerate(feat_cols):\n"
            "    g = ember_feature_group(col)\n"
            "    group_totals[g] = group_totals.get(g, 0.0) + float(mean_abs[i])\n"
            "group_df = pd.DataFrame(\n"
            "    sorted(group_totals.items(), key=lambda kv: kv[1], reverse=True),\n"
            "    columns=['EMBER Feature Group', 'Total Mean |SHAP|']\n"
            ")\n"
            "print('Top 10 Global Features:')\n"
            "print(top_df.head(10).to_string(index=False))\n"
            "print('\\nFeature Group Totals:')\n"
            "print(group_df.to_string(index=False))"
        ),
        md("## Step 4 — Plot Global Bar Charts (Top 15 Features & 9 EMBER Groups)"),
        code(
            "fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))\n\n"
            "# Top 15 features\n"
            "labels = [f\"{r['Feature']} ({r['EMBER Group']})\" for _, r in top_df.iloc[::-1].iterrows()]\n"
            "axes[0].barh(labels, top_df.iloc[::-1]['Mean |SHAP|'], color='#22D3EE')\n"
            "axes[0].set_title('Top 15 Features by Mean |SHAP| (500 Test Samples)')\n"
            "axes[0].set_xlabel('Mean |SHAP| (log-odds impact)')\n"
            "axes[0].grid(axis='x', alpha=0.3)\n\n"
            "# 9 EMBER feature groups\n"
            "g_rev = group_df.iloc[::-1]\n"
            "axes[1].barh(g_rev['EMBER Feature Group'], g_rev['Total Mean |SHAP|'], color='#818CF8')\n"
            "axes[1].set_title('Total Mean |SHAP| by EMBER v2 Feature Group')\n"
            "axes[1].set_xlabel('Summed Mean |SHAP|')\n"
            "axes[1].grid(axis='x', alpha=0.3)\n\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        md("## Step 5 — SHAP Summary Beeswarm Plot (Top 15 Features)\nRed dots represent high feature values; blue dots represent low feature values. Positive SHAP pushes the prediction toward **Malware**; negative pushes toward **Goodware**."),
        code(
            "plt.figure(figsize=(10, 5.8))\n"
            "shap.summary_plot(\n"
            "    sv_mal[:, top_idx],\n"
            "    X_shap[:, top_idx],\n"
            "    feature_names=[f\"{feat_cols[i]} ({ember_feature_group(feat_cols[i])})\" for i in top_idx],\n"
            "    max_display=15,\n"
            "    show=False,\n"
            ")\n"
            "plt.title('SHAP Beeswarm Summary — Top 15 EMBER v2 Features')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        md("## Step 6 — Local Explanation: One Malware Sample vs. One Goodware Sample\nThis shows the top 8 features driving a single real prediction toward Malware (`+SHAP`) or Goodware (`-SHAP`)."),
        code(
            "probs = model.predict_proba(X_shap)[:, 1]\n"
            "mal_pos = int(np.argmax(np.where(y_shap == 1, probs, -1.0)))\n"
            "good_pos = int(np.argmin(np.where(y_shap == 0, probs, 2.0)))\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))\n"
            "for ax, pos, title in [\n"
            "    (axes[0], mal_pos, f'Malware Sample (P={probs[mal_pos]:.4f})'),\n"
            "    (axes[1], good_pos, f'Goodware Sample (P={probs[good_pos]:.4f})'),\n"
            "]:\n"
            "    sv_row = sv_mal[pos]\n"
            "    top_loc = np.argsort(np.abs(sv_row))[::-1][:8][::-1]\n"
            "    names = [f'{feat_cols[i]} ({ember_feature_group(feat_cols[i])})' for i in top_loc]\n"
            "    vals = sv_row[top_loc]\n"
            "    colors = ['#F43F5E' if v > 0 else '#10B981' for v in vals]\n"
            "    ax.barh(names, vals, color=colors)\n"
            "    ax.axvline(0, color='#64748B', linewidth=1.0)\n"
            "    ax.set_title(title)\n"
            "    ax.set_xlabel('SHAP Contribution (+ Malware / - Goodware)')\n"
            "    ax.grid(axis='x', alpha=0.3)\n"
            "plt.tight_layout()\n"
            "plt.show()\n\n"
            "# Also compare against the saved global SHAP artifact (computed on 1,000 test rows)\n"
            "saved_shap = json.loads((MODELS_DIR / 'shap_global.json').read_text(encoding='utf-8'))\n"
            "print(f'Reference saved shap_global.json ({saved_shap[\"samples_explained\"]} samples) top 5:')\n"
            "for row in saved_shap['top_features'][:5]:\n"
            "    print(f\"  {row['feature']:6s} ({row['group']:22s}) | mean |SHAP| = {row['mean_abs_shap']:.5f}\")"
        ),
        md("## Viva Takeaway\nSHAP confirms that **no single feature decides everything**. Instead, LightGBM combines signals across **Byte Histogram, String Features, Data Directories, Byte-Entropy Histogram, Imports, PE Headers, and Sections** — matching real Windows reverse-engineering practice."),
    ])


def main():
    outputs = {
        NB_DIR / "01_EMBER_Data_Inspection.ipynb": build_01_inspection(),
        NB_DIR / "02_EMBER_Data_Preprocessing.ipynb": build_02_preprocessing(),
        NB_DIR / "03_LightGBM_Model_Training.ipynb": build_03_training(),
        NB_DIR / "04_Model_Evaluation.ipynb": build_04_evaluation(),
        NB_DIR / "05_SHAP_Explainability.ipynb": build_05_shap(),
    }
    for path, nb in outputs.items():
        nbf.validate(nb)
        nbf.write(nb, path)
        print(f"Created & validated: {path}")


if __name__ == "__main__":
    main()
