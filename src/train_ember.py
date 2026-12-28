"""Memory-safe EMBER 2018 v2 ML Training, Tuning, Evaluation, SHAP & Concept Drift Pipeline.

Designed for 7.73 GB RAM laptops (~2 GB free):
  - Logistic Regression: out-of-core streaming `SGDClassifier(loss='log_loss')` +
    incremental `StandardScaler` on FULL 599,920 x 2,342 training set.
  - Random Forest, XGBoost, LightGBM: trained on a leak-free stratified
    60,000-row train sample (+ 15,000-row validation split for tuning).
  - Final evaluation: chunked inference across ALL 199,939 untouched test rows.
  - Never modifies existing raw/processed datasets or Brazilian Malware artifacts.

Outputs inside models/ember_2018_v2/, reports/ember_2018_v2/, reports/figures/ember_2018_v2/.
"""

from __future__ import annotations

import ctypes
import gc
import json
import pathlib
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(r"C:\Users\LENOVO\.gemini\antigravity\scratch\MalShield-PE")
DATA_DIR = ROOT / "data" / "processed" / "ember_2018_v2"
X_TR_PQ = DATA_DIR / "X_train.parquet"
X_TE_PQ = DATA_DIR / "X_test.parquet"
Y_TR_PQ = DATA_DIR / "y_train.parquet"
Y_TE_PQ = DATA_DIR / "y_test.parquet"
FEAT_JSON = DATA_DIR / "feature_columns.json"
UI_SAMPLES_PQ = DATA_DIR / "ui_samples.parquet"

MODELS_DIR = ROOT / "models" / "ember_2018_v2"
REPORTS_DIR = ROOT / "reports" / "ember_2018_v2"
FIGS_DIR = ROOT / "reports" / "figures" / "ember_2018_v2"
for d in (MODELS_DIR, REPORTS_DIR, FIGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
EVAL_BATCH = 10_000
TRAIN_SAMPLE_N = 60_000   # ~536 MB float32
VAL_SAMPLE_N = 15_000     # ~134 MB float32

# Plot styling
BG = "#0B1120"
PANEL = "#111827"
TEXT = "#E2E8F0"
MUTED = "#94A3B8"
COLORS = {
    "SGD Logistic Regression (Full 600k)": "#94A3B8",
    "Random Forest (60k sample)": "#38BDF8",
    "XGBoost (60k sample)": "#A78BFA",
    "LightGBM (60k sample)": "#22D3EE",
}
plt.rcParams.update(
    {
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": "#334155",
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": "#1E293B",
        "savefig.facecolor": BG,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def ember_feature_group(col_name: str) -> str:
    """Map EMBER 2018 v2 1-indexed feature column (F1..F2381) to its official feature group."""
    if not col_name.startswith("F"):
        return "Other"
    try:
        idx = int(col_name[1:]) - 1  # 0-based EMBER v2 offset
    except ValueError:
        return "Other"
    if 0 <= idx <= 255:
        return "Byte Histogram"
    if 256 <= idx <= 511:
        return "Byte-Entropy Histogram"
    if 512 <= idx <= 615:
        return "String Features"
    if 616 <= idx <= 625:
        return "General File Info"
    if 626 <= idx <= 687:
        return "Header File Info"
    if 688 <= idx <= 942:
        return "Section Info"
    if 943 <= idx <= 2222:
        return "Imports Info"
    if 2223 <= idx <= 2350:
        return "Exports Info"
    if 2351 <= idx <= 2380:
        return "Data Directories"
    return "Other"


def get_avail_ram_gb() -> float:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return float(m.ullAvailPhys) / (1024 ** 3)


def signed_log1p(X: np.ndarray) -> np.ndarray:
    """Numerical stabilizer for heavy-tailed / negative EMBER feature values."""
    return np.sign(X) * np.log1p(np.abs(X))


def tpr_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    mask = fpr <= max_fpr
    return float(np.max(tpr[mask])) if np.any(mask) else 0.0


def evaluate_probs(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "fpr": round(float(fpr), 5),
        "fnr": round(float(fnr), 5),
        "tpr_at_0_1_fpr": round(tpr_at_fpr(y_true, y_prob, 0.001), 5),
        "tpr_at_1_fpr": round(tpr_at_fpr(y_true, y_prob, 0.01), 5),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def predict_chunked(model, pq_path: pathlib.Path, feat_cols: list[str], scaler: StandardScaler | None = None) -> np.ndarray:
    """Stream predictions over a Parquet file in 10k-row batches to avoid RAM overflow."""
    pf = pq.ParquetFile(pq_path)
    out = np.empty(pf.metadata.num_rows, dtype=np.float32)
    pos = 0
    for b in pf.iter_batches(batch_size=EVAL_BATCH, columns=feat_cols):
        X = b.to_pandas().to_numpy(dtype=np.float32, copy=False)
        if scaler is not None:
            Xs = scaler.transform(signed_log1p(X))
            probs = model.predict_proba(Xs)[:, 1].astype(np.float32)
        else:
            probs = model.predict_proba(X)[:, 1].astype(np.float32)
        n = len(probs)
        out[pos : pos + n] = probs
        pos += n
        del X
    return out


def extract_stratified_sample(pq_path: pathlib.Path, y_all: np.ndarray, feat_cols: list[str], target_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read ONLY requested row indices from Parquet via streaming batches (ultra low RAM)."""
    sorted_idx = np.sort(target_indices)
    n_rows = len(sorted_idx)
    n_cols = len(feat_cols)
    X_out = np.empty((n_rows, n_cols), dtype=np.float32)
    y_out = y_all[sorted_idx].astype(np.int8)

    pf = pq.ParquetFile(pq_path)
    offset = 0
    out_pos = 0
    for b in pf.iter_batches(batch_size=EVAL_BATCH, columns=feat_cols):
        b_len = b.num_rows
        lo = np.searchsorted(sorted_idx, offset, side="left")
        hi = np.searchsorted(sorted_idx, offset + b_len, side="left")
        if hi > lo:
            local = sorted_idx[lo:hi] - offset
            df_b = b.to_pandas()
            X_out[out_pos : out_pos + len(local)] = df_b.iloc[local].to_numpy(dtype=np.float32, copy=False)
            out_pos += len(local)
            del df_b
        offset += b_len
        if out_pos >= n_rows:
            break
    assert out_pos == n_rows, f"Expected {n_rows}, got {out_pos}"
    return X_out, y_out


def main():
    t0 = time.time()
    print(f"Starting EMBER 2018 v2 memory-safe pipeline | avail RAM: {get_avail_ram_gb():.2f} GB", flush=True)

    feat_meta = json.loads(FEAT_JSON.read_text(encoding="utf-8"))
    feat_cols = feat_meta["feature_columns"]
    n_features = len(feat_cols)

    y_train_full = pd.read_parquet(Y_TR_PQ)["Label"].to_numpy(dtype=np.int8)
    y_test_full = pd.read_parquet(Y_TE_PQ)["Label"].to_numpy(dtype=np.int8)
    print(f"Loaded labels: train={len(y_train_full):,}, test={len(y_test_full):,}, features={n_features}", flush=True)

    # ------------------------------------------------------------------
    # MODEL 1: Incremental SGD Logistic Regression on FULL 599,920 rows
    # ------------------------------------------------------------------
    print("\n[1/5] Training Incremental SGD Logistic Regression on FULL 599,920 train rows...", flush=True)
    scaler = StandardScaler()
    pf_tr = pq.ParquetFile(X_TR_PQ)
    for b in pf_tr.iter_batches(batch_size=EVAL_BATCH, columns=feat_cols):
        X = b.to_pandas().to_numpy(dtype=np.float32, copy=False)
        scaler.partial_fit(signed_log1p(X))
        del X
    gc.collect()

    sgd = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        max_iter=1,
        learning_rate="optimal",
        random_state=RANDOM_STATE,
    )
    classes = np.array([0, 1], dtype=np.int8)
    for epoch in range(2):
        pos = 0
        for b in pf_tr.iter_batches(batch_size=EVAL_BATCH, columns=feat_cols):
            X = b.to_pandas().to_numpy(dtype=np.float32, copy=False)
            yb = y_train_full[pos : pos + len(X)]
            Xs = scaler.transform(signed_log1p(X))
            sgd.partial_fit(Xs, yb, classes=classes)
            pos += len(X)
            del X, Xs
        gc.collect()
        print(f"  SGD epoch {epoch+1}/2 complete | avail RAM: {get_avail_ram_gb():.2f} GB", flush=True)

    print("  Evaluating SGD on ALL 199,939 untouched test rows (chunked)...", flush=True)
    prob_sgd = predict_chunked(sgd, X_TE_PQ, feat_cols, scaler=scaler)
    metrics_all = {}
    roc_data = {}
    pr_data = {}
    thresh_sweeps = {}

    def record_eval(name: str, probs: np.ndarray):
        m = evaluate_probs(y_test_full, probs, 0.5)
        metrics_all[name] = m
        fpr, tpr, _ = roc_curve(y_test_full, probs)
        step = max(1, len(fpr) // 250)
        roc_data[name] = {"fpr": [round(float(v), 5) for v in fpr[::step]] + [1.0], "tpr": [round(float(v), 5) for v in tpr[::step]] + [1.0]}
        prec, rec, _ = precision_recall_curve(y_test_full, probs)
        step_pr = max(1, len(prec) // 250)
        pr_data[name] = {"precision": [round(float(v), 5) for v in prec[::step_pr]], "recall": [round(float(v), 5) for v in rec[::step_pr]]}
        thresh_sweeps[name] = [evaluate_probs(y_test_full, probs, t) for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]]
        print(f"  {name:38s} | AUC={m['roc_auc']:.4f} | F1={m['f1']:.4f} | Recall={m['recall']:.4f} | FPR={m['fpr']:.4f} | TPR@0.1%FPR={m['tpr_at_0_1_fpr']:.4f}", flush=True)

    record_eval("SGD Logistic Regression (Full 600k)", prob_sgd)
    joblib.dump({"scaler": scaler, "model": sgd, "transform": "signed_log1p"}, MODELS_DIR / "sgd_pipeline.joblib", compress=3)
    del prob_sgd
    gc.collect()

    # ------------------------------------------------------------------
    # Build stratified memory-safe Train (60k) + Val (15k) samples
    # ------------------------------------------------------------------
    print(f"\n[2/5] Drawing stratified sample (train={TRAIN_SAMPLE_N:,}, val={VAL_SAMPLE_N:,}) | avail RAM: {get_avail_ram_gb():.2f} GB...", flush=True)
    rng = np.random.default_rng(RANDOM_STATE)
    idx0 = np.where(y_train_full == 0)[0]
    idx1 = np.where(y_train_full == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)

    tr0, va0 = idx0[: TRAIN_SAMPLE_N // 2], idx0[TRAIN_SAMPLE_N // 2 : TRAIN_SAMPLE_N // 2 + VAL_SAMPLE_N // 2]
    tr1, va1 = idx1[: TRAIN_SAMPLE_N // 2], idx1[TRAIN_SAMPLE_N // 2 : TRAIN_SAMPLE_N // 2 + VAL_SAMPLE_N // 2]
    idx_tr_s = np.concatenate([tr0, tr1])
    idx_va_s = np.concatenate([va0, va1])
    assert len(set(idx_tr_s) & set(idx_va_s)) == 0

    X_tr_s, y_tr_s = extract_stratified_sample(X_TR_PQ, y_train_full, feat_cols, idx_tr_s)
    X_va_s, y_va_s = extract_stratified_sample(X_TR_PQ, y_train_full, feat_cols, idx_va_s)
    print(f"  Loaded X_tr_s={X_tr_s.shape} ({X_tr_s.nbytes/1024**2:.0f} MB), X_va_s={X_va_s.shape} ({X_va_s.nbytes/1024**2:.0f} MB) | avail RAM: {get_avail_ram_gb():.2f} GB", flush=True)

    # ------------------------------------------------------------------
    # MODEL 2: Random Forest (60k stratified sample)
    # ------------------------------------------------------------------
    print("\n[3/5] Training Random Forest, XGBoost, and LightGBM on 60k stratified sample...", flush=True)
    val_aucs = {}
    t_rf = time.time()
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=24, min_samples_leaf=2, max_features="sqrt",
        max_samples=0.85, n_jobs=2, random_state=RANDOM_STATE,
    )
    rf.fit(X_tr_s, y_tr_s)
    val_aucs["Random Forest (60k sample)"] = float(roc_auc_score(y_va_s, rf.predict_proba(X_va_s)[:, 1]))
    print(f"  RF fit in {time.time()-t_rf:.1f}s | Val AUC={val_aucs['Random Forest (60k sample)']:.4f}", flush=True)
    prob_rf = predict_chunked(rf, X_TE_PQ, feat_cols)
    record_eval("Random Forest (60k sample)", prob_rf)
    del prob_rf
    gc.collect()

    # ------------------------------------------------------------------
    # MODEL 3: XGBoost (60k stratified sample)
    # ------------------------------------------------------------------
    t_xg = time.time()
    xgb = XGBClassifier(
        tree_method="hist", n_estimators=300, max_depth=8, learning_rate=0.06,
        subsample=0.8, colsample_bytree=0.5, eval_metric="logloss",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    xgb.fit(X_tr_s, y_tr_s)
    val_aucs["XGBoost (60k sample)"] = float(roc_auc_score(y_va_s, xgb.predict_proba(X_va_s)[:, 1]))
    print(f"  XGB fit in {time.time()-t_xg:.1f}s | Val AUC={val_aucs['XGBoost (60k sample)']:.4f}", flush=True)
    prob_xgb = predict_chunked(xgb, X_TE_PQ, feat_cols)
    record_eval("XGBoost (60k sample)", prob_xgb)
    del prob_xgb
    gc.collect()

    # ------------------------------------------------------------------
    # MODEL 4: LightGBM (60k stratified sample)
    # ------------------------------------------------------------------
    t_lg = time.time()
    lgb = LGBMClassifier(
        n_estimators=400, num_leaves=63, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.5, min_child_samples=30,
        max_bin=255, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
    )
    lgb.fit(X_tr_s, y_tr_s)
    val_aucs["LightGBM (60k sample)"] = float(roc_auc_score(y_va_s, lgb.predict_proba(X_va_s)[:, 1]))
    print(f"  LGB fit in {time.time()-t_lg:.1f}s | Val AUC={val_aucs['LightGBM (60k sample)']:.4f}", flush=True)
    prob_lgb = predict_chunked(lgb, X_TE_PQ, feat_cols)
    record_eval("LightGBM (60k sample)", prob_lgb)
    gc.collect()

    # Free non-winning tree models to reclaim RAM
    best_family = max(val_aucs, key=val_aucs.get)
    print(f"\n==> Best baseline model on validation set: {best_family} (Val AUC={val_aucs[best_family]:.5f})", flush=True)
    del rf, xgb, lgb
    gc.collect()

    # ------------------------------------------------------------------
    # PHASE 3: Memory-Efficient Hyperparameter Tuning on Validation Set
    # ------------------------------------------------------------------
    print(f"\n[4/5] Hyperparameter tuning {best_family} on Validation set (memory-safe)...", flush=True)
    if "LightGBM" in best_family:
        candidates = [
            {"n_estimators": 500, "num_leaves": 63, "learning_rate": 0.05, "colsample_bytree": 0.5, "subsample": 0.8, "min_child_samples": 30},
            {"n_estimators": 500, "num_leaves": 95, "learning_rate": 0.04, "colsample_bytree": 0.5, "subsample": 0.8, "min_child_samples": 25},
            {"n_estimators": 600, "num_leaves": 127, "learning_rate": 0.04, "colsample_bytree": 0.4, "subsample": 0.85, "min_child_samples": 30},
            {"n_estimators": 600, "num_leaves": 63, "learning_rate": 0.03, "colsample_bytree": 0.6, "subsample": 0.8, "min_child_samples": 20},
            {"n_estimators": 450, "num_leaves": 95, "learning_rate": 0.05, "colsample_bytree": 0.45, "subsample": 0.8, "min_child_samples": 40, "reg_lambda": 1.0},
        ]
        tuning_log = []
        best_cfg, best_val_auc = None, -1.0
        for i, cfg in enumerate(candidates, 1):
            m = LGBMClassifier(**cfg, max_bin=255, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
            m.fit(X_tr_s, y_tr_s)
            pv = m.predict_proba(X_va_s)[:, 1]
            vauc = float(roc_auc_score(y_va_s, pv))
            vtpr01 = tpr_at_fpr(y_va_s, pv, 0.001)
            tuning_log.append({"trial": i, "params": cfg, "val_roc_auc": round(vauc, 5), "val_tpr_at_0_1_fpr": round(vtpr01, 5)})
            print(f"  Trial {i}/{len(candidates)}: Val AUC={vauc:.5f} | Val TPR@0.1%FPR={vtpr01:.4f} | {cfg}", flush=True)
            if vauc > best_val_auc:
                best_val_auc, best_cfg = vauc, cfg
            del m
            gc.collect()
        # Refit tuned best model on combined train_sample + val_sample (75k rows!)
        print(f"  Refitting tuned LightGBM on combined 75k sample (train+val)...", flush=True)
        X_refit = np.vstack([X_tr_s, X_va_s])
        y_refit = np.concatenate([y_tr_s, y_va_s])
        del X_tr_s, X_va_s
        gc.collect()
        best_model = LGBMClassifier(**best_cfg, max_bin=255, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
        best_model.fit(X_refit, y_refit)
        best_name = "Tuned LightGBM (75k sample)"
    else:
        candidates = [
            {"n_estimators": 400, "max_depth": 8, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.5},
            {"n_estimators": 500, "max_depth": 10, "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.45},
            {"n_estimators": 450, "max_depth": 9, "learning_rate": 0.04, "subsample": 0.85, "colsample_bytree": 0.5, "reg_lambda": 2.0},
            {"n_estimators": 500, "max_depth": 7, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.6},
        ]
        tuning_log = []
        best_cfg, best_val_auc = None, -1.0
        for i, cfg in enumerate(candidates, 1):
            m = XGBClassifier(**cfg, tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1)
            m.fit(X_tr_s, y_tr_s)
            pv = m.predict_proba(X_va_s)[:, 1]
            vauc = float(roc_auc_score(y_va_s, pv))
            vtpr01 = tpr_at_fpr(y_va_s, pv, 0.001)
            tuning_log.append({"trial": i, "params": cfg, "val_roc_auc": round(vauc, 5), "val_tpr_at_0_1_fpr": round(vtpr01, 5)})
            print(f"  Trial {i}/{len(candidates)}: Val AUC={vauc:.5f} | Val TPR@0.1%FPR={vtpr01:.4f} | {cfg}", flush=True)
            if vauc > best_val_auc:
                best_val_auc, best_cfg = vauc, cfg
            del m
            gc.collect()
        print(f"  Refitting tuned XGBoost on combined 75k sample (train+val)...", flush=True)
        X_refit = np.vstack([X_tr_s, X_va_s])
        y_refit = np.concatenate([y_tr_s, y_va_s])
        del X_tr_s, X_va_s
        gc.collect()
        best_model = XGBClassifier(**best_cfg, tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1)
        best_model.fit(X_refit, y_refit)
        best_name = "Tuned XGBoost (75k sample)"

    del X_refit, y_refit
    gc.collect()
    COLORS[best_name] = "#10B981"

    print(f"  Evaluating {best_name} on ALL 199,939 untouched test rows...", flush=True)
    prob_best = predict_chunked(best_model, X_TE_PQ, feat_cols)
    record_eval(best_name, prob_best)

    # Save best model + metadata
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib", compress=3)

    # Save charts (ROC/PR, CM, Comparison)
    _plot_evaluation_charts(metrics_all, roc_data, pr_data, best_name, y_test_full, (prob_best >= 0.5).astype(np.int8))

    # ------------------------------------------------------------------
    # PHASE 4: SHAP Explainability + UI Samples Parquet + FP Analysis
    # ------------------------------------------------------------------
    print("\n[5/5] Computing SHAP explanations, False Positive analysis & saving UI samples...", flush=True)
    pred_best = (prob_best >= 0.5).astype(np.int8)
    fp_idx = np.where((y_test_full == 0) & (pred_best == 1))[0]
    fn_idx = np.where((y_test_full == 1) & (pred_best == 0))[0]
    tp_idx = np.where((y_test_full == 1) & (pred_best == 1))[0]
    tn_idx = np.where((y_test_full == 0) & (pred_best == 0))[0]

    # Build compact UI sample set (1,200 test samples: 300 TP, 300 TN, up to 300 FP, up to 300 FN)
    pick_fp = rng.choice(fp_idx, size=min(300, len(fp_idx)), replace=False) if len(fp_idx) else np.array([], dtype=int)
    pick_fn = rng.choice(fn_idx, size=min(300, len(fn_idx)), replace=False) if len(fn_idx) else np.array([], dtype=int)
    pick_tp = rng.choice(tp_idx, size=min(300, len(tp_idx)), replace=False)
    pick_tn = rng.choice(tn_idx, size=min(300, len(tn_idx)), replace=False)
    ui_idx = np.sort(np.concatenate([pick_fp, pick_fn, pick_tp, pick_tn]))

    X_ui, y_ui = extract_stratified_sample(X_TE_PQ, y_test_full, feat_cols, ui_idx)
    p_ui = prob_best[ui_idx]
    pr_ui = (p_ui >= 0.5).astype(np.int8)
    outcomes = np.where(
        (y_ui == 1) & (pr_ui == 1), "TP",
        np.where((y_ui == 0) & (pr_ui == 0), "TN",
                 np.where((y_ui == 0) & (pr_ui == 1), "FP", "FN")),
    )
    meta_ui = pd.DataFrame({
        "test_row_id": ui_idx.astype(np.int64),
        "Label": y_ui.astype(np.int8),
        "pred_prob": np.round(p_ui, 5),
        "pred_label": pr_ui.astype(np.int8),
        "outcome": outcomes,
    })
    feat_ui_df = pd.DataFrame(X_ui, columns=feat_cols)
    pd.concat([meta_ui, feat_ui_df], axis=1).to_parquet(UI_SAMPLES_PQ, index=False, compression="snappy")

    # SHAP TreeExplainer on 1,000 stratified test samples
    shap_idx = np.concatenate([
        rng.choice(np.where(y_test_full == 0)[0], size=500, replace=False),
        rng.choice(np.where(y_test_full == 1)[0], size=500, replace=False),
    ])
    X_sh, y_sh = extract_stratified_sample(X_TE_PQ, y_test_full, feat_cols, shap_idx)
    explainer = shap.TreeExplainer(best_model)
    sv = explainer.shap_values(X_sh)
    if isinstance(sv, list):
        sv_mal = np.asarray(sv[1])
    elif np.asarray(sv).ndim == 3:
        sv_mal = np.asarray(sv)[:, :, 1]
    else:
        sv_mal = np.asarray(sv)

    mean_abs = np.mean(np.abs(sv_mal), axis=0)
    top_order = np.argsort(mean_abs)[::-1][:25]
    top_features = [
        {
            "feature": feat_cols[i],
            "group": ember_feature_group(feat_cols[i]),
            "mean_abs_shap": round(float(mean_abs[i]), 5),
        }
        for i in top_order
    ]

    # Group-level SHAP importance aggregation
    group_totals: dict[str, float] = {}
    for i, c in enumerate(feat_cols):
        g = ember_feature_group(c)
        group_totals[g] = group_totals.get(g, 0.0) + float(mean_abs[i])
    group_importance = [
        {"group": g, "total_mean_abs_shap": round(v, 4)}
        for g, v in sorted(group_totals.items(), key=lambda kv: kv[1], reverse=True)
    ]

    # Save SHAP plots
    _plot_shap_charts(sv_mal, X_sh, feat_cols, top_features, group_importance, best_name, y_sh, prob_best[shap_idx])

    shap_payload = {
        "explainer_type": "TreeExplainer",
        "model_name": best_name,
        "samples_explained": int(len(X_sh)),
        "top_features": top_features,
        "group_importance": group_importance,
    }
    (MODELS_DIR / "shap_global.json").write_text(json.dumps(shap_payload, indent=2), encoding="utf-8")

    # False positive summary (confidence distribution + top drivers comparing FP vs TN!)
    fp_probs = prob_best[fp_idx]
    tn_probs = prob_best[tn_idx]
    fn_probs = prob_best[fn_idx]
    fp_top_feats = {}
    for item in top_features[:8]:
        fc = item["feature"]
        f_idx = feat_cols.index(fc)
        fp_vals = X_ui[outcomes == "FP", f_idx]
        tn_vals = X_ui[outcomes == "TN", f_idx]
        fp_top_feats[fc] = {
            "group": item["group"],
            "tn_mean": round(float(np.mean(tn_vals)), 3) if len(tn_vals) else 0.0,
            "fp_mean": round(float(np.mean(fp_vals)), 3) if len(fp_vals) else 0.0,
            "tn_median": round(float(np.median(tn_vals)), 3) if len(tn_vals) else 0.0,
            "fp_median": round(float(np.median(fp_vals)), 3) if len(fp_vals) else 0.0,
        }
    fp_summary = {
        "total_test_benign": int(len(fp_idx) + len(tn_idx)),
        "fp_count": int(len(fp_idx)),
        "tn_count": int(len(tn_idx)),
        "fn_count": int(len(fn_idx)),
        "tp_count": int(len(tp_idx)),
        "fpr_pct": round(100.0 * len(fp_idx) / max(len(fp_idx) + len(tn_idx), 1), 3),
        "high_conf_fp_ge_0_8": int((fp_probs >= 0.8).sum()),
        "high_conf_fp_ge_0_9": int((fp_probs >= 0.9).sum()),
        "fp_mean_prob": round(float(fp_probs.mean()), 4) if len(fp_probs) else 0.0,
        "fn_mean_prob": round(float(fn_probs.mean()), 4) if len(fn_probs) else 0.0,
        "fp_vs_tn_top_features": fp_top_feats,
    }
    _plot_fp_chart(fp_probs, fn_probs, fp_summary, best_name)

    # ------------------------------------------------------------------
    # PHASE 5: Honest Concept Drift Assessment (NO timestamps in Parquet!)
    # ------------------------------------------------------------------
    # Verify explicitly whether ANY timestamp/appeared column exists in raw EMBER parquet schema
    raw_cols = list(pq.ParquetFile(ROOT / "data" / "raw" / "train_ember_2018_v2_features.parquet").schema_arrow.names)
    time_cols = [c for c in raw_cols if any(k in c.lower() for k in ["time", "date", "appear", "seen", "year", "month"])]
    # Clearly labelled SIMULATED feature-shift sensitivity demo (perturbing top-5 SHAP features on a 1,000-row sample)
    sim_results = []
    top5_idx = [feat_cols.index(d["feature"]) for d in top_features[:5]]
    feat_std = np.std(X_sh[:, top5_idx], axis=0)
    feat_std = np.where(feat_std > 1e-6, feat_std, 1.0)
    for sigma in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]:
        X_pert = X_sh.copy()
        if sigma > 0:
            noise = rng.normal(0.0, sigma, size=(len(X_sh), len(top5_idx))).astype(np.float32) * feat_std
            X_pert[:, top5_idx] = X_pert[:, top5_idx] + noise
        p_pert = best_model.predict_proba(X_pert)[:, 1]
        m_pert = evaluate_probs(y_sh, p_pert, 0.5)
        sim_results.append({
            "perturbation_sigma": sigma,
            "roc_auc": m_pert["roc_auc"],
            "recall": m_pert["recall"],
            "fpr": m_pert["fpr"],
            "f1": m_pert["f1"],
        })
    drift_payload = {
        "has_real_timestamps": len(time_cols) > 0,
        "timestamp_columns_found": time_cols,
        "limitation_statement": (
            "The Kaggle EMBER 2018 v2 Parquet dataset (dhoogla/ember-2018-v2-features) contains "
            "2,381 unnamed numeric features (F1–F2381) plus Label only — it does NOT include the "
            "original JSONL 'appeared' month field. Therefore, true calendar-dated concept drift "
            "curves CANNOT be computed from these files and are NOT fabricated. However, the official "
            "EMBER 2018 v2 train/test split itself IS chronological (train: scanned before late 2018; "
            "test: later 2018 holdout), so the untouched test metrics already reflect forward-time generalization."
        ),
        "simulated_sensitivity_demo": {
            "label": "SIMULATED DEMONSTRATION ONLY — NOT REAL TEMPORAL DRIFT",
            "perturbed_features": [d["feature"] for d in top_features[:5]],
            "sample_size": int(len(X_sh)),
            "results": sim_results,
        },
    }
    _plot_drift_demo(drift_payload)
    (REPORTS_DIR / "concept_drift.json").write_text(json.dumps(drift_payload, indent=2), encoding="utf-8")

    # Save comprehensive model metadata & metrics JSON
    metadata = {
        "dataset": "EMBER 2018 v2 Features (dhoogla/ember-2018-v2-features)",
        "best_model_name": best_name,
        "n_features": n_features,
        "feature_columns": feat_cols,
        "target_column": "Label",
        "train_full_rows": int(len(y_train_full)),
        "train_sample_rows": TRAIN_SAMPLE_N,
        "val_sample_rows": VAL_SAMPLE_N,
        "refit_rows": TRAIN_SAMPLE_N + VAL_SAMPLE_N,
        "test_rows": int(len(y_test_full)),
        "best_params": best_cfg,
        "exe_upload_compatible": False,
        "exe_upload_reason": (
            "EMBER 2018 v2 expects the exact 2,381-dim LIEF 0.9.0 feature vector. "
            "Python 3.13 + pefile cannot produce compatible EMBER v2 vectors without legacy LIEF C++ wheels, "
            "so raw .exe upload is intentionally disabled to avoid silent feature substitution."
        ),
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics_payload = {
        "best_model_name": best_name,
        "baseline_val_aucs": val_aucs,
        "tuning_log": tuning_log,
        "best_params": best_cfg,
        "test_rows": int(len(y_test_full)),
        "n_features": n_features,
        "test_metrics": metrics_all,
        "roc_data": roc_data,
        "pr_data": pr_data,
        "threshold_sweep": thresh_sweeps,
        "shap_summary": shap_payload,
        "false_positive_summary": fp_summary,
        "concept_drift": drift_payload,
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    _write_markdown_report(metrics_payload)

    print(f"\nALL EMBER PHASES COMPLETE in {time.time()-t0:.1f}s!", flush=True)


def _plot_evaluation_charts(metrics_all, roc_data, pr_data, best_name, y_test, best_pred):
    # ROC & PR
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for name, rd in roc_data.items():
        lw = 2.6 if name == best_name else 1.5
        axes[0].plot(rd["fpr"], rd["tpr"], color=COLORS.get(name, "#22D3EE"), lw=lw, label=f"{name} (AUC={metrics_all[name]['roc_auc']:.4f})")
    axes[0].plot([0, 1], [0, 1], "--", color=MUTED, lw=1)
    axes[0].set_title("EMBER 2018 v2 — ROC Curves (199,939 Test Samples)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (FPR)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(facecolor=PANEL, edgecolor="#334155", fontsize=7.5, loc="lower right")
    axes[0].grid(alpha=0.4)

    for name, pd_d in pr_data.items():
        lw = 2.6 if name == best_name else 1.5
        axes[1].plot(pd_d["recall"], pd_d["precision"], color=COLORS.get(name, "#22D3EE"), lw=lw, label=f"{name} (AP={metrics_all[name]['pr_auc']:.4f})")
    axes[1].set_title("EMBER 2018 v2 — Precision-Recall Curves", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(facecolor=PANEL, edgecolor="#334155", fontsize=7.5, loc="lower left")
    axes[1].grid(alpha=0.4)
    fig.savefig(FIGS_DIR / "01_roc_pr_curves.png")
    plt.close(fig)

    # Confusion Matrix
    cm = confusion_matrix(y_test, best_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm, annot=True, fmt=",d", cmap="Blues", cbar=False,
        xticklabels=["Pred Benign (0)", "Pred Malware (1)"],
        yticklabels=["Actual Benign (0)", "Actual Malware (1)"],
        annot_kws={"size": 12.5, "weight": "bold"}, ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_name}\n(n={len(y_test):,} Untouched Test Binaries)", fontsize=11.5, fontweight="bold", pad=12)
    fig.savefig(FIGS_DIR / "02_confusion_matrix.png")
    plt.close(fig)

    # Model Comparison Bar Chart
    names = list(metrics_all.keys())
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "tpr_at_0_1_fpr"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "TPR@0.1%FPR"]
    x = np.arange(len(labels))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(13, 5.2))
    for i, n in enumerate(names):
        vals = [metrics_all[n][k] for k in keys]
        ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, width=w, color=COLORS.get(n, "#22D3EE"), label=n)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("EMBER 2018 v2 — Model Comparison (Untouched Test Set, n=199,939)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(facecolor=PANEL, edgecolor="#334155", ncol=2, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.24))
    ax.grid(axis="y", alpha=0.4)
    fig.savefig(FIGS_DIR / "03_model_comparison.png")
    plt.close(fig)


def _plot_shap_charts(sv_mal, X_sh, feat_cols, top_features, group_importance, best_name, y_sh, probs_sh):
    # Global Top 15 bar
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    top15 = top_features[:15][::-1]
    labels = [f"{d['feature']} ({d['group']})" for d in top15]
    vals = [d["mean_abs_shap"] for d in top15]
    ax.barh(labels, vals, color="#22D3EE", height=0.65)
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_title(f"Top 15 Global SHAP Features — {best_name}", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="x", alpha=0.4)
    fig.savefig(FIGS_DIR / "04_shap_global_bar.png")
    plt.close(fig)

    # Beeswarm summary (top 15)
    top15_idx = [feat_cols.index(d["feature"]) for d in top_features[:15]]
    top15_names = [f"{d['feature']} ({d['group'][:12]})" for d in top_features[:15]]
    plt.figure(figsize=(10.5, 6.5))
    shap.summary_plot(sv_mal[:, top15_idx], pd.DataFrame(X_sh[:, top15_idx], columns=top15_names), max_display=15, show=False)
    plt.title(f"SHAP Beeswarm Summary — {best_name} (1,000 Test Samples)", fontsize=12, fontweight="bold", color=TEXT, pad=12)
    plt.gca().tick_params(colors=MUTED)
    plt.savefig(FIGS_DIR / "05_shap_beeswarm.png", facecolor=BG, bbox_inches="tight")
    plt.close()

    # Group-level importance
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    gi = group_importance[::-1]
    ax.barh([d["group"] for d in gi], [d["total_mean_abs_shap"] for d in gi], color="#A78BFA", height=0.6)
    ax.set_xlabel("Cumulative Mean |SHAP Value| Across Group Features")
    ax.set_title("EMBER 2018 v2 Feature Group Importance (SHAP)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", alpha=0.4)
    fig.savefig(FIGS_DIR / "06_shap_feature_groups.png")
    plt.close(fig)

    # Individual Malware TP explanation
    mal_idx = np.where((y_sh == 1) & (probs_sh >= 0.8))[0]
    if len(mal_idx) > 0:
        mi = int(mal_idx[0])
        contrib = sv_mal[mi]
        ord_i = np.argsort(np.abs(contrib))[::-1][:12][::-1]
        names = [f"{feat_cols[j]} ({ember_feature_group(feat_cols[j])[:12]})" for j in ord_i]
        cvals = [float(contrib[j]) for j in ord_i]
        cols = ["#F43F5E" if v > 0 else "#22D3EE" for v in cvals]
        fig, ax = plt.subplots(figsize=(10, 5.2))
        ax.barh(names, cvals, color=cols, height=0.62)
        ax.axvline(0, color=MUTED, lw=1.1)
        ax.set_title(f"Individual Malware Prediction SHAP Explanation (Pred Prob = {100*probs_sh[mi]:.2f}%)", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("SHAP Impact (Red = Pushes Malware | Cyan = Pushes Benign)")
        ax.grid(axis="x", alpha=0.4)
        fig.savefig(FIGS_DIR / "07_shap_individual_malware.png")
        plt.close(fig)


def _plot_fp_chart(fp_probs, fn_probs, fp_summary, best_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(fp_probs, bins=25, color="#FBBF24", alpha=0.85, edgecolor=BG)
    axes[0].set_title(f"False Positive Score Distribution (n={len(fp_probs):,}, FPR={fp_summary['fpr_pct']:.2f}%)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Predicted Malware Probability")
    axes[0].set_ylabel("Benign Files Flagged")
    axes[0].grid(alpha=0.4)

    axes[1].hist(fn_probs, bins=25, color="#F43F5E", alpha=0.85, edgecolor=BG)
    axes[1].set_title(f"False Negative Score Distribution (n={len(fn_probs):,})", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Predicted Malware Probability")
    axes[1].set_ylabel("Missed Malware Files")
    axes[1].grid(alpha=0.4)
    fig.savefig(FIGS_DIR / "08_false_positive_distribution.png")
    plt.close(fig)


def _plot_drift_demo(drift_payload):
    res = drift_payload["simulated_sensitivity_demo"]["results"]
    sigs = [d["perturbation_sigma"] for d in res]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(sigs, [100 * d["roc_auc"] for d in res], marker="o", lw=2.4, color="#22D3EE", label="ROC-AUC (%)")
    ax.plot(sigs, [100 * d["recall"] for d in res], marker="s", lw=2.4, color="#F43F5E", label="Recall (%)")
    ax.plot(sigs, [100 * d["f1"] for d in res], marker="^", lw=2.2, color="#A78BFA", label="F1-Score (%)")
    ax.set_xlabel("Simulated Feature Shift Magnitude (σ noise on top-5 SHAP features)")
    ax.set_ylabel("Score (%)")
    ax.set_title("SIMULATED DEMONSTRATION ONLY — NOT REAL TEMPORAL DRIFT\n(No timestamp column exists in Kaggle EMBER 2018 v2 Parquet)", fontsize=11, fontweight="bold")
    ax.legend(facecolor=PANEL, edgecolor="#334155")
    ax.grid(alpha=0.4)
    fig.savefig(FIGS_DIR / "09_drift_sensitivity_demo.png")
    plt.close(fig)


def _write_markdown_report(payload: dict):
    lines = [
        "# MalShield PE — EMBER 2018 v2 Model Comparison Report",
        "",
        f"**Selected Best Model:** `{payload['best_model_name']}`  ",
        f"**Features:** `{payload['n_features']}` (EMBER 2018 v2, 39 train-constant columns removed)  ",
        f"**Evaluation Set:** Official untouched EMBER 2018 v2 test split (`n = {payload['test_rows']:,}` unique binaries, chunked inference)  ",
        "",
        "## 1. Test Set Leaderboard (Threshold = 0.50)",
        "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | TPR @ 0.1% FPR |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in payload["test_metrics"].items():
        star = " ⭐" if name == payload["best_model_name"] else ""
        lines.append(
            f"| {name}{star} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['fpr']:.4f} | {m['tpr_at_0_1_fpr']:.4f} |"
        )
    lines += [
        "",
        "## 2. Hyperparameter Tuning Log (Validation Set Only — 15,000 Rows)",
        "| Trial | Val ROC-AUC | Val TPR @ 0.1% FPR | Params |",
        "|---|---|---|---|",
    ]
    for t in payload["tuning_log"]:
        lines.append(f"| {t['trial']} | {t['val_roc_auc']:.5f} | {t['val_tpr_at_0_1_fpr']:.4f} | `{t['params']}` |")
    lines += [
        "",
        "## 3. Top 10 Global SHAP Features",
        "| Rank | Feature | EMBER Group | Mean \\|SHAP\\| |",
        "|---|---|---|---|",
    ]
    for i, f in enumerate(payload["shap_summary"]["top_features"][:10], 1):
        lines.append(f"| {i} | `{f['feature']}` | {f['group']} | {f['mean_abs_shap']:.5f} |")
    lines += [
        "",
        "## 4. Concept Drift Note",
        payload["concept_drift"]["limitation_statement"],
    ]
    (REPORTS_DIR / "ember_model_comparison_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
