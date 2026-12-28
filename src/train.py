"""MalShield PE — Complete Leakage-Safe Training, Tuning, Evaluation, SHAP & Concept Drift Pipeline.

Outputs:
  - models/best_model.joblib
  - models/all_models.joblib (Logistic Regression, Random Forest, XGBoost, LightGBM)
  - models/model_metadata.json
  - models/shap_background.parquet
  - data/processed/ui_samples.parquet (lightweight test samples for Streamlit Cloud)
  - reports/metrics.json
  - reports/false_positive_analysis.csv
  - reports/concept_drift.json
  - reports/model_comparison_report.md
  - reports/figures/08_*.png .. 14_*.png
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lightgbm import LGBMClassifier
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from src.config import (
    CLEANED_CSV,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
)
from src.features import LOG_TRANSFORM_COLS, engineer_features

warnings.filterwarnings("ignore")

# Dark cybersecurity plot theme
BG = "#0B1120"
PANEL = "#111827"
TEXT = "#E2E8F0"
MUTED = "#94A3B8"
COLORS = {
    "Logistic Regression": "#94A3B8",
    "Random Forest": "#38BDF8",
    "XGBoost": "#A78BFA",
    "LightGBM": "#22D3EE",
}
MALWARE_COLOR = "#F43F5E"
BENIGN_COLOR = "#22D3EE"
WARN = "#FBBF24"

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


def _log_transform_indices(col_names: list[str]) -> list[int]:
    return [i for i, c in enumerate(col_names) if c in LOG_TRANSFORM_COLS]


def _make_log_fn(idxs: list[int]):
    def _fn(arr):
        a = np.asarray(arr, dtype=np.float64).copy()
        if idxs:
            a[:, idxs] = np.log1p(np.maximum(a[:, idxs], 0.0))
        return a
    return _fn


def _log_safe_matrix(X: np.ndarray, idxs: list[int]) -> np.ndarray:
    a = np.asarray(X, dtype=np.float64).copy()
    if idxs:
        a[:, idxs] = np.log1p(np.maximum(a[:, idxs], 0.0))
    return a


class LogStandardScalerPipeline:
    """Picklable wrapper for log1p + StandardScaler + LogisticRegression (no lambdas/closures)."""

    def __init__(self, log_indices: list[int], C: float = 1.0, max_iter: int = 1000):
        self.log_indices = list(log_indices)
        self.C = C
        self.max_iter = max_iter
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            C=C, max_iter=max_iter, class_weight="balanced", random_state=RANDOM_STATE, solver="lbfgs"
        )

    def fit(self, X, y):
        Xt = _log_safe_matrix(X, self.log_indices)
        Xs = self.scaler.fit_transform(Xt)
        self.clf.fit(Xs, y)
        return self

    def predict(self, X):
        Xt = _log_safe_matrix(X, self.log_indices)
        return self.clf.predict(self.scaler.transform(Xt))

    def predict_proba(self, X):
        Xt = _log_safe_matrix(X, self.log_indices)
        return self.clf.predict_proba(self.scaler.transform(Xt))


def tpr_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    mask = fpr <= max_fpr
    if not np.any(mask):
        return 0.0
    return float(np.max(tpr[mask]))


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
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


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI) between reference and target distributions."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e = e[np.isfinite(e)]
    a = a[np.isfinite(a)]
    if len(e) == 0 or len(a) == 0:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(e, quantiles))
    if len(edges) < 3:
        # Low-cardinality feature (e.g. binary) -> use unique bin edges
        vals = np.unique(np.concatenate([e, a]))
        if len(vals) <= 1:
            return 0.0
        p_e = np.array([(e == v).mean() for v in vals])
        p_a = np.array([(a == v).mean() for v in vals])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        p_e = np.histogram(e, bins=edges)[0] / len(e)
        p_a = np.histogram(a, bins=edges)[0] / len(a)
    eps = 1e-6
    p_e = np.clip(p_e, eps, 1.0)
    p_a = np.clip(p_a, eps, 1.0)
    return float(np.sum((p_a - p_e) * np.log(p_a / p_e)))


def train_and_evaluate() -> dict:
    print("1/7 Loading cleaned dataset...")
    df = pd.read_csv(CLEANED_CSV, low_memory=False)
    y = df[TARGET_COL].astype(int).to_numpy()
    fsd_year = pd.to_datetime(df["FirstSeenDate"], errors="coerce").dt.year

    print("2/7 Engineering leakage-free static PE features (exact pefile parity, no TimeDateStamp)...")
    X_df = engineer_features(df, include_timestamp=False)
    feature_names = list(X_df.columns)
    X = X_df.to_numpy(dtype=np.float64)
    print(f"    Feature matrix: {X.shape[0]:,} samples x {X.shape[1]} features")

    # 70% Train / 15% Validation / 15% Untouched Test (stratified on unique SHA1 dataset!)
    idx_all = np.arange(len(df))
    idx_train, idx_temp = train_test_split(
        idx_all, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, stratify=y[idx_temp], random_state=RANDOM_STATE
    )

    X_train, y_train = X[idx_train], y[idx_train]
    X_val, y_val = X[idx_val], y[idx_val]
    X_test, y_test = X[idx_test], y[idx_test]

    print(f"    Split sizes -> Train: {len(idx_train):,} | Val: {len(idx_val):,} | Test: {len(idx_test):,}")

    # Verify zero SHA1 overlap across splits
    s_tr = set(df.iloc[idx_train]["SHA1"])
    s_va = set(df.iloc[idx_val]["SHA1"])
    s_te = set(df.iloc[idx_test]["SHA1"])
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0, "SHA1 leakage detected!"

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    log_idxs = _log_transform_indices(feature_names)

    print("3/7 Training & hyperparameter tuning 4 models...")
    models: dict[str, object] = {}
    best_params: dict[str, dict] = {}

    # 3a. Logistic Regression (tuned on validation set)
    print("    -> Tuning Logistic Regression...")
    best_lr, best_lr_auc, best_c = None, -1.0, 1.0
    for c_val in [0.05, 0.25, 1.0, 4.0]:
        lr = LogStandardScalerPipeline(log_idxs, C=c_val, max_iter=1000)
        lr.fit(X_train, y_train)
        auc = roc_auc_score(y_val, lr.predict_proba(X_val)[:, 1])
        if auc > best_lr_auc:
            best_lr_auc, best_lr, best_c = auc, lr, c_val
    models["Logistic Regression"] = best_lr
    best_params["Logistic Regression"] = {"C": best_c, "scaler": "log1p+StandardScaler"}

    # 3b. Random Forest (RandomizedSearchCV on train only)
    print("    -> Tuning Random Forest...")
    rf_base = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced_subsample")
    rf_search = RandomizedSearchCV(
        rf_base,
        param_distributions={
            "n_estimators": [200, 300],
            "max_depth": [None, 20, 28],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "max_features": ["sqrt", 0.3],
        },
        n_iter=6,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)
    models["Random Forest"] = rf_search.best_estimator_
    best_params["Random Forest"] = {k: (int(v) if isinstance(v, np.integer) else v) for k, v in rf_search.best_params_.items()}

    # 3c. XGBoost (RandomizedSearchCV on train only)
    print("    -> Tuning XGBoost...")
    xgb_base = XGBClassifier(
        tree_method="hist",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_search = RandomizedSearchCV(
        xgb_base,
        param_distributions={
            "n_estimators": [250, 400, 550],
            "max_depth": [5, 7, 9],
            "learning_rate": [0.03, 0.06, 0.1],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
        },
        n_iter=8,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_search.fit(X_train, y_train)
    models["XGBoost"] = xgb_search.best_estimator_
    best_params["XGBoost"] = {k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v) for k, v in xgb_search.best_params_.items()}

    # 3d. LightGBM (RandomizedSearchCV on train only)
    print("    -> Tuning LightGBM...")
    lgb_base = LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    lgb_search = RandomizedSearchCV(
        lgb_base,
        param_distributions={
            "n_estimators": [300, 450, 600],
            "num_leaves": [31, 63, 95],
            "learning_rate": [0.03, 0.06, 0.1],
            "min_child_samples": [15, 25, 40],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
        },
        n_iter=8,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    lgb_search.fit(X_train, y_train)
    models["LightGBM"] = lgb_search.best_estimator_
    best_params["LightGBM"] = {k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v) for k, v in lgb_search.best_params_.items()}

    print("4/7 Evaluating all 4 models on Validation & Untouched Test sets...")
    val_metrics: dict[str, dict] = {}
    test_metrics: dict[str, dict] = {}
    test_probs: dict[str, np.ndarray] = {}
    roc_data: dict[str, dict] = {}
    pr_data: dict[str, dict] = {}
    threshold_sweep: dict[str, list[dict]] = {}

    for name, mdl in models.items():
        pv = mdl.predict_proba(X_val)[:, 1]
        pt = mdl.predict_proba(X_test)[:, 1]
        test_probs[name] = pt
        val_metrics[name] = evaluate_predictions(y_val, pv, threshold=0.5)
        test_metrics[name] = evaluate_predictions(y_test, pt, threshold=0.5)

        # Downsample ROC / PR points cleanly for compact JSON (used by Plotly)
        fpr, tpr, _ = roc_curve(y_test, pt)
        step = max(1, len(fpr) // 250)
        roc_data[name] = {
            "fpr": [round(float(v), 5) for v in fpr[::step]] + [1.0],
            "tpr": [round(float(v), 5) for v in tpr[::step]] + [1.0],
        }
        prec, rec, _ = precision_recall_curve(y_test, pt)
        step_pr = max(1, len(prec) // 250)
        pr_data[name] = {
            "precision": [round(float(v), 5) for v in prec[::step_pr]],
            "recall": [round(float(v), 5) for v in rec[::step_pr]],
        }
        # Threshold tradeoff curve on test set (for interactive slider in app)
        sweep = []
        for thr in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]:
            sweep.append(evaluate_predictions(y_test, pt, threshold=thr))
        threshold_sweep[name] = sweep
        print(
            f"    {name:20s} | ROC-AUC={test_metrics[name]['roc_auc']:.4f} | "
            f"F1={test_metrics[name]['f1']:.4f} | Recall={test_metrics[name]['recall']:.4f} | "
            f"FPR={test_metrics[name]['fpr']:.4f} | TPR@0.1%FPR={test_metrics[name]['tpr_at_0_1_fpr']:.4f}"
        )

    # Select best model on VALIDATION set security composite (ROC-AUC primary, TPR@0.1%FPR & F1 tie-break)
    best_model_name = max(
        val_metrics.keys(),
        key=lambda n: (val_metrics[n]["roc_auc"], val_metrics[n]["tpr_at_0_1_fpr"], val_metrics[n]["f1"]),
    )
    best_model = models[best_model_name]
    best_test_prob = test_probs[best_model_name]
    best_test_pred = (best_test_prob >= 0.5).astype(int)
    print(f"    ==> BEST MODEL (selected on Validation set): {best_model_name}")

    # Ablation: Best model family WITH TimeDateStamp (quantifies compile-date shortcut effect)
    print("    -> Running TimeDateStamp ablation study...")
    X_ts = engineer_features(df, include_timestamp=True).to_numpy(dtype=np.float64)
    if best_model_name == "LightGBM":
        ab_mdl = LGBMClassifier(**best_params["LightGBM"], random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    elif best_model_name == "XGBoost":
        ab_mdl = XGBClassifier(**best_params["XGBoost"], tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1)
    else:
        ab_mdl = RandomForestClassifier(**best_params["Random Forest"], random_state=RANDOM_STATE, n_jobs=-1)
    ab_mdl.fit(X_ts[idx_train], y_train)
    ab_metrics = evaluate_predictions(y_test, ab_mdl.predict_proba(X_ts[idx_test])[:, 1])
    print(
        f"    ABLATION (+TimeDateStamp) | ROC-AUC={ab_metrics['roc_auc']:.4f} | "
        f"FPR={ab_metrics['fpr']:.4f} | TPR@0.1%FPR={ab_metrics['tpr_at_0_1_fpr']:.4f}"
    )

    # Plot Model Comparison, ROC, PR, Confusion Matrix
    _plot_model_charts(test_metrics, roc_data, pr_data, best_model_name, y_test, best_test_pred)

    # 5. SHAP Explainability
    print("5/7 Computing SHAP global & local explanations...")
    shap_summary = _run_shap_analysis(best_model, best_model_name, X_train, X_test, y_test, best_test_prob, feature_names)

    # 6. False Positive Analysis
    print("6/7 Running False Positive deep-dive analysis...")
    fp_summary = _run_false_positive_analysis(df.iloc[idx_test].reset_index(drop=True), X_df.iloc[idx_test].reset_index(drop=True), y_test, best_test_prob)

    # 7. Real Concept Drift Analysis (temporal holdout 2013-2014 -> 2015..2019 malware!)
    print("7/7 Running honest temporal Concept Drift analysis (2013-2014 train -> future malware cohorts)...")
    drift_summary = _run_concept_drift_analysis(df, X_df, y, fsd_year, best_model_name, best_params[best_model_name])

    # Save models & compact Streamlit artifacts
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib", compress=3)
    joblib.dump(models, MODELS_DIR / "all_models.joblib", compress=3)

    # Compact background & UI test sample parquet (~1.5 MB)
    rng = np.random.default_rng(RANDOM_STATE)
    bg_idx = rng.choice(len(X_train), size=min(200, len(X_train)), replace=False)
    pd.DataFrame(X_train[bg_idx], columns=feature_names).to_parquet(MODELS_DIR / "shap_background.parquet", index=False)

    test_df_meta = df.iloc[idx_test].reset_index(drop=True)[
        ["SHA1", "FirstSeenDate", "CompilerFamily", "Identify_missing", "Label"]
    ].copy()
    test_df_meta["pred_prob"] = np.round(best_test_prob, 5)
    test_df_meta["pred_label"] = best_test_pred
    test_df_meta["outcome"] = np.where(
        (y_test == 1) & (best_test_pred == 1), "TP",
        np.where((y_test == 0) & (best_test_pred == 0), "TN",
                 np.where((y_test == 0) & (best_test_pred == 1), "FP", "FN"))
    )
    # Include all FPs & FNs + stratified sample of TPs/TNs for fast Streamlit Cloud browsing
    ui_hard = test_df_meta[test_df_meta["outcome"].isin(["FP", "FN"])]
    ui_easy = test_df_meta[test_df_meta["outcome"].isin(["TP", "TN"])].sample(
        n=min(1200, int(test_df_meta["outcome"].isin(["TP", "TN"]).sum())), random_state=RANDOM_STATE
    )
    ui_idx_keep = np.sort(np.concatenate([ui_hard.index.to_numpy(), ui_easy.index.to_numpy()]))
    ui_samples = test_df_meta.loc[ui_idx_keep].reset_index(drop=True)
    ui_features = pd.DataFrame(X_test[ui_idx_keep], columns=feature_names)
    ui_combined = pd.concat([ui_samples, ui_features], axis=1)
    ui_combined.to_parquet(PROCESSED_DIR / "ui_samples.parquet", index=False)

    metadata = {
        "best_model_name": best_model_name,
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "include_timestamp": False,
        "split_sizes": {"train": int(len(idx_train)), "val": int(len(idx_val)), "test": int(len(idx_test))},
        "best_params": best_params,
        "default_threshold": 0.5,
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics_payload = {
        "best_model_name": best_model_name,
        "split_sizes": metadata["split_sizes"],
        "n_features": len(feature_names),
        "best_params": best_params,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "ablation_with_timestamp": ab_metrics,
        "roc_data": roc_data,
        "pr_data": pr_data,
        "threshold_sweep": threshold_sweep,
        "shap_summary": shap_summary,
        "false_positive_summary": fp_summary,
        "concept_drift": drift_summary,
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    _write_model_report(metrics_payload)
    print("ALL DONE! Artifacts saved cleanly.")
    return metrics_payload


def _plot_model_charts(test_metrics, roc_data, pr_data, best_name, y_test, best_pred):
    # 08. ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, rd in roc_data.items():
        lw = 2.5 if name == best_name else 1.6
        axes[0].plot(rd["fpr"], rd["tpr"], color=COLORS[name], lw=lw, label=f"{name} (AUC={test_metrics[name]['roc_auc']:.4f})")
    axes[0].plot([0, 1], [0, 1], "--", color=MUTED, lw=1)
    axes[0].set_title("ROC Curves — Untouched Test Set", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (FPR)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(facecolor=PANEL, edgecolor="#334155", fontsize=8.5, loc="lower right")
    axes[0].grid(alpha=0.4)

    for name, pd_d in pr_data.items():
        lw = 2.5 if name == best_name else 1.6
        axes[1].plot(pd_d["recall"], pd_d["precision"], color=COLORS[name], lw=lw, label=f"{name} (AP={test_metrics[name]['pr_auc']:.4f})")
    axes[1].set_title("Precision-Recall Curves — Untouched Test Set", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(facecolor=PANEL, edgecolor="#334155", fontsize=8.5, loc="lower left")
    axes[1].grid(alpha=0.4)
    fig.savefig(FIGURES_DIR / "08_roc_pr_curves.png")
    plt.close(fig)

    # 09. Confusion Matrix for Best Model
    cm = confusion_matrix(y_test, best_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm, annot=True, fmt=",d", cmap="Blues", cbar=False,
        xticklabels=["Pred Benign (0)", "Pred Malware (1)"],
        yticklabels=["Actual Benign (0)", "Actual Malware (1)"],
        annot_kws={"size": 13, "weight": "bold"}, ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_name} (Test n={len(y_test):,})", fontsize=12.5, fontweight="bold", pad=12)
    fig.savefig(FIGURES_DIR / "09_confusion_matrix_best.png")
    plt.close(fig)

    # 10. Model Metric Comparison Bar Chart
    names = list(test_metrics.keys())
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "tpr_at_0_1_fpr"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "TPR@0.1%FPR"]
    x = np.arange(len(labels))
    w = 0.19
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, n in enumerate(names):
        vals = [test_metrics[n][k] for k in metric_keys]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=COLORS[n], label=n)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison — Security & Classification Metrics", fontsize=13, fontweight="bold", pad=12)
    ax.legend(facecolor=PANEL, edgecolor="#334155", ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.2))
    ax.grid(axis="y", alpha=0.4)
    fig.savefig(FIGURES_DIR / "10_model_comparison.png")
    plt.close(fig)


def _run_shap_analysis(model, model_name, X_train, X_test, y_test, test_prob, feature_names) -> dict:
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(X_test), size=min(1000, len(X_test)), replace=False)
    X_s = X_test[sample_idx]
    X_s_df = pd.DataFrame(X_s, columns=feature_names)

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_s)
    # Handle binary list output [class0, class1] vs single 2D array (LightGBM/XGBoost/RF versions vary)
    if isinstance(sv, list):
        sv_mal = np.asarray(sv[1])
    elif np.asarray(sv).ndim == 3:
        sv_mal = np.asarray(sv)[:, :, 1]
    else:
        sv_mal = np.asarray(sv)

    mean_abs = np.mean(np.abs(sv_mal), axis=0)
    top_order = np.argsort(mean_abs)[::-1][:20]
    top_features = [
        {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs[i]), 5)}
        for i in top_order
    ]

    # 11. Global SHAP Importance Bar Chart
    fig, ax = plt.subplots(figsize=(10, 6.5))
    fnames = [d["feature"] for d in top_features[:15]][::-1]
    fvals = [d["mean_abs_shap"] for d in top_features[:15]][::-1]
    ax.barh(fnames, fvals, color="#22D3EE", height=0.65)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Malware Log-Odds)")
    ax.set_title(f"Top 15 Global SHAP Features — {model_name}", fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="x", alpha=0.4)
    fig.savefig(FIGURES_DIR / "11_shap_global_bar.png")
    plt.close(fig)

    # 12. SHAP Beeswarm Plot
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(sv_mal, X_s_df, max_display=15, show=False)
    plt.title(f"SHAP Beeswarm Summary — {model_name} (1,000 Test Samples)", fontsize=12.5, fontweight="bold", pad=12, color=TEXT)
    plt.gca().tick_params(colors=MUTED)
    plt.savefig(FIGURES_DIR / "12_shap_beeswarm.png", facecolor=BG, bbox_inches="tight")
    plt.close()

    return {
        "explainer_type": "TreeExplainer",
        "samples_explained": int(len(X_s)),
        "top_features": top_features,
    }


def _run_false_positive_analysis(df_test: pd.DataFrame, X_test_df: pd.DataFrame, y_test: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    fp_mask = (y_test == 0) & (y_pred == 1)
    tn_mask = (y_test == 0) & (y_pred == 0)
    fn_mask = (y_test == 1) & (y_pred == 0)

    fp_df = df_test.loc[fp_mask, ["SHA1", "FirstSeenDate", "CompilerFamily", "Entropy", "Size", "NumberOfSections"]].copy()
    fp_df["pred_prob"] = np.round(y_prob[fp_mask], 5)
    fp_df["num_imported_dlls"] = X_test_df.loc[fp_mask, "num_imported_dlls"].values
    fp_df["suspicious_api_count"] = X_test_df.loc[fp_mask, "suspicious_api_count"].values
    fp_df["has_aslr"] = X_test_df.loc[fp_mask, "has_aslr"].values
    fp_df["has_dep_nx"] = X_test_df.loc[fp_mask, "has_dep_nx"].values
    fp_df = fp_df.sort_values("pred_prob", ascending=False)
    fp_df.to_csv(REPORTS_DIR / "false_positive_analysis.csv", index=False)

    # Compare FP vs TN feature medians
    compare_cols = ["Entropy", "Size", "NumberOfSections", "num_imported_dlls", "num_imported_symbols", "suspicious_api_count", "is_high_entropy", "has_aslr", "has_dep_nx"]
    comparison = {}
    for c in compare_cols:
        src_tn = X_test_df.loc[tn_mask, c]
        src_fp = X_test_df.loc[fp_mask, c]
        comparison[c] = {
            "tn_mean": round(float(src_tn.mean()), 3),
            "fp_mean": round(float(src_fp.mean()), 3) if len(src_fp) else 0.0,
            "tn_median": round(float(src_tn.median()), 3),
            "fp_median": round(float(src_fp.median()), 3) if len(src_fp) else 0.0,
        }

    # 13. False Positive Entropy & Compiler Chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    if fp_mask.sum() > 1:
        sns.kdeplot(X_test_df.loc[tn_mask, "Entropy"], fill=True, color=BENIGN_COLOR, alpha=0.4, label=f"True Negatives (n={tn_mask.sum():,})", ax=axes[0])
        sns.kdeplot(X_test_df.loc[fp_mask, "Entropy"], fill=True, color=WARN, alpha=0.45, label=f"False Positives (n={fp_mask.sum():,})", ax=axes[0])
        axes[0].set_title("Entropy: False Positives vs True Negatives", fontsize=11.5, fontweight="bold")
        axes[0].set_xlabel("Shannon Entropy")
        axes[0].legend(facecolor=PANEL, edgecolor="#334155")
        axes[0].grid(alpha=0.4)

    fp_fam = fp_df["CompilerFamily"].value_counts().head(8)
    if len(fp_fam) > 0:
        axes[1].barh(fp_fam.index[::-1], fp_fam.values[::-1], color=WARN, height=0.6)
        axes[1].set_title("Top Compiler/Packer Families Among False Positives", fontsize=11.5, fontweight="bold")
        axes[1].set_xlabel("Count of Misclassified Benign Files")
        axes[1].grid(axis="x", alpha=0.4)
    fig.savefig(FIGURES_DIR / "13_false_positive_analysis.png")
    plt.close(fig)

    return {
        "fp_count": int(fp_mask.sum()),
        "tn_count": int(tn_mask.sum()),
        "fn_count": int(fn_mask.sum()),
        "fpr_pct": round(float(100.0 * fp_mask.sum() / max((fp_mask.sum() + tn_mask.sum()), 1)), 3),
        "top_fp_compiler_families": fp_fam.to_dict(),
        "feature_comparison": comparison,
        "high_confidence_fp_count": int((y_prob[fp_mask] >= 0.8).sum()),
    }


def _run_concept_drift_analysis(df, X_df, y, fsd_year, model_name, params) -> dict:
    """Honest temporal drift analysis using verified malware FirstSeenDate (2013–2019).

    Because benign FirstSeenDate equals PE compile TimeDateStamp (100% match), we DO NOT
    fabricate benign observation years or pretend random compile dates represent true drift.
    Instead we measure:
      1. REAL forward-time Malware Detection Rate (Recall) across 2015–2019 after training
         strictly on 2013–2014 malware (+ held-in 60% benign).
      2. REAL covariate shift (PSI + KS-test) comparing early malware (2013–2014) vs later
         malware (2015–2019) across key PE features.
    """
    mal_mask = y == 1
    ben_idx = np.where(y == 0)[0]

    # Split benign randomly (60% train / 40% eval) for FPR anchor
    rng = np.random.default_rng(RANDOM_STATE)
    rng.shuffle(ben_idx)
    cut = int(0.60 * len(ben_idx))
    ben_train, ben_eval = ben_idx[:cut], ben_idx[cut:]

    mal_train_mask = mal_mask & fsd_year.isin([2013, 2014]).to_numpy()
    mal_train_idx = np.where(mal_train_mask)[0]

    tr_idx = np.concatenate([mal_train_idx, ben_train])
    X_all = X_df.to_numpy(dtype=np.float64)

    if model_name == "LightGBM":
        drift_mdl = LGBMClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    elif model_name == "XGBoost":
        drift_mdl = XGBClassifier(**params, tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1)
    else:
        drift_mdl = RandomForestClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1)
    drift_mdl.fit(X_all[tr_idx], y[tr_idx])

    ben_eval_prob = drift_mdl.predict_proba(X_all[ben_eval])[:, 1]
    ben_eval_fpr = float((ben_eval_prob >= 0.5).mean())

    # Evaluate future malware cohorts (2015..2019) + in-period baseline (2013–2014 via split note)
    yearly_recall = []
    for yr in [2015, 2016, 2017, 2018, 2019]:
        m_idx = np.where(mal_mask & (fsd_year.to_numpy() == yr))[0]
        if len(m_idx) < 20:
            continue
        probs = drift_mdl.predict_proba(X_all[m_idx])[:, 1]
        rec = float((probs >= 0.5).mean())
        mean_conf = float(probs.mean())
        yearly_recall.append(
            {
                "year": int(yr),
                "n_malware": int(len(m_idx)),
                "recall": round(rec, 4),
                "miss_rate": round(1.0 - rec, 4),
                "mean_malware_prob": round(mean_conf, 4),
            }
        )

    # Feature distribution drift (PSI & KS-test) comparing 2013–2014 vs 2016–2019 malware
    early_mask = mal_mask & fsd_year.isin([2013, 2014]).to_numpy()
    late_mask = mal_mask & fsd_year.isin([2016, 2017, 2018, 2019]).to_numpy()
    drift_features = [
        "Entropy", "Size", "SizeOfCode", "SizeOfImage", "NumberOfSections",
        "num_imported_dlls", "num_imported_symbols", "suspicious_api_count",
        "code_to_file_ratio", "DllCharacteristics",
    ]
    feature_drift = []
    for feat in drift_features:
        e_vals = X_df.loc[early_mask, feat].to_numpy()
        l_vals = X_df.loc[late_mask, feat].to_numpy()
        psi = compute_psi(e_vals, l_vals)
        ks_stat, ks_p = ks_2samp(e_vals, l_vals)
        severity = "Severe" if psi >= 0.25 else "Moderate" if psi >= 0.10 else "Low"
        feature_drift.append(
            {
                "feature": feat,
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": float(ks_p),
                "early_mean": round(float(np.mean(e_vals)), 3),
                "late_mean": round(float(np.mean(l_vals)), 3),
                "severity": severity,
            }
        )
    feature_drift.sort(key=lambda d: d["psi"], reverse=True)

    # 14. Concept Drift Chart
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9))
    yrs = [str(d["year"]) for d in yearly_recall]
    recs = [100 * d["recall"] for d in yearly_recall]
    ns = [d["n_malware"] for d in yearly_recall]
    bars = axes[0].bar(yrs, recs, color=["#22D3EE", "#38BDF8", "#A78BFA", "#F59E0B", "#F43F5E"][: len(yrs)], width=0.58)
    for b, v, n in zip(bars, recs, ns):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%\n(n={n:,})", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Malware Recall / Detection Rate (%)")
    axes[0].set_title(f"Temporal Malware Recall Drift (Trained on 2013–2014 Malware)\nHeld-out Benign Anchor FPR = {100*ben_eval_fpr:.2f}%", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.4)

    f_names = [d["feature"] for d in feature_drift][::-1]
    f_psis = [d["psi"] for d in feature_drift][::-1]
    f_cols = [MALWARE_COLOR if p >= 0.25 else WARN if p >= 0.10 else BENIGN_COLOR for p in f_psis]
    axes[1].barh(f_names, f_psis, color=f_cols, height=0.62)
    axes[1].axvline(0.10, color=WARN, linestyle="--", lw=1.2, label="Moderate drift (PSI=0.10)")
    axes[1].axvline(0.25, color=MALWARE_COLOR, linestyle="--", lw=1.2, label="Severe drift (PSI=0.25)")
    axes[1].set_xlabel("Population Stability Index (PSI)")
    axes[1].set_title("Malware Feature Drift: 2013–2014 vs 2016–2019", fontsize=11, fontweight="bold")
    axes[1].legend(facecolor=PANEL, edgecolor="#334155", fontsize=8)
    axes[1].grid(axis="x", alpha=0.4)
    fig.savefig(FIGURES_DIR / "14_concept_drift_temporal.png")
    plt.close(fig)

    result = {
        "train_malware_years": [2013, 2014],
        "train_malware_count": int(len(mal_train_idx)),
        "benign_eval_count": int(len(ben_eval)),
        "benign_eval_fpr": round(ben_eval_fpr, 4),
        "yearly_malware_recall": yearly_recall,
        "feature_drift": feature_drift,
        "provenance_note": (
            "In brazilian-malware.csv, benign (Label=0) FirstSeenDate equals PE compile TimeDateStamp "
            "100.00% of the time, whereas malware (Label=1) FirstSeenDate reflects real observation dates "
            "(2013–2019). Therefore, this module reports REAL forward-time malware recall decay and malware "
            "feature PSI/KS shift — and intentionally does NOT fabricate bidirectional temporal AUC."
        ),
    }
    (REPORTS_DIR / "concept_drift.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _write_model_report(payload: dict) -> None:
    lines = [
        "# MalShield PE — Model Comparison & Evaluation Report",
        "",
        f"**Selected Best Model (via Validation Set):** `{payload['best_model_name']}`  ",
        f"**Feature Count:** `{payload['n_features']}` static PE32 features (exact `pefile` parity; `FirstSeenDate`, `Identify`, and `TimeDateStamp` excluded).  ",
        f"**Data Split (Unique SHA1, Zero Leakage):** Train `{payload['split_sizes']['train']:,}` | Validation `{payload['split_sizes']['val']:,}` | Untouched Test `{payload['split_sizes']['test']:,}`",
        "",
        "## 1. Untouched Test Set Comparison (Threshold = 0.50)",
        "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | TPR @ 0.1% FPR |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in payload["test_metrics"].items():
        star = " ⭐" if name == payload["best_model_name"] else ""
        lines.append(
            f"| {name}{star} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['fpr']:.4f} | {m['tpr_at_0_1_fpr']:.4f} |"
        )
    ab = payload["ablation_with_timestamp"]
    bm = payload["test_metrics"][payload["best_model_name"]]
    lines += [
        "",
        "## 2. `TimeDateStamp` Ablation Study",
        "| Configuration | ROC-AUC | F1 | Recall | FPR | TPR @ 0.1% FPR |",
        "|---|---|---|---|---|---|",
        f"| **Production (No `TimeDateStamp`)** | {bm['roc_auc']:.4f} | {bm['f1']:.4f} | {bm['recall']:.4f} | {bm['fpr']:.4f} | {bm['tpr_at_0_1_fpr']:.4f} |",
        f"| Ablation (With `TimeDateStamp`) | {ab['roc_auc']:.4f} | {ab['f1']:.4f} | {ab['recall']:.4f} | {ab['fpr']:.4f} | {ab['tpr_at_0_1_fpr']:.4f} |",
        "",
        "*Why exclude `TimeDateStamp` from production?* Over 10,700 raw binaries carry bogus/spoofed compile years (<1995 or >2018), and benign samples correlate artificially with OS release compile dates. Excluding it forces the model to learn genuine PE structural and API import behavior.",
        "",
        "## 3. Best Hyperparameters",
        "```json",
        json.dumps(payload["best_params"], indent=2),
        "```",
    ]
    (REPORTS_DIR / "model_comparison_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    train_and_evaluate()
