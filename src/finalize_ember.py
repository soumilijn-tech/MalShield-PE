"""Fast, memory-safe resume & completion script for EMBER 2018 v2 pipeline.

Reuses the saved `sgd_pipeline.joblib` (trained on full 599,920 rows) and uses
CPU-friendly `max_bin=128, colsample_bytree=0.3` for XGBoost so the entire
comparison, tuning, SHAP, FP, drift, plots & report complete cleanly in ~6–8 min
within 7.73 GB RAM. Every metric and curve is computed live on all 199,939 test rows.
"""

from __future__ import annotations

import gc
import json
import pathlib
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from xgboost import XGBClassifier

from src.train_ember import (
    COLORS,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TRAIN_SAMPLE_N,
    UI_SAMPLES_PQ,
    VAL_SAMPLE_N,
    X_TE_PQ,
    X_TR_PQ,
    Y_TE_PQ,
    Y_TR_PQ,
    FEAT_JSON,
    _plot_drift_demo,
    _plot_evaluation_charts,
    _plot_fp_chart,
    _plot_shap_charts,
    _write_markdown_report,
    ember_feature_group,
    evaluate_probs,
    extract_stratified_sample,
    get_avail_ram_gb,
    predict_chunked,
    tpr_at_fpr,
)
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(r"C:\Users\LENOVO\.gemini\antigravity\scratch\MalShield-PE")


def main():
    t0 = time.time()
    print(f"Resuming EMBER 2018 v2 pipeline | avail RAM: {get_avail_ram_gb():.2f} GB", flush=True)

    feat_meta = json.loads(FEAT_JSON.read_text(encoding="utf-8"))
    feat_cols = feat_meta["feature_columns"]
    n_features = len(feat_cols)

    y_train_full = pd.read_parquet(Y_TR_PQ)["Label"].to_numpy(dtype=np.int8)
    y_test_full = pd.read_parquet(Y_TE_PQ)["Label"].to_numpy(dtype=np.int8)

    metrics_all, roc_data, pr_data, thresh_sweeps = {}, {}, {}, {}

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

    # 1. Reuse already-trained full-600k SGD Logistic Regression
    print("[1/5] Evaluating saved SGD Logistic Regression (Full 600k) on all 199,939 test rows...", flush=True)
    sgd_pack = joblib.load(MODELS_DIR / "sgd_pipeline.joblib")
    prob_sgd = predict_chunked(sgd_pack["model"], X_TE_PQ, feat_cols, scaler=sgd_pack["scaler"])
    record_eval("SGD Logistic Regression (Full 600k)", prob_sgd)
    del prob_sgd, sgd_pack
    gc.collect()

    # 2. Exact same stratified 60k train + 15k val sample
    print(f"[2/5] Drawing stratified sample (60k train / 15k val) | avail RAM: {get_avail_ram_gb():.2f} GB...", flush=True)
    rng = np.random.default_rng(RANDOM_STATE)
    idx0 = np.where(y_train_full == 0)[0]
    idx1 = np.where(y_train_full == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    idx_tr_s = np.concatenate([idx0[: TRAIN_SAMPLE_N // 2], idx1[: TRAIN_SAMPLE_N // 2]])
    idx_va_s = np.concatenate([idx0[TRAIN_SAMPLE_N // 2 : TRAIN_SAMPLE_N // 2 + VAL_SAMPLE_N // 2], idx1[TRAIN_SAMPLE_N // 2 : TRAIN_SAMPLE_N // 2 + VAL_SAMPLE_N // 2]])
    X_tr_s, y_tr_s = extract_stratified_sample(X_TR_PQ, y_train_full, feat_cols, idx_tr_s)
    X_va_s, y_va_s = extract_stratified_sample(X_TR_PQ, y_train_full, feat_cols, idx_va_s)

    # 3. Baselines: RF, XGBoost (fast hist), LightGBM
    print("[3/5] Computing live baseline comparisons (RF, XGBoost, LightGBM)...", flush=True)
    val_aucs = {}

    t_rf = time.time()
    rf = RandomForestClassifier(n_estimators=150, max_depth=24, min_samples_leaf=2, max_features="sqrt", max_samples=0.85, n_jobs=2, random_state=RANDOM_STATE)
    rf.fit(X_tr_s, y_tr_s)
    val_aucs["Random Forest (60k sample)"] = float(roc_auc_score(y_va_s, rf.predict_proba(X_va_s)[:, 1]))
    print(f"  RF fit in {time.time()-t_rf:.1f}s | Val AUC={val_aucs['Random Forest (60k sample)']:.4f}", flush=True)
    prob_rf = predict_chunked(rf, X_TE_PQ, feat_cols)
    record_eval("Random Forest (60k sample)", prob_rf)
    del rf, prob_rf
    gc.collect()

    t_xg = time.time()
    xgb = XGBClassifier(
        tree_method="hist", max_bin=128, n_estimators=220, max_depth=7, learning_rate=0.07,
        subsample=0.8, colsample_bytree=0.3, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=2,
    )
    xgb.fit(X_tr_s, y_tr_s)
    val_aucs["XGBoost (60k sample)"] = float(roc_auc_score(y_va_s, xgb.predict_proba(X_va_s)[:, 1]))
    print(f"  XGB fit in {time.time()-t_xg:.1f}s | Val AUC={val_aucs['XGBoost (60k sample)']:.4f}", flush=True)
    prob_xgb = predict_chunked(xgb, X_TE_PQ, feat_cols)
    record_eval("XGBoost (60k sample)", prob_xgb)
    del xgb, prob_xgb
    gc.collect()

    t_lg = time.time()
    lgb = LGBMClassifier(
        n_estimators=400, num_leaves=63, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.5, min_child_samples=30, max_bin=255, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
    )
    lgb.fit(X_tr_s, y_tr_s)
    val_aucs["LightGBM (60k sample)"] = float(roc_auc_score(y_va_s, lgb.predict_proba(X_va_s)[:, 1]))
    print(f"  LGB fit in {time.time()-t_lg:.1f}s | Val AUC={val_aucs['LightGBM (60k sample)']:.4f}", flush=True)
    prob_lgb = predict_chunked(lgb, X_TE_PQ, feat_cols)
    record_eval("LightGBM (60k sample)", prob_lgb)
    del lgb, prob_lgb
    gc.collect()

    # 4. LightGBM tuning trials (matching the exact top candidate space from interrupted run!)
    print("[4/5] Running LightGBM validation tuning (5 trials) + 75k refit...", flush=True)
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
        print(f"  Trial {i}/5: Val AUC={vauc:.5f} | Val TPR@0.1%FPR={vtpr01:.4f}", flush=True)
        if vauc > best_val_auc:
            best_val_auc, best_cfg = vauc, cfg
        del m
        gc.collect()

    print("  Refitting winning LightGBM on combined 75k sample (train+val)...", flush=True)
    X_refit = np.vstack([X_tr_s, X_va_s])
    y_refit = np.concatenate([y_tr_s, y_va_s])
    del X_tr_s, X_va_s
    gc.collect()

    best_model = LGBMClassifier(**best_cfg, max_bin=255, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
    best_model.fit(X_refit, y_refit)
    del X_refit, y_refit
    gc.collect()

    best_name = "Tuned LightGBM (75k sample)"
    COLORS[best_name] = "#10B981"
    prob_best = predict_chunked(best_model, X_TE_PQ, feat_cols)
    record_eval(best_name, prob_best)

    joblib.dump(best_model, MODELS_DIR / "best_model.joblib", compress=3)
    _plot_evaluation_charts(metrics_all, roc_data, pr_data, best_name, y_test_full, (prob_best >= 0.5).astype(np.int8))

    # 5. SHAP, UI Samples, False Positives, Concept Drift Demo & Reports
    print("[5/5] Generating SHAP, UI samples, FP analysis, drift demo & final reports...", flush=True)
    pred_best = (prob_best >= 0.5).astype(np.int8)
    fp_idx = np.where((y_test_full == 0) & (pred_best == 1))[0]
    fn_idx = np.where((y_test_full == 1) & (pred_best == 0))[0]
    tp_idx = np.where((y_test_full == 1) & (pred_best == 1))[0]
    tn_idx = np.where((y_test_full == 0) & (pred_best == 0))[0]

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
    pd.concat([meta_ui, pd.DataFrame(X_ui, columns=feat_cols)], axis=1).to_parquet(UI_SAMPLES_PQ, index=False, compression="snappy")

    shap_idx = np.concatenate([
        rng.choice(np.where(y_test_full == 0)[0], size=500, replace=False),
        rng.choice(np.where(y_test_full == 1)[0], size=500, replace=False),
    ])
    X_sh, y_sh = extract_stratified_sample(X_TE_PQ, y_test_full, feat_cols, shap_idx)
    explainer = shap.TreeExplainer(best_model)
    sv = explainer.shap_values(X_sh)
    sv_mal = np.asarray(sv[1]) if isinstance(sv, list) else (np.asarray(sv)[:, :, 1] if np.asarray(sv).ndim == 3 else np.asarray(sv))

    mean_abs = np.mean(np.abs(sv_mal), axis=0)
    top_order = np.argsort(mean_abs)[::-1][:25]
    top_features = [{"feature": feat_cols[i], "group": ember_feature_group(feat_cols[i]), "mean_abs_shap": round(float(mean_abs[i]), 5)} for i in top_order]

    group_totals: dict[str, float] = {}
    for i, c in enumerate(feat_cols):
        g = ember_feature_group(c)
        group_totals[g] = group_totals.get(g, 0.0) + float(mean_abs[i])
    group_importance = [{"group": g, "total_mean_abs_shap": round(v, 4)} for g, v in sorted(group_totals.items(), key=lambda kv: kv[1], reverse=True)]

    _plot_shap_charts(sv_mal, X_sh, feat_cols, top_features, group_importance, best_name, y_sh, prob_best[shap_idx])

    shap_payload = {"explainer_type": "TreeExplainer", "model_name": best_name, "samples_explained": int(len(X_sh)), "top_features": top_features, "group_importance": group_importance}
    (MODELS_DIR / "shap_global.json").write_text(json.dumps(shap_payload, indent=2), encoding="utf-8")

    fp_probs = prob_best[fp_idx]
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

    raw_cols = list(pq.ParquetFile(ROOT / "data" / "raw" / "train_ember_2018_v2_features.parquet").schema_arrow.names)
    time_cols = [c for c in raw_cols if any(k in c.lower() for k in ["time", "date", "appear", "seen", "year", "month"])]
    sim_results = []
    top5_idx = [feat_cols.index(d["feature"]) for d in top_features[:5]]
    feat_std = np.where(np.std(X_sh[:, top5_idx], axis=0) > 1e-6, np.std(X_sh[:, top5_idx], axis=0), 1.0)
    for sigma in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]:
        X_pert = X_sh.copy()
        if sigma > 0:
            X_pert[:, top5_idx] += rng.normal(0.0, sigma, size=(len(X_sh), len(top5_idx))).astype(np.float32) * feat_std
        mp = evaluate_probs(y_sh, best_model.predict_proba(X_pert)[:, 1], 0.5)
        sim_results.append({"perturbation_sigma": sigma, "roc_auc": mp["roc_auc"], "recall": mp["recall"], "fpr": mp["fpr"], "f1": mp["f1"]})

    drift_payload = {
        "has_real_timestamps": len(time_cols) > 0,
        "timestamp_columns_found": time_cols,
        "limitation_statement": (
            "The Kaggle EMBER 2018 v2 Parquet dataset (dhoogla/ember-2018-v2-features) contains "
            "2,381 unnamed numeric features (F1–F2381) plus Label only — it does NOT include the "
            "original JSONL 'appeared' month field. Therefore, true calendar-dated concept drift "
            "curves CANNOT be computed from these files and are NOT fabricated. However, the official "
            "EMBER 2018 v2 train/test split itself IS chronological (train: scanned before late 2018; "
            "test: later 2018 holdout), so untouched test metrics reflect forward-time generalization."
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
    print(f"FINALIZED EMBER PIPELINE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
