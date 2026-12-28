# MalShield PE — Final End-to-End Test Report

**Live Application:** [https://malshield-pe-dzy3epeulhwgpyf5teferi.streamlit.app/](https://malshield-pe-dzy3epeulhwgpyf5teferi.streamlit.app/)  
**GitHub Repository:** [https://github.com/soumilijn-tech/MalShield-PE](https://github.com/soumilijn-tech/MalShield-PE)  
**Test Date:** `2026-12-29`  
**Verified Baseline Deployed Commit:** `db49f59a290d9983144e90b522833091c08bdf55`  

---

## 1. Executive Test Summary

| Test Category | Status | Result |
|---|---|---|
| Live Streamlit Cloud — All 8 Pages | ✅ **PASS** | `8 / 8` pages loaded, 0 tracebacks, 0 broken images, 0 empty sections |
| Live Interactive Widgets & Exports | ✅ **PASS** | Threshold slider (`0.50 → 0.95`), bucket filter, SHAP waterfall, PDF/JSON/CSV/PNG downloads verified live |
| Mobile Responsiveness (`390×844`) | ✅ **PASS** | Auto-collapsed sidebar, clean single-column stacking, no overlapping text |
| Local Automated Suite (`pytest -q`) | ✅ **PASS** | **`29 / 29` passed** in `13.78s` |
| Genuine `X_test` Predictions (`5` Goodware + `5` Malware) | ✅ **PASS** | **`10 / 10` correct** by Tuned LightGBM (`9 / 10` distinct probabilities, zero dummy outputs) |
| Full `199,939`-Row Metric Recalculation | ✅ **PASS** | Exact match with saved `metrics.json` (`AUC = 0.99176`, `F1 = 0.95876`, `FPR = 0.04392`) |
| SHAP Global & Local Explanations | ✅ **PASS** | Global top = `F2360` (`Data Directories`); local top = `F692` (`+1.8662`) |
| Input Validation Edge Cases (`8` cases) | ✅ **PASS** | **`8 / 8` rejected safely** (empty, bad CSV, wrong features, `.exe`, `.txt`, >10 MB, `NaN`, `inf`) |
| PDF & CSV Export Generation | ✅ **PASS** | Live PDF `3,421 B`, local PDF `3,430 B` (`%PDF-`), CSVs verified |
| Security & Credential Exposure Scan | ✅ **PASS** | **`0`** exposed tokens/keys; **`0`** raw datasets/`.zip`/secrets on GitHub |

---

## 2. Live Website Page-by-Page Results

1. **Home Dashboard — PASS:** Hero banner, 4 equal-height KPI cards (`141.86px`), 5-model summary table, detection donut chart, CSV downloads (`760 B`, `2,708 B`), SHAP feature groups chart, and dynamic Recent Analysis History panel.
2. **Malware Detection — PASS:** Risk gauge (`0/50/100`), Verdict + Risk Tier badges (`EMBER_TEST_13`: Goodware `5.32%` Low; `EMBER_TEST_25`: Malware `99.97%` Critical), bucket filter (`1,200 → 300`), SHAP bar & expandable Waterfall, PDF (`3,421 B`) & JSON (`1,576 B`) downloads, vector uploader tab, and explicit **Raw EXE Upload Policy** refusal tab.
3. **Model Performance — PASS:** KPI cards, comparison table, CSV/PNG downloads, ROC & PR curves, high-contrast Confusion Matrix (`TN 95,591`, `FP 4,391`, `FN 3,875`, `TP 96,082` at `0.50`; live-updated to `TN 99,267`, `FP 715`, `FN 12,158`, `TP 87,799` at `0.95`), class-wise metrics, and Low-FPR table.
4. **SHAP Explainability — PASS:** Top-15 bar chart, beeswarm image, Top-10 table, feature-group chart, and interactive Waterfall + bar chart.
5. **Data Analysis — PASS:** KPI cards, raw vs. cleaned class balance charts, preprocessing audit table, and CSV download.
6. **False Positive Analysis — PASS:** KPI cards, FP distribution image, FP vs. TN comparison table, FP slider (`40,749 → 143,484`), and live SHAP root-cause chart.
7. **Concept Drift Monitoring — PASS:** Both tabs switch cleanly — Tab 1 clearly labels EMBER as `SIMULATED`; Tab 2 shows real Brazilian Malware `2015–2019` recall decay (`88.9% → 73.5%`) with `KS p-value` cleanly formatted as `< 1e-16` and zero horizontal clipping.
8. **About Project — PASS:** Architecture diagram, citations, security guarantees, and honest limitations.

---

## 3. Genuine `X_test` Sample Prediction Results (`5` Goodware + `5` Malware)

| `X_test` Row | True Label | Tuned LightGBM Prob | Verdict | Risk Tier | Correct? | Full-600k SGD Prob |
|---:|---|---:|---|---|---|---:|
| `1` | Goodware (`0`) | `0.00067` | Goodware (`0`) | Low | ✅ | `0.00000` |
| `3` | Goodware (`0`) | `0.21022` | Goodware (`0`) | Low | ✅ | `0.00000` |
| `4` | Goodware (`0`) | `0.00004` | Goodware (`0`) | Low | ✅ | `0.00000` |
| `6` | Goodware (`0`) | `0.00063` | Goodware (`0`) | Low | ✅ | `0.00000` |
| `7` | Goodware (`0`) | `0.00024` | Goodware (`0`) | Low | ✅ | `0.00000` |
| `0` | Malware (`1`) | `0.99999` | Malware (`1`) | Critical | ✅ | `1.00000` |
| `2` | Malware (`1`) | `0.99979` | Malware (`1`) | Critical | ✅ | `1.00000` |
| `5` | Malware (`1`) | `0.99997` | Malware (`1`) | Critical | ✅ | `1.00000` |
| `8` | Malware (`1`) | `0.99769` | Malware (`1`) | Critical | ✅ | `1.00000` |
| `10` | Malware (`1`) | `0.90437` | Malware (`1`) | Critical | ✅ | `0.27335` |

---

## 4. Full `199,939`-Row Evaluation Verification (`Tuned LightGBM`)

- **Accuracy:** `0.95866` (`95.87%`)
- **Precision:** `0.95630` (`95.63%`)
- **Recall (TPR):** `0.96123` (`96.12%`)
- **F1-Score:** `0.95876` (`95.88%`)
- **ROC-AUC:** `0.99176` | **PR-AUC:** `0.99275`
- **False Positive Rate (FPR):** `0.04392` (`4.39%`) | **TPR @ 0.1% FPR:** `0.70538` (`70.54%`)
- **Confusion Matrix:** `TN = 95,591`, `FP = 4,391`, `FN = 3,875`, `TP = 96,082`
- **Exact match with saved `reports/ember_2018_v2/metrics.json`:** `True`
- **Load + Schema Check Memory:** `0.15s` model load (`24.9 MB` traced peak for joblib load alone; `131.5 MB` peak including SHAP TreeExplainer + UI Parquet).

---

## 5. Issues Discovered & Fixes Applied
1. **Upload limit copy mismatch (Minor):** UI text stated `max 10 MB` while Streamlit uploader badge showed `Limit 15MB`. **Fixed:** Updated `.streamlit/config.toml` `maxUploadSize = 10` to match the backend validator.
2. **Donut chart text contrast (Minor):** Dark `47.8%` text on bright green `TN` slice had low contrast. **Fixed:** Switched to richer colors (`#E11D48`, `#059669`, `#D97706`, `#7C3AED`) with explicit white text (`#F8FAFC`).
3. **Home Leaderboard horizontal scroll (Minor):** Narrow 2-column table scrolled `FPR` column. **Fixed:** Shortened model display labels & kept `Model / Acc / F1 / AUC / FPR` compact.
4. *Noted benign noise:* Streamlit Cloud outer shell logs unauthenticated `GET /api/v2/user/details -> 404` requests unrelated to MalShield PE. Wide audit/description tables still scroll horizontally inside their dataframe containers on narrow screens.

---

## 6. Remaining Limitations & Final Deployment Status
- Tree models trained on `60k–75k` stratified rows (for `7.73 GB` RAM); SGD LogReg trained on full `599,920` rows.
- EMBER 2018 v2 Parquet omits `appeared` timestamps (simulated drift demo used for EMBER; real 2015–2019 drift shown honestly from preserved secondary Brazilian Malware dataset).
- Raw `.exe` upload is disabled on EMBER because `LIEF 0.9.0` is unavailable on Python 3.13.
- **Final Deployment Status:** ✅ **LIVE, TESTED, AND VERIFIED** at [https://malshield-pe-dzy3epeulhwgpyf5teferi.streamlit.app/](https://malshield-pe-dzy3epeulhwgpyf5teferi.streamlit.app/).
