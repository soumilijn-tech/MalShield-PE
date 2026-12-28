# MalShield PE — Deep ML Quality Audit (EMBER 2018 v2)

**Model Audited:** `Tuned LightGBM (75k sample)`  
**Untouched Test Set:** `199,939` binaries (`Label=0`: `99,982`, `Label=1`: `99,957`)  
**Parity vs. Saved `metrics.json`:** `|Δ ROC-AUC| = 0.000002` (exact match)

## 1. Class-Wise Performance (Threshold = 0.50)
| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Goodware (`0`) | 0.96104 | 0.95608 | 0.95856 | 99,982 |
| Malware (`1`) | 0.95630 | 0.96123 | 0.95876 | 99,957 |
| **Macro Avg** | **0.95867** | **0.95866** | **0.95866** | **199,939** |

## 2. Calibration & Ranking Metrics
- **ROC-AUC:** `0.99176` | **PR-AUC:** `0.99275`
- **Log Loss:** `0.11487` | **Brier Score:** `0.03177` *(lower is better calibrated)*
- **CPU Latency:** `1.02 ms` / single sample (median over 50 runs) · `0.030 ms` / sample batched

## 3. Low-FPR Enterprise Operating Points
| Max FPR Target | Actual FPR | Recall (TPR) | Threshold | Est. False Alarms / 100k Benign |
|---:|---:|---:|---:|---:|
| 0.01% | 0.0090% | 57.44% | 0.9990 | 9 |
| 0.05% | 0.0490% | 66.47% | 0.9973 | 49 |
| 0.10% | 0.0990% | 70.54% | 0.9950 | 99 |
| 0.50% | 0.4991% | 85.50% | 0.9676 | 499 |
| 1.00% | 0.9992% | 90.11% | 0.9206 | 999 |
| 5.00% | 4.9939% | 96.38% | 0.4459 | 4,994 |

## 4. Exact & Near-Duplicate Cross-Split Leakage Audit
- **Exact `float32` cross-split duplicates (`X_train` ↔ `X_test`):** **`0`** *(verified in `reports/final_dataset_audit.md`)*.
- **Quantized near-duplicates (`2-decimal` rounded 128-bit hash):** **`8,621` / `199,939` (`4.312%`)** — `8,616` same label, `5` different label.
- *Interpretation:* Quantizing normalized histograms to 2 decimals flags near-identical template/repacked PE families that share similar byte distributions. No raw exact binary duplicate leaks exist across splits.

## 5. Honest Limitations
- Tree models trained on 60k–75k stratified samples (out of 599,920 labeled train rows) to fit within 7.73 GB RAM.
- Kaggle EMBER 2018 v2 Parquet omits the 'appeared' timestamp field; calendar-dated EMBER drift cannot be computed from these files.
- Feature columns are unnamed F1–F2381 indices; explanations accurately map to official EMBER feature groups without inventing per-hash names.
- Raw .exe upload requires legacy LIEF 0.9.0 wheels (unavailable on Python 3.13) and is safely disabled.
- Dataset contains binaries collected up to 2018; modern malware families may exhibit significant concept drift.