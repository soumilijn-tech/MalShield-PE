# MalShield PE — EMBER 2018 v2 Model Comparison Report

**Selected Best Model:** `Tuned LightGBM (75k sample)`  
**Features:** `2342` (EMBER 2018 v2, 39 train-constant columns removed)  
**Evaluation Set:** Official untouched EMBER 2018 v2 test split (`n = 199,939` unique binaries, chunked inference)  

## 1. Test Set Leaderboard (Threshold = 0.50)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | TPR @ 0.1% FPR |
|---|---|---|---|---|---|---|---|---|
| SGD Logistic Regression (Full 600k) | 0.8850 | 0.8996 | 0.8666 | 0.8828 | 0.9346 | 0.9080 | 0.0967 | 0.0000 |
| Random Forest (60k sample) | 0.9188 | 0.9147 | 0.9236 | 0.9192 | 0.9788 | 0.9803 | 0.0861 | 0.5736 |
| XGBoost (60k sample) | 0.9459 | 0.9360 | 0.9572 | 0.9465 | 0.9881 | 0.9893 | 0.0655 | 0.6051 |
| LightGBM (60k sample) | 0.9537 | 0.9478 | 0.9603 | 0.9540 | 0.9901 | 0.9913 | 0.0529 | 0.6878 |
| Tuned LightGBM (75k sample) ⭐ | 0.9587 | 0.9563 | 0.9612 | 0.9588 | 0.9918 | 0.9928 | 0.0439 | 0.7054 |

## 2. Hyperparameter Tuning Log (Validation Set Only — 15,000 Rows)
| Trial | Val ROC-AUC | Val TPR @ 0.1% FPR | Params |
|---|---|---|---|
| 1 | 0.99454 | 0.8276 | `{'n_estimators': 500, 'num_leaves': 63, 'learning_rate': 0.05, 'colsample_bytree': 0.5, 'subsample': 0.8, 'min_child_samples': 30}` |
| 2 | 0.99488 | 0.8127 | `{'n_estimators': 500, 'num_leaves': 95, 'learning_rate': 0.04, 'colsample_bytree': 0.5, 'subsample': 0.8, 'min_child_samples': 25}` |
| 3 | 0.99512 | 0.8443 | `{'n_estimators': 600, 'num_leaves': 127, 'learning_rate': 0.04, 'colsample_bytree': 0.4, 'subsample': 0.85, 'min_child_samples': 30}` |
| 4 | 0.99425 | 0.8087 | `{'n_estimators': 600, 'num_leaves': 63, 'learning_rate': 0.03, 'colsample_bytree': 0.6, 'subsample': 0.8, 'min_child_samples': 20}` |
| 5 | 0.99483 | 0.8379 | `{'n_estimators': 450, 'num_leaves': 95, 'learning_rate': 0.05, 'colsample_bytree': 0.45, 'subsample': 0.8, 'min_child_samples': 40, 'reg_lambda': 1.0}` |

## 3. Top 10 Global SHAP Features
| Rank | Feature | EMBER Group | Mean \|SHAP\| |
|---|---|---|---|
| 1 | `F2360` | Data Directories | 0.69725 |
| 2 | `F692` | Section Info | 0.63924 |
| 3 | `F638` | Header File Info | 0.52895 |
| 4 | `F931` | Section Info | 0.33209 |
| 5 | `F656` | Header File Info | 0.31919 |
| 6 | `F627` | Header File Info | 0.29183 |
| 7 | `F2361` | Data Directories | 0.25507 |
| 8 | `F2365` | Data Directories | 0.24066 |
| 9 | `F2356` | Data Directories | 0.23542 |
| 10 | `F684` | Header File Info | 0.20522 |

## 4. Concept Drift Note
The Kaggle EMBER 2018 v2 Parquet dataset (dhoogla/ember-2018-v2-features) contains 2,381 unnamed numeric features (F1–F2381) plus Label only — it does NOT include the original JSONL 'appeared' month field. Therefore, true calendar-dated concept drift curves CANNOT be computed from these files and are NOT fabricated. However, the official EMBER 2018 v2 train/test split itself IS chronological (train: scanned before late 2018; test: later 2018 holdout), so untouched test metrics reflect forward-time generalization.