# MalShield PE — Model Comparison & Evaluation Report

**Selected Best Model (via Validation Set):** `LightGBM`  
**Feature Count:** `80` static PE32 features (exact `pefile` parity; `FirstSeenDate`, `Identify`, and `TimeDateStamp` excluded).  
**Data Split (Unique SHA1, Zero Leakage):** Train `30,375` | Validation `6,509` | Untouched Test `6,509`

## 1. Untouched Test Set Comparison (Threshold = 0.50)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | TPR @ 0.1% FPR |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9461 | 0.9595 | 0.9345 | 0.9468 | 0.9817 | 0.9812 | 0.0417 | 0.1139 |
| Random Forest | 0.9836 | 0.9830 | 0.9850 | 0.9840 | 0.9973 | 0.9976 | 0.0180 | 0.7449 |
| XGBoost | 0.9837 | 0.9836 | 0.9848 | 0.9842 | 0.9975 | 0.9976 | 0.0174 | 0.7626 |
| LightGBM ⭐ | 0.9852 | 0.9854 | 0.9859 | 0.9857 | 0.9976 | 0.9978 | 0.0155 | 0.7572 |

## 2. `TimeDateStamp` Ablation Study
| Configuration | ROC-AUC | F1 | Recall | FPR | TPR @ 0.1% FPR |
|---|---|---|---|---|---|
| **Production (No `TimeDateStamp`)** | 0.9976 | 0.9857 | 0.9859 | 0.0155 | 0.7572 |
| Ablation (With `TimeDateStamp`) | 0.9984 | 0.9879 | 0.9904 | 0.0155 | 0.7952 |

*Why exclude `TimeDateStamp` from production?* Over 10,700 raw binaries carry bogus/spoofed compile years (<1995 or >2018), and benign samples correlate artificially with OS release compile dates. Excluding it forces the model to learn genuine PE structural and API import behavior.

## 3. Best Hyperparameters
```json
{
  "Logistic Regression": {
    "C": 4.0,
    "scaler": "log1p+StandardScaler"
  },
  "Random Forest": {
    "n_estimators": 300,
    "max_depth": 20,
    "min_samples_leaf": 1,
    "min_samples_split": 5,
    "max_features": 0.3
  },
  "XGBoost": {
    "n_estimators": 550,
    "max_depth": 9,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.7
  },
  "LightGBM": {
    "n_estimators": 300,
    "max_depth": -1,
    "num_leaves": 63,
    "learning_rate": 0.06,
    "min_child_samples": 25,
    "subsample": 0.9,
    "colsample_bytree": 0.85
  }
}
```