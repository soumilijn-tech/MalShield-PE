# MalShield PE — Kaggle Dataset Selection Report (Phase 1)

This report documents the live Kaggle API search and comparison of **7 Windows PE / malware datasets** before selecting the best **genuinely raw, unprocessed** dataset for **MalShield PE**.

## 1. Selection Criteria
1. Genuine Windows Portable Executable (PE) headers, sections, or import metadata (not Linux/Android telemetry).
2. **Authentically raw / unprocessed** — real missing values, duplicates, conflicting labels, mixed unstructured text + numeric types, invalid header values, outliers, and class imbalance (zero synthetic errors injected).
3. Sufficient sample size (≥ 10,000 binaries) with reliable Benign/Malicious labels.
4. Compatibility with **safe static-only `pefile` extraction** (so uploaded PE32 files produce the exact feature schema expected by the model).
5. Verified Kaggle URL, download size, license transparency, and temporal metadata feasibility for concept drift analysis.

## 2. Comparison of Live Verified Kaggle Datasets

| # | Dataset Name & Kaggle Link | Download Size | Raw Files & Scale | Genuine PE Metadata? | Raw / Dirty Data Characteristics | Temporal Data (Concept Drift) | License | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | **[Malware Goodware Dataset (`arbazkhan971/malware-goodware-dataset`)](https://www.kaggle.com/datasets/arbazkhan971/malware-goodware-dataset)** | 33.45 MB zip (210 MB CSVs) | `brazilian-malware.csv` (50,181 × 28) + `goodware.csv` (21,116 × 29) | **YES** — PE32 DOS/COFF/Optional headers + `ImportedDlls` + `ImportedSymbols` + `Identify` | **VERY RAW:** 28.34% missing `Identify`, 2,480 exact dups, 6,770 dup `SHA1`s, **18 conflicting labels**, 100% overlapping `goodware.csv`, corrupted `NumberOfRvaAndSizes` & spoofed `TimeDateStamp`, extreme outliers, raw text DLL/API lists | **Real malware `FirstSeenDate` (2013–2019)** *(benign caveat: 100% matches compile `TimeDateStamp` — documented!)* | Kaggle: `Unknown`; upstream academic paper (Ceschin et al., IEEE S&P 2018) | **SELECTED** |
| 2 | **[Benign & Malicious PE Files (`amauricio/pe-files-malwares`)](https://www.kaggle.com/datasets/amauricio/pe-files-malwares)** | 1.62 MB zip (6.7 MB CSV) | `dataset_malwares.csv` (19,611 × 79) + `dataset_test.csv` | YES — `pefile` headers + section stats + suspicious counts | Moderate: 3:1 imbalance, spoofed `TimeDateStamp`, extreme sizes, mostly clean numeric | `TimeDateStamp` only (spoofable compile time; no observation dates) | CC0: Public Domain | Strong runner-up |
| 3 | **[Windows Malwares (`joebeachcapital/windows-malwares`)](https://www.kaggle.com/datasets/joebeachcapital/windows-malwares)** | 10.50 MB zip (1.35 GB raw) | `API_Functions.csv`, `DLLs_Imported.csv`, `PE_Header.csv`, `PE_Section.csv` | YES — multi-class malware families | High-dim sparse binary API matrix (`API_Functions.csv` = 1.3 GB) | No real timestamps | CC BY 4.0 | Too heavy/sparse for free cloud demo |
| 4 | **[Windows Malware Dataset / SOMLAP (`ravikiranvarmap/somlap-data-set`)](https://www.kaggle.com/datasets/ravikiranvarmap/somlap-data-set)** | 3.23 MB zip (19.6 MB CSV) | `SOMLAP DATASET.csv` (51,409 × 109) | YES — pure PE header attributes | Largely pre-structured numeric matrix | No observation timestamps | CC BY-NC-SA 4.0 | Pre-cleaned, no temporal drift |
| 5 | **[Malware Detection Dataset (`adilalizada/dataset-for-my-honours`)](https://www.kaggle.com/datasets/adilalizada/dataset-for-my-honours)** | 5.78 MB zip (46.7 MB CSV) | `PE_Dataset_Labeled.csv` | YES — PExtract DOS/Optional headers, DLLs, APIs | Newer 2025 academic set, low community adoption | No documented drift window | CC BY 4.0 | Less battle-tested |
| 6 | **[BODMAS (`dhoogla/bodmas`)](https://www.kaggle.com/datasets/dhoogla/bodmas)** | 727.93 MB (840 MB parquet) | `bodmas.parquet`, `bodmas-timestamps.parquet` (134,435 × 2,381) | YES — LIEF 0.9.0 vectors (hashed, non-human-readable) | Pre-cleaned float32 matrices; requires legacy `LIEF 0.9.0` (breaks static upload parity on Python 3.13) | **Best** monthly timestamps (Aug 2019–Sep 2020) | CC BY-NC-SA 4.0 | Too large / poor SHAP interpretability & no Python 3.13 upload parity |
| 7 | **[EMBER 2018 v2 Features (`dhoogla/ember-2018-v2-features`)](https://www.kaggle.com/datasets/dhoogla/ember-2018-v2-features)** | 2.29 GB (2.66 GB parquet) | `train/test_ember_2018_v2_features.parquet` (~800k × 2,382) | YES — hashed LIEF histograms/counts | Already cleaned & vectorized by uploader; massive RAM footprint | Pre-split 2017/2018 only | CC BY-NC-SA 4.0 | Too cleaned, too large, opaque features |
| 8 | **[CLaMP (`saurabhshahane/classification-of-malwares`)](https://www.kaggle.com/datasets/saurabhshahane/classification-of-malwares)** | 0.42 MB zip (2.3 MB CSV) | `ClaMP_Raw-5184.csv`, `ClaMP_Integrated-5184.csv` (5,184 × 55/69) | YES — DOS/File/Optional PE headers | No missing values; small sample size (5,184); balanced | `TimeDateStamp` only | CC BY 4.0 | Too small & already clean |

*(Note: `nsaravana/malware-detection` was also screened and rejected because its features are Linux kernel `task_struct` runtime metrics rather than Windows PE headers.)*

## 3. Why `arbazkhan971/malware-goodware-dataset` Won
1. **Genuinely raw & messy:** Real missing values (28.34% in `Identify`), exact & SHA1 duplicates, conflicting ground-truth labels (18 hashes), overlapping duplicate file (`goodware.csv`), corrupted PE header fields, extreme heavy-tailed outliers, and raw unstructured DLL/API text strings.
2. **Real security research benchmark:** Derived from the peer-reviewed **Brazilian Malware Dataset** (*Ceschin et al., IEEE Security & Privacy 2018*).
3. **Human-readable SHAP explanations:** Named PE headers + DLLs + suspicious Win32 APIs make every explanation actionable for SOC analysts.
4. **Exact static PE upload parity:** Every feature used in the production model is extractable directly via Python `pefile` on 32-bit PE32 files without executing binaries.
5. **Honest temporal drift evaluation:** Malware records include genuine observation dates (`2013–2019`), enabling real forward-time recall decay and PSI/KS covariate shift testing while explicitly documenting benign timestamp provenance.

## 4. Citation
> F. Ceschin, F. Pinage, M. Castilho, D. Menotti, L. S. Oliveira, and A. Gregio, *"The Need for Speed: An Analysis of Brazilian Malware Classifiers,"* IEEE Security & Privacy, vol. 16, no. 6, pp. 31–41, 2018. doi:10.1109/MSEC.2018.2875369.
