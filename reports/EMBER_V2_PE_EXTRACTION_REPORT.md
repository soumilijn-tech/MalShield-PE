# MalShield PE — EMBER v2 Static PE Feature Extraction Report

**Status:** ✅ **Implemented, Programmatically Verified, Security-Tested & Enabled**  
**Extractor Module:** `src/ember_v2_extractor.py`  
**Reference Specification:** Official [`elastic/ember`](https://github.com/elastic/ember/blob/master/ember/features.py) `feature_version=2` (`2,381` dimensions)  
**Runtime LIEF Version:** `lief 0.17.6-08dc3b7f` (Python 3.13 binary wheel; `lief>=0.16.0,<1.0.0` in `requirements.txt`)  

---

## 1. Exact Feature Layout Verification (`2,381` → `2,342`)
Verified directly against `data/raw/train_ember_2018_v2_features.parquet`:
- `F1`–`F256` (`idx 0..255`): **ByteHistogram** — sum = `1.00000` (min `1.0`, max `1.0`)
- `F257`–`F512` (`idx 256..511`): **ByteEntropyHistogram** — sum = `1.00000` (min `1.0`, max `1.0`)
- `F513`–`F616` (`idx 512..615`): **StringExtractor** — `F515` = `printables` (median `7,775`), `F612` = string entropy (median `5.594`, max `6.585 ≤ log2(96)`)
- `F617`–`F626` (`idx 616..625`): **GeneralFileInfo** — `F617` = exact byte length, `F619` ∈ `{0.0, 1.0}`
- `F627`–`F688` (`idx 626..687`): **HeaderFileInfo** — verified `FeatureHasher(10)` bucket collisions against raw dropped constant columns: `Machine = []`, `Characteristics = []`, `DllCharacteristics = []`, `Magic = []`
- `F689`–`F943` (`idx 688..942`): **SectionInfo**
- `F944`–`F2223` (`idx 943..2222`): **ImportsInfo**
- `F2224`–`F2351` (`idx 2223..2350`): **ExportsInfo**
- `F2352`–`F2381` (`idx 2351..2380`): **DataDirectories**

**Programmatic Selection Mapping:** `EmberV2PEFeatureExtractor` builds `selected_indices` directly from `feature_columns.json["feature_columns"]` and asserts exact list equality with `models/ember_2018_v2/model_metadata.json["feature_columns"]` (`2,342` features; all `39` dropped constant columns confirmed `== 0.0` across all 10 real Windows PEs tested).

---

## 2. Critical LIEF 0.17.x Compatibility Fixes Discovered & Fixed
1. **NumPy 2.x:** Replaced removed `np.int` with `np.int64`.
2. **`DllCharacteristics` enum drift:** LIEF 0.17.6 emits numeric strings (`['32', '64', '256', '16384']`) instead of enum names. Added explicit Microsoft PE bitmask decoding → `['HIGH_ENTROPY_VA', 'DYNAMIC_BASE', 'NX_COMPAT', 'GUARD_CF', 'TERMINAL_SERVER_AWARE']`.
3. **`Header.Characteristics` enum rename:** LIEF 0.17.6 renamed `CHARA_32BIT_MACHINE` → `NEED_32BIT_MACHINE`. Added explicit PE COFF bitmask decoding matching LIEF 0.9.0 enum names.

---

## 3. End-to-End Goodware & Malware Test Results

### A. Real Windows Goodware PE Binaries (`10 / 10` Correct, Read-Only, Never Executed)
| Binary | Arch | Sections | Imports | String Entropy | Non-Zero Dropped Cols | LightGBM Prob | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `notepad.exe` (`System32`) | `AMD64` | 8 | 339 | `5.851` | `0` | `0.00418` | ✅ Goodware |
| `cmd.exe` (`System32`) | `AMD64` | 8 | 303 | `5.678` | `0` | `0.00081` | ✅ Goodware |
| `whoami.exe` (`System32`) | `AMD64` | 7 | 127 | `5.398` | `0` | `0.01182` | ✅ Goodware |
| `ipconfig.exe` (`System32`) | `AMD64` | 7 | 109 | `5.556` | `0` | `0.00316` | ✅ Goodware |
| `PING.EXE` (`System32`) | `AMD64` | 7 | 70 | `5.402` | `0` | `0.00131` | ✅ Goodware |
| `find.exe` (`System32`) | `AMD64` | 7 | 79 | `5.571` | `0` | `0.00064` | ✅ Goodware |
| `sort.exe` (`System32`) | `AMD64` | 7 | 79 | `5.362` | `0` | `0.00240` | ✅ Goodware |
| `xcopy.exe` (`System32`) | `AMD64` | 7 | 175 | `5.585` | `0` | `0.00076` | ✅ Goodware |
| `HOSTNAME.EXE` (`System32`) | `AMD64` | 7 | 52 | `5.282` | `0` | `0.00240` | ✅ Goodware |
| `tasklist.exe` (`System32`) | `AMD64` | 7 | 183 | `5.642` | `0` | `0.00444` | ✅ Goodware |
| `notepad.exe` (`SysWOW64` PE32) | `I386` | — | — | — | `0` | `0.00121` | ✅ Goodware |

### B. Malware Verification (Safe, Zero Active Malware Downloaded)
- Active live malware binaries are intentionally **never** downloaded onto the host.
- Verified against real labeled EMBER 2018 v2 `X_test.parquet` Malware vectors (`5 / 5` detected with high confidence in `test_ember_v2_extractor.py`).

### C. Safe Validation & Full Test Suite
- `pytest -v`: **`34 / 34` passed** (empty, bad extension `.txt`, missing `MZ` magic, oversized `> 10 MB`, corrupt/truncated PE, zero unsafe execution tokens).

---

## 4. Remaining Limitations
- Training vectors used legacy `LIEF 0.9.0`; runtime uses modern `LIEF 0.17.6` (with COFF & DLL bitmask normalization). Minor edge-case differences may exist on heavily obfuscated/packed PEs.
- Static PE analysis cannot execute or observe runtime payloads. Always corroborate with EDR/sandboxing.
