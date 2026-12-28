"""Feature engineering with exact parity between training data and live static PE extraction.

Every feature produced here derives strictly from:
  - Standard PE32 header fields (NUMERIC_PE_BASE_COLS)
  - Whole-file Shannon entropy (Entropy)
  - Lowercase space-delimited ImportedDlls & ImportedSymbols
Never touches FirstSeenDate, SHA1, Label, or Identify (PEiD).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import SUSPICIOUS_APIS

# Security-relevant Windows DLLs present broadly across PE binaries
# (Checked by exact lowercase token match inside ImportedDlls)
KEY_DLLS = [
    "kernel32.dll",
    "user32.dll",
    "advapi32.dll",
    "ws2_32.dll",
    "wininet.dll",
    "urlmon.dll",
    "shell32.dll",
    "ole32.dll",
    "oleaut32.dll",
    "gdi32.dll",
    "ntdll.dll",
    "crypt32.dll",
    "msvcrt.dll",
    "psapi.dll",
    "comctl32.dll",
    "comdlg32.dll",
    "version.dll",
    "shlwapi.dll",
    "mscoree.dll",
    "msvbvm60.dll",
]

# Key individual Win32 API indicators (extractable directly from PE Import Directory)
KEY_APIS = [
    "virtualalloc",
    "virtualprotect",
    "writeprocessmemory",
    "createremotethread",
    "loadlibrarya",
    "getprocaddress",
    "isdebuggerpresent",
    "shellexecutea",
    "createprocessa",
    "regsetvalueexa",
    "urldownloadtofilea",
    "internetopena",
    "internetreadfile",
    "getasynckeystate",
    "findresourcea",
    "lockresource",
    "wsastartup",
    "adjusttokenprivileges",
    "cryptencrypt",
    "winexec",
]

BASE_NUMERIC_FEATURES_WITH_TS = [
    "BaseOfCode",
    "BaseOfData",
    "Characteristics",
    "DllCharacteristics",
    "Entropy",
    "FileAlignment",
    "ImageBase",
    "Machine",
    "NumberOfRvaAndSizes",
    "NumberOfSections",
    "NumberOfSymbols",
    "PointerToSymbolTable",
    "Size",
    "SizeOfCode",
    "SizeOfHeaders",
    "SizeOfImage",
    "SizeOfInitializedData",
    "SizeOfUninitializedData",
    "TimeDateStamp",
]

# TimeDateStamp-free list for ablation testing (avoids compile-date shortcut/spoofing)
BASE_NUMERIC_FEATURES_NO_TS = [c for c in BASE_NUMERIC_FEATURES_WITH_TS if c != "TimeDateStamp"]

LOG_TRANSFORM_COLS = [
    "BaseOfCode",
    "BaseOfData",
    "ImageBase",
    "NumberOfRvaAndSizes",
    "NumberOfSymbols",
    "PointerToSymbolTable",
    "Size",
    "SizeOfCode",
    "SizeOfHeaders",
    "SizeOfImage",
    "SizeOfInitializedData",
    "SizeOfUninitializedData",
]


def _tokenize_space(s: str) -> set[str]:
    if not isinstance(s, str) or not s.strip():
        return set()
    return set(s.lower().split())


def engineer_features(df: pd.DataFrame, include_timestamp: bool = False) -> pd.DataFrame:
    """Build deterministic, leakage-free numerical feature matrix from raw/cleaned PE rows.

    Args:
        df: DataFrame containing the 19 PE header numeric columns plus
            `ImportedDlls` and `ImportedSymbols`.
        include_timestamp: Whether to include raw `TimeDateStamp` and derived
            year/suspicious-timestamp flags. Default False for primary model
            to prevent compile-date shortcut reliance; True is used in ablation.
    """
    base_cols = BASE_NUMERIC_FEATURES_WITH_TS if include_timestamp else BASE_NUMERIC_FEATURES_NO_TS
    out = pd.DataFrame(index=df.index)

    # 1. Raw PE header fields (strict float64, clipped >= 0)
    for c in base_cols:
        out[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).clip(lower=0.0)

    # 2. Domain structural ratios & anomaly flags (all computable via pefile)
    size_safe = np.maximum(out["Size"], 1.0)
    img_safe = np.maximum(out["SizeOfImage"], 1.0)
    sec_safe = np.maximum(out["NumberOfSections"], 1.0)

    out["code_to_file_ratio"] = np.clip(out["SizeOfCode"] / size_safe, 0.0, 100.0)
    out["init_data_to_file_ratio"] = np.clip(out["SizeOfInitializedData"] / size_safe, 0.0, 100.0)
    out["image_to_file_ratio"] = np.clip(out["SizeOfImage"] / size_safe, 0.0, 1000.0)
    out["code_to_image_ratio"] = np.clip(out["SizeOfCode"] / img_safe, 0.0, 100.0)
    out["headers_to_file_ratio"] = np.clip(out["SizeOfHeaders"] / size_safe, 0.0, 1.0)
    out["bytes_per_section"] = np.log1p(size_safe / sec_safe)
    out["log_file_size"] = np.log1p(out["Size"])
    out["is_high_entropy"] = (out["Entropy"] >= 7.0).astype(float)
    out["flag_rva_anomalous"] = (out["NumberOfRvaAndSizes"] != 16).astype(float)
    out["flag_headers_unaligned"] = (out["SizeOfHeaders"] % 512 != 0).astype(float)
    out["has_aslr"] = ((out["DllCharacteristics"].astype(np.int64) & 0x0040) != 0).astype(float)
    out["has_dep_nx"] = ((out["DllCharacteristics"].astype(np.int64) & 0x0100) != 0).astype(float)
    out["has_seh_disabled"] = ((out["DllCharacteristics"].astype(np.int64) & 0x0400) != 0).astype(float)
    out["is_dll_characteristic"] = ((out["Characteristics"].astype(np.int64) & 0x2000) != 0).astype(float)
    out["is_executable_characteristic"] = ((out["Characteristics"].astype(np.int64) & 0x0002) != 0).astype(float)

    if include_timestamp:
        ts_dt = pd.to_datetime(out["TimeDateStamp"], unit="s", errors="coerce", utc=True)
        yr = ts_dt.dt.year.fillna(0)
        out["flag_timestamp_suspicious"] = ((yr < 1995) | (yr > 2019) | (out["TimeDateStamp"] == 0)).astype(float)

    # 3. DLL & Win32 API import features (static Import Directory only)
    dll_series = df["ImportedDlls"].fillna("").astype(str).str.lower()
    sym_series = df["ImportedSymbols"].fillna("").astype(str).str.lower()

    dll_sets = [_tokenize_space(s) for s in dll_series]
    sym_sets = [_tokenize_space(s) for s in sym_series]

    out["num_imported_dlls"] = np.array([len(s) for s in dll_sets], dtype=float)
    out["num_imported_symbols"] = np.array([len(s) for s in sym_sets], dtype=float)
    out["symbols_per_dll"] = out["num_imported_symbols"] / np.maximum(out["num_imported_dlls"], 1.0)
    out["suspicious_api_count"] = np.array([len(s & SUSPICIOUS_APIS) for s in sym_sets], dtype=float)
    out["suspicious_api_ratio"] = out["suspicious_api_count"] / np.maximum(out["num_imported_symbols"], 1.0)
    out["has_no_imports"] = (out["num_imported_dlls"] == 0).astype(float)
    out["is_dotnet_binary"] = np.array([1.0 if "mscoree.dll" in s else 0.0 for s in dll_sets], dtype=float)

    # Binary presence flags for key Windows DLLs
    for dll in KEY_DLLS:
        col = "dll_" + dll.replace(".dll", "")
        out[col] = np.array([1.0 if dll in s else 0.0 for s in dll_sets], dtype=float)

    # Binary presence flags for key security-sensitive APIs
    for api in KEY_APIS:
        col = "api_" + api
        out[col] = np.array([1.0 if api in s else 0.0 for s in sym_sets], dtype=float)

    # Replace any inf/-inf created by corrupted header ratios
    out = out.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out


def make_log_safe_copy(X: pd.DataFrame) -> pd.DataFrame:
    """Apply log1p to heavy-tailed size/address columns (used inside Logistic Regression pipeline)."""
    X_out = X.copy()
    for c in LOG_TRANSFORM_COLS:
        if c in X_out.columns:
            X_out[c] = np.log1p(np.maximum(X_out[c], 0.0))
    return X_out


def get_feature_names(include_timestamp: bool = False) -> list[str]:
    """Return canonical ordered feature names for exact train/inference parity."""
    dummy = pd.DataFrame(
        {
            **{c: [0.0] for c in BASE_NUMERIC_FEATURES_WITH_TS},
            "ImportedDlls": [""],
            "ImportedSymbols": [""],
        }
    )
    return list(engineer_features(dummy, include_timestamp=include_timestamp).columns)
