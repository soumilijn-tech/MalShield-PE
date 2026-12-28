"""Official EMBER v2-compatible static PE feature extractor (modern Python 3.13 + LIEF 0.17.x).

Adapted directly from elastic/ember `ember/features.py` (feature_version=2, 2,381 dimensions)
with explicit compatibility fixes for NumPy 2.x and LIEF 0.17.x:
  - `np.int` -> `np.int64`
  - Explicit PE COFF `DllCharacteristics` bitmask -> official LIEF 0.9.0 enum names
    (LIEF 0.17.x emits numeric strings like '32', '64' instead of 'HIGH_ENTROPY_VA', 'DYNAMIC_BASE')
  - Safe in-memory static parsing ONLY — NEVER executes uploaded files.
  - Enforces hard file-size limits, DOS 'MZ' check, malformed-PE handling, and programmatic
    2,381 -> 2,342 feature selection validation against `feature_columns.json`.

NOTE ON LIEF VERSION DIFFERENCE:
  Original EMBER 2018 v2 dataset vectors were extracted using legacy LIEF 0.9.0 (incompatible
  with Python 3.11–3.13). Minor parser differences can exist between LIEF 0.9.0 and 0.17.x.
  Always display this version caveat transparently in UI and reports.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import lief
import numpy as np
import pandas as pd
from sklearn.feature_extraction import FeatureHasher

LIEF_VERSION = lief.__version__
LIEF_MAJOR, LIEF_MINOR = [int(x) for x in LIEF_VERSION.split(".")[:2]]
LIEF_IS_LEGACY_09 = LIEF_VERSION.startswith("0.9.0")

# Safe upload limits (aligned with .streamlit/config.toml maxUploadSize = 10)
MAX_PE_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_PE_EXTENSIONS = {".exe", ".dll", ".sys", ".scr"}

# Official Microsoft PE COFF Header Characteristics bitmask -> LIEF 0.9.0 enum names
# (LIEF 0.17+ renamed CHARA_32BIT_MACHINE -> NEED_32BIT_MACHINE; decode explicitly for exact v2 parity!)
HEADER_CHARACTERISTICS_MAP = {
    0x0001: "RELOCS_STRIPPED",
    0x0002: "EXECUTABLE_IMAGE",
    0x0004: "LINE_NUMS_STRIPPED",
    0x0008: "LOCAL_SYMS_STRIPPED",
    0x0010: "AGGRESSIVE_WS_TRIM",
    0x0020: "LARGE_ADDRESS_AWARE",
    0x0080: "BYTES_REVERSED_LO",
    0x0100: "CHARA_32BIT_MACHINE",
    0x0200: "DEBUG_STRIPPED",
    0x0400: "REMOVABLE_RUN_FROM_SWAP",
    0x0800: "NET_RUN_FROM_SWAP",
    0x1000: "SYSTEM",
    0x2000: "DLL",
    0x4000: "UP_SYSTEM_ONLY",
    0x8000: "BYTES_REVERSED_HI",
}

# Official Microsoft PE Optional Header DllCharacteristics bitmask -> LIEF 0.9.0 enum names
DLL_CHARACTERISTICS_MAP = {
    0x0020: "HIGH_ENTROPY_VA",
    0x0040: "DYNAMIC_BASE",
    0x0080: "FORCE_INTEGRITY",
    0x0100: "NX_COMPAT",
    0x0200: "NO_ISOLATION",
    0x0400: "NO_SEH",
    0x0800: "NO_BIND",
    0x1000: "APPCONTAINER",
    0x2000: "WDM_DRIVER",
    0x4000: "GUARD_CF",
    0x8000: "TERMINAL_SERVER_AWARE",
}

EXPECTED_RAW_DIM = 2381
EXPECTED_FEATURE_NAMES_2381 = [f"F{i}" for i in range(1, EXPECTED_RAW_DIM + 1)]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMBER_FEATURE_JSON = PROJECT_ROOT / "data" / "processed" / "ember_2018_v2" / "feature_columns.json"
EMBER_MODEL_META_JSON = PROJECT_ROOT / "models" / "ember_2018_v2" / "model_metadata.json"


class EmberExtractionError(ValueError):
    """Raised when an uploaded PE file fails safe validation or static parsing."""


class _FeatureType:
    name = ""
    dim = 0

    def raw_features(self, bytez: bytes, lief_binary):
        raise NotImplementedError

    def process_raw_features(self, raw_obj):
        raise NotImplementedError


class ByteHistogram(_FeatureType):
    name = "histogram"
    dim = 256

    def raw_features(self, bytez: bytes, lief_binary):
        return np.bincount(np.frombuffer(bytez, dtype=np.uint8), minlength=256).tolist()

    def process_raw_features(self, raw_obj):
        counts = np.array(raw_obj, dtype=np.float32)
        s = counts.sum()
        return counts / s if s > 0 else np.zeros(self.dim, dtype=np.float32)


class ByteEntropyHistogram(_FeatureType):
    name = "byteentropy"
    dim = 256

    def __init__(self, step: int = 1024, window: int = 2048):
        self.window = window
        self.step = step

    def _entropy_bin_counts(self, block: np.ndarray):
        c = np.bincount(block >> 4, minlength=16)
        p = c.astype(np.float32) / float(self.window)
        wh = np.where(c)[0]
        H = float(np.sum(-p[wh] * np.log2(p[wh])) * 2.0)
        Hbin = min(int(H * 2), 15)
        return Hbin, c

    def raw_features(self, bytez: bytes, lief_binary):
        output = np.zeros((16, 16), dtype=np.int64)
        a = np.frombuffer(bytez, dtype=np.uint8)
        if a.shape[0] < self.window:
            Hbin, c = self._entropy_bin_counts(a)
            output[Hbin, :] += c
        else:
            shape = a.shape[:-1] + (a.shape[-1] - self.window + 1, self.window)
            strides = a.strides + (a.strides[-1],)
            blocks = np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)[:: self.step, :]
            for block in blocks:
                Hbin, c = self._entropy_bin_counts(block)
                output[Hbin, :] += c
        return output.flatten().tolist()

    def process_raw_features(self, raw_obj):
        counts = np.array(raw_obj, dtype=np.float32)
        s = counts.sum()
        return counts / s if s > 0 else np.zeros(self.dim, dtype=np.float32)


class StringExtractor(_FeatureType):
    name = "strings"
    dim = 104  # 1 + 1 + 1 + 96 + 1 + 1 + 1 + 1 + 1

    def __init__(self):
        self._allstrings = re.compile(rb"[\x20-\x7f]{5,}")
        self._paths = re.compile(rb"c:\\", re.IGNORECASE)
        self._urls = re.compile(rb"https?://", re.IGNORECASE)
        self._registry = re.compile(rb"HKEY_")
        self._mz = re.compile(rb"MZ")

    def raw_features(self, bytez: bytes, lief_binary):
        allstrings = self._allstrings.findall(bytez)
        if allstrings:
            lengths = [len(s) for s in allstrings]
            avlength = sum(lengths) / len(lengths)
            shifted = np.frombuffer(b"".join(allstrings), dtype=np.uint8).astype(np.int64) - 0x20
            c = np.bincount(shifted, minlength=96)
            csum = int(c.sum())
            p = c.astype(np.float32) / csum
            wh = np.where(c)[0]
            H = float(np.sum(-p[wh] * np.log2(p[wh])))
        else:
            avlength = 0.0
            c = np.zeros(96, dtype=np.int64)
            H = 0.0
            csum = 0

        return {
            "numstrings": len(allstrings),
            "avlength": avlength,
            "printabledist": c.tolist(),
            "printables": csum,
            "entropy": H,
            "paths": len(self._paths.findall(bytez)),
            "urls": len(self._urls.findall(bytez)),
            "registry": len(self._registry.findall(bytez)),
            "MZ": len(self._mz.findall(bytez)),
        }

    def process_raw_features(self, raw_obj):
        hist_div = float(raw_obj["printables"]) if raw_obj["printables"] > 0 else 1.0
        return np.hstack([
            raw_obj["numstrings"],
            raw_obj["avlength"],
            raw_obj["printables"],
            np.asarray(raw_obj["printabledist"], dtype=np.float32) / hist_div,
            raw_obj["entropy"],
            raw_obj["paths"],
            raw_obj["urls"],
            raw_obj["registry"],
            raw_obj["MZ"],
        ]).astype(np.float32)


class GeneralFileInfo(_FeatureType):
    name = "general"
    dim = 10

    def raw_features(self, bytez: bytes, lief_binary):
        if lief_binary is None:
            return {
                "size": len(bytez), "vsize": 0, "has_debug": 0, "exports": 0, "imports": 0,
                "has_relocations": 0, "has_resources": 0, "has_signature": 0, "has_tls": 0, "symbols": 0,
            }
        has_sig = int(lief_binary.has_signatures) if hasattr(lief_binary, "has_signatures") else int(getattr(lief_binary, "has_signature", 0))
        return {
            "size": len(bytez),
            "vsize": int(lief_binary.virtual_size),
            "has_debug": int(lief_binary.has_debug),
            "exports": len(lief_binary.exported_functions),
            "imports": len(lief_binary.imported_functions),
            "has_relocations": int(lief_binary.has_relocations),
            "has_resources": int(lief_binary.has_resources),
            "has_signature": has_sig,
            "has_tls": int(lief_binary.has_tls),
            "symbols": len(lief_binary.symbols),
        }

    def process_raw_features(self, raw_obj):
        return np.asarray([
            raw_obj["size"], raw_obj["vsize"], raw_obj["has_debug"], raw_obj["exports"], raw_obj["imports"],
            raw_obj["has_relocations"], raw_obj["has_resources"], raw_obj["has_signature"], raw_obj["has_tls"],
            raw_obj["symbols"],
        ], dtype=np.float32)


class HeaderFileInfo(_FeatureType):
    name = "header"
    dim = 62

    @staticmethod
    def _dll_characteristic_names(opt_hdr) -> list[str]:
        # LIEF 0.17+ returns integer flag strings; decode bitmask explicitly to match LIEF 0.9.0 enum names!
        raw_val = int(getattr(opt_hdr, "dll_characteristics", 0))
        names = [name for bit, name in DLL_CHARACTERISTICS_MAP.items() if raw_val & bit]
        return names

    def raw_features(self, bytez: bytes, lief_binary):
        raw_obj = {
            "coff": {"timestamp": 0, "machine": "", "characteristics": []},
            "optional": {
                "subsystem": "", "dll_characteristics": [], "magic": "",
                "major_image_version": 0, "minor_image_version": 0,
                "major_linker_version": 0, "minor_linker_version": 0,
                "major_operating_system_version": 0, "minor_operating_system_version": 0,
                "major_subsystem_version": 0, "minor_subsystem_version": 0,
                "sizeof_code": 0, "sizeof_headers": 0, "sizeof_heap_commit": 0,
            },
        }
        if lief_binary is None:
            return raw_obj
        oh = lief_binary.optional_header
        fh = lief_binary.header
        raw_obj["coff"]["timestamp"] = int(fh.time_date_stamps)
        raw_obj["coff"]["machine"] = str(fh.machine).split(".")[-1]
        raw_chars = int(getattr(fh, "characteristics", 0))
        raw_obj["coff"]["characteristics"] = [name for bit, name in HEADER_CHARACTERISTICS_MAP.items() if raw_chars & bit]
        raw_obj["optional"]["subsystem"] = str(oh.subsystem).split(".")[-1]
        raw_obj["optional"]["dll_characteristics"] = self._dll_characteristic_names(oh)
        raw_obj["optional"]["magic"] = str(oh.magic).split(".")[-1]
        raw_obj["optional"]["major_image_version"] = int(oh.major_image_version)
        raw_obj["optional"]["minor_image_version"] = int(oh.minor_image_version)
        raw_obj["optional"]["major_linker_version"] = int(oh.major_linker_version)
        raw_obj["optional"]["minor_linker_version"] = int(oh.minor_linker_version)
        raw_obj["optional"]["major_operating_system_version"] = int(oh.major_operating_system_version)
        raw_obj["optional"]["minor_operating_system_version"] = int(oh.minor_operating_system_version)
        raw_obj["optional"]["major_subsystem_version"] = int(oh.major_subsystem_version)
        raw_obj["optional"]["minor_subsystem_version"] = int(oh.minor_subsystem_version)
        raw_obj["optional"]["sizeof_code"] = int(oh.sizeof_code)
        raw_obj["optional"]["sizeof_headers"] = int(oh.sizeof_headers)
        raw_obj["optional"]["sizeof_heap_commit"] = int(oh.sizeof_heap_commit)
        return raw_obj

    def process_raw_features(self, raw_obj):
        return np.hstack([
            raw_obj["coff"]["timestamp"],
            FeatureHasher(10, input_type="string").transform([[raw_obj["coff"]["machine"]]]).toarray()[0],
            FeatureHasher(10, input_type="string").transform([raw_obj["coff"]["characteristics"]]).toarray()[0],
            FeatureHasher(10, input_type="string").transform([[raw_obj["optional"]["subsystem"]]]).toarray()[0],
            FeatureHasher(10, input_type="string").transform([raw_obj["optional"]["dll_characteristics"]]).toarray()[0],
            FeatureHasher(10, input_type="string").transform([[raw_obj["optional"]["magic"]]]).toarray()[0],
            raw_obj["optional"]["major_image_version"],
            raw_obj["optional"]["minor_image_version"],
            raw_obj["optional"]["major_linker_version"],
            raw_obj["optional"]["minor_linker_version"],
            raw_obj["optional"]["major_operating_system_version"],
            raw_obj["optional"]["minor_operating_system_version"],
            raw_obj["optional"]["major_subsystem_version"],
            raw_obj["optional"]["minor_subsystem_version"],
            raw_obj["optional"]["sizeof_code"],
            raw_obj["optional"]["sizeof_headers"],
            raw_obj["optional"]["sizeof_heap_commit"],
        ]).astype(np.float32)


class SectionInfo(_FeatureType):
    name = "section"
    dim = 255  # 5 + 50*5

    @staticmethod
    def _properties(s) -> list[str]:
        return [str(c).split(".")[-1] for c in s.characteristics_lists]

    def raw_features(self, bytez: bytes, lief_binary):
        if lief_binary is None:
            return {"entry": "", "sections": []}
        entry_section = ""
        try:
            if LIEF_MAJOR > 0 or (LIEF_MAJOR == 0 and LIEF_MINOR >= 12):
                sec = lief_binary.section_from_rva(lief_binary.entrypoint - lief_binary.imagebase)
                if sec is not None:
                    entry_section = sec.name
            else:
                entry_section = lief_binary.section_from_offset(lief_binary.entrypoint).name
        except Exception:
            entry_section = ""
        if not entry_section:
            for s in lief_binary.sections:
                if lief.PE.Section.CHARACTERISTICS.MEM_EXECUTE in s.characteristics_lists if hasattr(lief.PE.Section, "CHARACTERISTICS") else "MEM_EXECUTE" in self._properties(s):
                    entry_section = s.name
                    break
        return {
            "entry": entry_section,
            "sections": [
                {"name": s.name, "size": int(s.size), "entropy": float(s.entropy), "vsize": int(s.virtual_size), "props": self._properties(s)}
                for s in lief_binary.sections
            ],
        }

    def process_raw_features(self, raw_obj):
        sections = raw_obj["sections"]
        general = [
            len(sections),
            sum(1 for s in sections if s["size"] == 0),
            sum(1 for s in sections if s["name"] == ""),
            sum(1 for s in sections if "MEM_READ" in s["props"] and "MEM_EXECUTE" in s["props"]),
            sum(1 for s in sections if "MEM_WRITE" in s["props"]),
        ]
        # Safe empty-list handling for sklearn FeatureHasher
        s_sizes = [(s["name"], s["size"]) for s in sections]
        s_ent = [(s["name"], s["entropy"]) for s in sections]
        s_vsize = [(s["name"], s["vsize"]) for s in sections]
        entry_chars = [p for s in sections for p in s["props"] if s["name"] == raw_obj["entry"]]
        return np.hstack([
            general,
            FeatureHasher(50, input_type="pair").transform([s_sizes]).toarray()[0],
            FeatureHasher(50, input_type="pair").transform([s_ent]).toarray()[0],
            FeatureHasher(50, input_type="pair").transform([s_vsize]).toarray()[0],
            FeatureHasher(50, input_type="string").transform([[raw_obj["entry"]]]).toarray()[0],
            FeatureHasher(50, input_type="string").transform([entry_chars]).toarray()[0],
        ]).astype(np.float32)


class ImportsInfo(_FeatureType):
    name = "imports"
    dim = 1280

    def raw_features(self, bytez: bytes, lief_binary):
        imports: dict[str, list[str]] = {}
        if lief_binary is None:
            return imports
        for lib in lief_binary.imports:
            if lib.name not in imports:
                imports[lib.name] = []
            for entry in lib.entries:
                if entry.is_ordinal:
                    imports[lib.name].append(f"ordinal{entry.ordinal}")
                else:
                    imports[lib.name].append(entry.name[:10000])
        return imports

    def process_raw_features(self, raw_obj):
        libraries = list({l.lower() for l in raw_obj.keys()})
        imp_strs = [f"{lib.lower()}:{e}" for lib, elist in raw_obj.items() for e in elist]
        return np.hstack([
            FeatureHasher(256, input_type="string").transform([libraries]).toarray()[0],
            FeatureHasher(1024, input_type="string").transform([imp_strs]).toarray()[0],
        ]).astype(np.float32)


class ExportsInfo(_FeatureType):
    name = "exports"
    dim = 128

    def raw_features(self, bytez: bytes, lief_binary):
        if lief_binary is None:
            return []
        out = []
        for exp in lief_binary.exported_functions:
            name = exp.name if hasattr(exp, "name") else str(exp)
            out.append(name[:10000])
        return out

    def process_raw_features(self, raw_obj):
        return FeatureHasher(128, input_type="string").transform([raw_obj]).toarray()[0].astype(np.float32)


class DataDirectories(_FeatureType):
    name = "datadirectories"
    dim = 30

    def __init__(self):
        self._name_order = [
            "EXPORT_TABLE", "IMPORT_TABLE", "RESOURCE_TABLE", "EXCEPTION_TABLE", "CERTIFICATE_TABLE",
            "BASE_RELOCATION_TABLE", "DEBUG", "ARCHITECTURE", "GLOBAL_PTR", "TLS_TABLE", "LOAD_CONFIG_TABLE",
            "BOUND_IMPORT", "IAT", "DELAY_IMPORT_DESCRIPTOR", "CLR_RUNTIME_HEADER",
        ]

    def raw_features(self, bytez: bytes, lief_binary):
        if lief_binary is None:
            return []
        return [
            {
                "name": str(dd.type).split(".")[-1],
                "size": int(dd.size),
                "virtual_address": int(dd.rva),
            }
            for dd in lief_binary.data_directories
        ]

    def process_raw_features(self, raw_obj):
        features = np.zeros(self.dim, dtype=np.float32)
        for i in range(len(self._name_order)):
            if i < len(raw_obj):
                features[2 * i] = raw_obj[i]["size"]
                features[2 * i + 1] = raw_obj[i]["virtual_address"]
        return features


class EmberV2PEFeatureExtractor:
    """Official EMBER feature_version=2 layout (2,381 dims) mapped programmatically to 2,342 model features."""

    def __init__(self, feature_columns_2342: list[str] | None = None):
        self.features = [
            ByteHistogram(),
            ByteEntropyHistogram(),
            StringExtractor(),
            GeneralFileInfo(),
            HeaderFileInfo(),
            SectionInfo(),
            ImportsInfo(),
            ExportsInfo(),
            DataDirectories(),
        ]
        self.dim = sum(f.dim for f in self.features)
        assert self.dim == EXPECTED_RAW_DIM, f"Unexpected raw EMBER dim {self.dim} != {EXPECTED_RAW_DIM}"

        if feature_columns_2342 is None:
            fmeta = json.loads(EMBER_FEATURE_JSON.read_text(encoding="utf-8"))
            feature_columns_2342 = fmeta["feature_columns"]

        # Programmatically validate every selected feature exists in F1..F2381 and preserve exact order
        raw_index_map = {name: i for i, name in enumerate(EXPECTED_FEATURE_NAMES_2381)}
        missing = [c for c in feature_columns_2342 if c not in raw_index_map]
        if missing:
            raise ValueError(f"Selected feature columns missing from EMBER v2 schema: {missing[:5]}")

        self.selected_columns = list(feature_columns_2342)
        self.selected_indices = np.array([raw_index_map[c] for c in self.selected_columns], dtype=np.int64)

        # Verify against model_metadata.json when available
        if EMBER_MODEL_META_JSON.exists():
            mmeta = json.loads(EMBER_MODEL_META_JSON.read_text(encoding="utf-8"))
            if mmeta.get("feature_columns") != self.selected_columns:
                raise ValueError("Selected 2,342 feature ordering does not match trained model_metadata.json!")

    @staticmethod
    def validate_pe_bytes(bytez: bytes, filename: str = "uploaded.exe") -> None:
        if not bytez:
            raise EmberExtractionError("Uploaded file is empty (0 bytes).")
        if len(bytez) > MAX_PE_UPLOAD_BYTES:
            mb = len(bytez) / (1024 * 1024)
            raise EmberExtractionError(f"File size ({mb:.2f} MB) exceeds safe static limit ({MAX_PE_UPLOAD_BYTES // (1024*1024)} MB).")
        suffix = Path(filename).suffix.lower()
        if suffix and suffix not in ALLOWED_PE_EXTENSIONS:
            raise EmberExtractionError(f"Unsupported extension '{suffix}'. Allowed static PE types: {sorted(ALLOWED_PE_EXTENSIONS)}.")
        if len(bytez) < 64 or bytez[:2] != b"MZ":
            raise EmberExtractionError("Invalid PE signature: missing DOS 'MZ' magic bytes.")

    def extract_raw_and_vector(self, bytez: bytes, filename: str = "uploaded.exe") -> dict[str, Any]:
        """Parse PE bytes strictly in memory and return raw metadata + 2,381 + 2,342 vectors."""
        self.validate_pe_bytes(bytez, filename=filename)

        try:
            lief_binary = lief.PE.parse(list(bytez))
        except Exception as exc:
            raise EmberExtractionError(f"Malformed PE binary (safe parser error): {exc}") from exc

        if lief_binary is None:
            raise EmberExtractionError("File could not be parsed as a valid Windows PE binary.")

        raw_obj = {fe.name: fe.raw_features(bytez, lief_binary) for fe in self.features}
        vec_2381 = np.hstack([fe.process_raw_features(raw_obj[fe.name]) for fe in self.features]).astype(np.float32)

        if vec_2381.shape != (EXPECTED_RAW_DIM,):
            raise EmberExtractionError(f"Internal extractor error: expected ({EXPECTED_RAW_DIM},), got {vec_2381.shape}.")
        if not np.isfinite(vec_2381).all():
            raise EmberExtractionError("Extracted PE vector contains non-finite (NaN/Inf) values.")

        vec_2342 = vec_2381[self.selected_indices].astype(np.float32)
        if not np.isfinite(vec_2342).all():
            raise EmberExtractionError("Selected 2,342-feature vector contains non-finite values.")

        return {
            "filename": filename,
            "sha256": hashlib.sha256(bytez).hexdigest(),
            "sha1": hashlib.sha1(bytez).hexdigest(),
            "size_bytes": len(bytez),
            "machine": raw_obj["header"]["coff"]["machine"],
            "magic": raw_obj["header"]["optional"]["magic"],
            "subsystem": raw_obj["header"]["optional"]["subsystem"],
            "dll_characteristics": raw_obj["header"]["optional"]["dll_characteristics"],
            "num_sections": len(raw_obj["section"]["sections"]),
            "num_imports": int(raw_obj["general"]["imports"]),
            "num_exports": int(raw_obj["general"]["exports"]),
            "has_signature": bool(raw_obj["general"]["has_signature"]),
            "string_entropy": round(float(raw_obj["strings"]["entropy"]), 4),
            "lief_version": LIEF_VERSION,
            "is_legacy_lief_09": LIEF_IS_LEGACY_09,
            "vector_2381": vec_2381,
            "vector_2342": vec_2342,
            "feature_df": pd.DataFrame([vec_2342], columns=self.selected_columns),
        }
