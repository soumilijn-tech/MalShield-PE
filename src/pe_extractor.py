"""Safe static-only Windows PE feature extractor using `pefile`.

SECURITY GUARANTEES:
- NEVER executes, loads, or runs any uploaded file.
- Parses bytes strictly in memory with safe file-size limits.
- Validates DOS ('MZ') and PE ('PE\\0\\0') signatures.
- Explicitly rejects PE32+ (64-bit) binaries because the training dataset
  contains 32-bit PE32 binaries only (prevents silent out-of-distribution errors).
- Produces the EXACT raw feature schema consumed by `src/features.py`.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Any

import pandas as pd
import pefile

from src.config import MAX_UPLOAD_BYTES
from src.features import engineer_features


class PEExtractionError(ValueError):
    """Raised when an uploaded file cannot be safely or validly parsed as a PE32 binary."""


def compute_shannon_entropy(data: bytes) -> float:
    """Compute whole-file Shannon entropy in bits/byte (range [0.0, 8.0])."""
    if not data:
        return 0.0
    counts = Counter(data)
    total = float(len(data))
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return round(entropy, 6)


def extract_raw_pe_dict(file_bytes: bytes, filename: str = "uploaded_file") -> dict[str, Any]:
    """Statically parse raw bytes of a 32-bit Windows PE file into a dict matching the cleaned schema.

    Raises:
        PEExtractionError: If empty, oversized, not a valid PE, or unsupported architecture (e.g. PE32+ 64-bit).
    """
    if not file_bytes:
        raise PEExtractionError("Uploaded file is empty (0 bytes).")

    if len(file_bytes) > MAX_UPLOAD_BYTES:
        mb = len(file_bytes) / (1024 * 1024)
        limit_mb = MAX_UPLOAD_BYTES / (1024 * 1024)
        raise PEExtractionError(
            f"File size ({mb:.2f} MB) exceeds the safe static analysis limit ({limit_mb:.0f} MB)."
        )

    if len(file_bytes) < 64 or file_bytes[:2] != b"MZ":
        raise PEExtractionError(
            "Invalid executable signature: missing DOS 'MZ' magic bytes. Only Windows PE files are supported."
        )

    pe = None
    try:
        pe = pefile.PE(data=file_bytes, fast_load=False)
    except pefile.PEFormatError as exc:
        raise PEExtractionError(f"Malformed or non-PE binary structure: {exc}") from exc
    except Exception as exc:
        raise PEExtractionError(f"Static PE parser failed safely: {exc}") from exc

    try:
        # Check PE optional header Magic: 0x10B (267) = PE32 (32-bit), 0x20B (523) = PE32+ (64-bit)
        magic = int(getattr(pe.OPTIONAL_HEADER, "Magic", 0))
        if magic != 0x10B:
            arch_label = "PE32+ (64-bit)" if magic == 0x20B else f"unknown magic ({hex(magic)})"
            raise PEExtractionError(
                f"Unsupported architecture: detected {arch_label}. "
                "The MalShield PE model was trained exclusively on 32-bit PE32 binaries "
                "(Brazilian Malware Dataset, Magic=267 / 0x10B). "
                "Refusing to run an out-of-distribution prediction."
            )

        fh = pe.FILE_HEADER
        oh = pe.OPTIONAL_HEADER

        dlls: list[str] = []
        symbols: list[str] = []
        if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
            for entry in pe.DIRECTORY_ENTRY_IMPORT:
                if entry.dll:
                    try:
                        dlls.append(entry.dll.decode("utf-8", errors="ignore").lower().strip())
                    except Exception:
                        pass
                for imp in entry.imports:
                    if imp.name:
                        try:
                            symbols.append(imp.name.decode("utf-8", errors="ignore").lower().strip())
                        except Exception:
                            pass

        section_summary = []
        for sec in pe.sections:
            try:
                sec_name = sec.Name.rstrip(b"\x00").decode("utf-8", errors="replace")
            except Exception:
                sec_name = "unknown"
            section_summary.append(
                {
                    "name": sec_name,
                    "virtual_size": int(sec.Misc_VirtualSize),
                    "raw_size": int(sec.SizeOfRawData),
                    "entropy": round(float(sec.get_entropy()), 3),
                }
            )

        record: dict[str, Any] = {
            "filename": filename,
            "sha256": hashlib.sha256(file_bytes).hexdigest(),
            "sha1": hashlib.sha1(file_bytes).hexdigest(),
            "magic": magic,
            "is_pe32": True,
            "sections": section_summary,
            # Exact schema columns matching cleaned dataset
            "BaseOfCode": int(getattr(oh, "BaseOfCode", 0)),
            "BaseOfData": int(getattr(oh, "BaseOfData", 0)),
            "Characteristics": int(getattr(fh, "Characteristics", 0)),
            "DllCharacteristics": int(getattr(oh, "DllCharacteristics", 0)),
            "Entropy": compute_shannon_entropy(file_bytes),
            "FileAlignment": int(getattr(oh, "FileAlignment", 0)),
            "ImageBase": int(getattr(oh, "ImageBase", 0)),
            "Machine": int(getattr(fh, "Machine", 0)),
            "NumberOfRvaAndSizes": int(getattr(oh, "NumberOfRvaAndSizes", 0)),
            "NumberOfSections": int(getattr(fh, "NumberOfSections", 0)),
            "NumberOfSymbols": int(getattr(fh, "NumberOfSymbols", 0)),
            "PointerToSymbolTable": int(getattr(fh, "PointerToSymbolTable", 0)),
            "Size": int(len(file_bytes)),
            "SizeOfCode": int(getattr(oh, "SizeOfCode", 0)),
            "SizeOfHeaders": int(getattr(oh, "SizeOfHeaders", 0)),
            "SizeOfImage": int(getattr(oh, "SizeOfImage", 0)),
            "SizeOfInitializedData": int(getattr(oh, "SizeOfInitializedData", 0)),
            "SizeOfUninitializedData": int(getattr(oh, "SizeOfUninitializedData", 0)),
            "TimeDateStamp": int(getattr(fh, "TimeDateStamp", 0)),
            "ImportedDlls": " ".join(dlls),
            "ImportedSymbols": " ".join(symbols),
        }
        return record
    finally:
        if pe is not None:
            pe.close()


def extract_feature_frame(
    file_bytes: bytes,
    filename: str = "uploaded_file",
    include_timestamp: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse a PE32 binary safely and return (model_ready_feature_df, metadata_dict)."""
    raw = extract_raw_pe_dict(file_bytes, filename=filename)
    df_row = pd.DataFrame([raw])
    X = engineer_features(df_row, include_timestamp=include_timestamp)
    return X, raw
