"""Tests for safe static-only PE32 extraction (never executes binaries)."""

import struct
import pytest

from src.config import MAX_UPLOAD_BYTES
from src.features import get_feature_names
from src.pe_extractor import PEExtractionError, compute_shannon_entropy, extract_feature_frame


def _build_minimal_pe_bytes(magic: int = 0x10B) -> bytes:
    """Construct a tiny synthetic in-memory PE header purely for unit-testing pefile parsing."""
    buf = bytearray(1024)
    # DOS header
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, 0x80)  # e_lfanew = 0x80
    # PE signature
    buf[0x80:0x84] = b"PE\x00\x00"
    # IMAGE_FILE_HEADER (20 bytes at 0x84)
    machine = 0x014C if magic == 0x10B else 0x8664
    num_sections = 1
    opt_size = 0xE0 if magic == 0x10B else 0xF0
    struct.pack_into("<HHIIIHH", buf, 0x84, machine, num_sections, 1400000000, 0, 0, opt_size, 0x0102)
    # Optional header (at 0x98)
    struct.pack_into("<H", buf, 0x98, magic)
    if magic == 0x10B:
        struct.pack_into("<I", buf, 0x98 + 4, 0x200)     # SizeOfCode
        struct.pack_into("<I", buf, 0x98 + 20, 0x1000)   # BaseOfCode
        struct.pack_into("<I", buf, 0x98 + 24, 0x2000)   # BaseOfData
        struct.pack_into("<I", buf, 0x98 + 28, 0x400000) # ImageBase
        struct.pack_into("<I", buf, 0x98 + 32, 0x1000)   # SectionAlignment
        struct.pack_into("<I", buf, 0x98 + 36, 0x200)    # FileAlignment
        struct.pack_into("<I", buf, 0x98 + 56, 0x3000)   # SizeOfImage
        struct.pack_into("<I", buf, 0x98 + 60, 0x200)    # SizeOfHeaders
        struct.pack_into("<H", buf, 0x98 + 70, 0x0140)   # DllCharacteristics
        struct.pack_into("<I", buf, 0x98 + 92, 16)       # NumberOfRvaAndSizes
        sec_off = 0x98 + opt_size
    else:
        struct.pack_into("<I", buf, 0x98 + 56, 0x3000)
        struct.pack_into("<I", buf, 0x98 + 60, 0x200)
        struct.pack_into("<I", buf, 0x98 + 108, 16)
        sec_off = 0x98 + opt_size
    # Minimal .text section header (40 bytes)
    buf[sec_off : sec_off + 5] = b".text"
    struct.pack_into("<IIII", buf, sec_off + 8, 0x200, 0x1000, 0x200, 0x200)
    struct.pack_into("<I", buf, sec_off + 36, 0x60000020)
    return bytes(buf)


def test_entropy_range():
    assert compute_shannon_entropy(b"") == 0.0
    assert compute_shannon_entropy(b"\x00" * 100) == 0.0
    e = compute_shannon_entropy(bytes(range(256)))
    assert abs(e - 8.0) < 1e-4


def test_rejects_empty_and_non_pe():
    with pytest.raises(PEExtractionError):
        extract_feature_frame(b"", "empty.exe")
    with pytest.raises(PEExtractionError):
        extract_feature_frame(b"NOT_A_PE_FILE" * 20, "fake.exe")


def test_rejects_oversized_file():
    with pytest.raises(PEExtractionError, match="limit"):
        extract_feature_frame(b"MZ" + b"\x00" * (MAX_UPLOAD_BYTES + 10), "huge.exe")


def test_rejects_pe32_plus_64bit():
    pe64 = _build_minimal_pe_bytes(magic=0x20B)
    with pytest.raises(PEExtractionError, match="PE32\\+"):
        extract_feature_frame(pe64, "app64.exe")


def test_pe32_exact_schema_parity():
    pe32 = _build_minimal_pe_bytes(magic=0x10B)
    X_pe, meta = extract_feature_frame(pe32, "sample32.exe", include_timestamp=False)
    expected_cols = get_feature_names(include_timestamp=False)
    assert list(X_pe.columns) == expected_cols
    assert meta["is_pe32"] is True
    assert meta["magic"] == 0x10B
    assert len(meta["sha256"]) == 64
    assert X_pe.isna().sum().sum() == 0
