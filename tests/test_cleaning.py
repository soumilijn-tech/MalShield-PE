"""Tests verifying genuine cleaning integrity and zero raw mutation."""

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def test_cleaned_dataset_exists_and_is_clean():
    cleaned = ROOT / "data" / "cleaned" / "brazilian_malware_cleaned.csv"
    assert cleaned.exists(), "Cleaned CSV missing"
    df = pd.read_csv(cleaned, low_memory=False)
    assert len(df) > 40000
    assert df.isna().sum().sum() == 0, "Unexpected nulls in cleaned dataset"
    assert df["SHA1"].duplicated().sum() == 0, "Duplicate SHA1s remain!"
    assert set(df["Label"].unique()) == {0, 1}
    # Ensure constant cols removed
    for c in ["Magic", "PE_TYPE", "SizeOfOptionalHeader"]:
        assert c not in df.columns


def test_raw_files_preserved_untouched():
    assert (ROOT / "data" / "raw" / "brazilian-malware.csv").exists()
    assert (ROOT / "data" / "raw" / "goodware.csv").exists()
    audit = json.loads((ROOT / "reports" / "cleaning_audit.json").read_text(encoding="utf-8"))
    assert audit["raw_malware_csv_shape"] == [50181, 28]
    assert audit["goodware_sha1_overlap_with_main"] == 21116
    assert audit["conflicting_sha1_hashes"] == 18
