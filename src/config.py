"""Shared configuration and constants for MalShield PE."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CLEANED_DIR = DATA_DIR / "cleaned"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_MALWARE_CSV = RAW_DIR / "brazilian-malware.csv"
RAW_GOODWARE_CSV = RAW_DIR / "goodware.csv"
CLEANED_CSV = CLEANED_DIR / "brazilian_malware_cleaned.csv"

RANDOM_STATE = 42
TARGET_COL = "Label"

# Safe upload limits for static PE analysis
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_EXTENSIONS = {".exe", ".dll", ".sys", ".scr"}

# Zero-variance / redundant PE32 constant columns verified during raw inspection
CONSTANT_COLS = ["Magic", "PE_TYPE", "SizeOfOptionalHeader"]

# Exact numerical PE header fields extractable directly via Python `pefile`
# (Note: TimeDateStamp is kept separately for ablation / flagged as spoofable;
#  FirstSeenDate is NEVER used as a model feature to prevent temporal leakage!)
NUMERIC_PE_BASE_COLS = [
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

# Columns excluded from training because of leakage, identifiers, or lack of live pefile parity
LEAKAGE_OR_ID_COLS = ["SHA1", "FirstSeenDate", "Label", "Identify"]

# Curated suspicious Win32 API symbols (lowercase) commonly abused for injection,
# evasion, persistence, keylogging, downloading, or dynamic resolution
SUSPICIOUS_APIS = {
    "virtualalloc",
    "virtualallocex",
    "virtualprotect",
    "virtualprotectex",
    "writeprocessmemory",
    "readprocessmemory",
    "createremotethread",
    "ntcreatethreadex",
    "openprocess",
    "loadlibrarya",
    "loadlibraryw",
    "loadlibraryexa",
    "loadlibraryexw",
    "getprocaddress",
    "urldownloadtofilea",
    "urldownloadtofilew",
    "internetopena",
    "internetopenw",
    "internetopenurla",
    "internetopenurlw",
    "internetreadfile",
    "httpsendrequesta",
    "httpsendrequestw",
    "winexec",
    "shellexecutea",
    "shellexecutew",
    "createprocessa",
    "createprocessw",
    "regsetvaluea",
    "regsetvaluew",
    "regsetvalueexa",
    "regsetvalueexw",
    "regcreatekeya",
    "regcreatekeyexa",
    "setwindowshookexa",
    "setwindowshookexw",
    "getasynckeystate",
    "isdebuggerpresent",
    "checkremotedebuggerpresent",
    "cryptencrypt",
    "cryptdecrypt",
    "findresourcea",
    "loadresource",
    "lockresource",
    "queueuserapc",
    "setthreadcontext",
    "getthreadcontext",
    "resumethread",
    "adjusttokenprivileges",
    "lookuppprivilegevaluea",
    "lookupprivilegevaluea",
    "lookupprivilegevaluew",
    "wsastartup",
    "socket",
    "connect",
}

# Dataset citation & provenance metadata
DATASET_INFO = {
    "kaggle_ref": "arbazkhan971/malware-goodware-dataset",
    "kaggle_url": "https://www.kaggle.com/datasets/arbazkhan971/malware-goodware-dataset",
    "original_source": "Brazilian Malware Dataset (Ceschin et al., IEEE Security & Privacy 2018)",
    "original_url": "https://github.com/fabriciojoc/brazilian-malware-dataset",
    "license_note": "Kaggle lists 'Unknown'; upstream academic dataset released for research & education with citation.",
    "pe_architecture_scope": "Predominantly 32-bit Windows PE32 (IMAGE_FILE_MACHINE_I386 = 332). Not trained on x86-64 PE32+ binaries.",
}

for d in (CLEANED_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)
