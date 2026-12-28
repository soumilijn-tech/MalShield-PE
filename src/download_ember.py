"""Stream-download and verify Kaggle dhoogla/ember-2018-v2-features without modifying originals."""

import ctypes
import hashlib
import pathlib
import sys
import time
import urllib.request
import zipfile

ROOT = pathlib.Path(r"C:\Users\LENOVO\.gemini\antigravity\scratch\MalShield-PE")
RAW_DIR = ROOT / "data" / "raw"
RAW_ZIP = ROOT / "MalShield_EMBER_Raw_Dataset.zip"
URL = "https://www.kaggle.com/api/v1/datasets/download/dhoogla/ember-2018-v2-features"
EXPECTED_FILES = {
    "train_ember_2018_v2_features.parquet": 2093682367,
    "test_ember_2018_v2_features.parquet": 564867763,
}


def print_ram():
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    print(f"RAM: total={m.ullTotalPhys/1024**3:.2f} GB, avail={m.ullAvailPhys/1024**3:.2f} GB", flush=True)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print_ram()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"Downloading {URL} -> {RAW_ZIP} ...", flush=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    downloaded = 0
    last_report = 0
    chunk_size = 8 * 1024 * 1024
    with urllib.request.urlopen(req, timeout=180) as r, RAW_ZIP.open("wb") as out:
        total = int(r.headers.get("Content-Length") or 0)
        print(f"Content-Length: {total:,} bytes ({total/1024**3:.2f} GB)", flush=True)
        while True:
            buf = r.read(chunk_size)
            if not buf:
                break
            out.write(buf)
            downloaded += len(buf)
            if downloaded - last_report >= 250 * 1024 * 1024 or downloaded == total:
                elapsed = time.time() - t0
                mbps = (downloaded / 1024**2) / max(elapsed, 0.001)
                pct = 100.0 * downloaded / total if total else 0.0
                print(f"  {downloaded/1024**2:7.1f} / {total/1024**2:.1f} MB ({pct:5.1f}%) | {mbps:.1f} MB/s", flush=True)
                last_report = downloaded

    if total and downloaded != total:
        raise RuntimeError(f"Incomplete download: {downloaded} != {total}")

    print(f"Download finished in {time.time()-t0:.1f}s. Verifying ZIP...", flush=True)
    with zipfile.ZipFile(RAW_ZIP, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt ZIP entry: {bad}")
        infos = [(i.filename, i.file_size) for i in zf.infolist()]
        print("ZIP entries:", infos, flush=True)
        zf.extractall(RAW_DIR)

    for name, exp_size in EXPECTED_FILES.items():
        p = RAW_DIR / name
        if not p.exists():
            raise FileNotFoundError(f"Missing extracted file: {p}")
        actual = p.stat().st_size
        if actual != exp_size:
            raise RuntimeError(f"Size mismatch for {name}: {actual} != {exp_size}")
        print(f"VERIFIED {name}: {actual:,} bytes (exact match with Kaggle API)", flush=True)
        print(f"  SHA-256: {sha256_file(p)}", flush=True)

    print("ALL EMBER RAW FILES DOWNLOADED & VERIFIED!", flush=True)


if __name__ == "__main__":
    main()
