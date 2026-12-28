# MalShield PE — Free Deployment Guide

> **Deployment Status:** All configuration files, compact artifacts, memory checks (`131.5 MB` peak RAM), and automated tests are **verified locally**. **Live cloud deployment is pending** pushing this repository to your GitHub account.

---

## 1. Pre-Flight Checklist (Verified)
- **Entry point:** `app.py` (uses relative paths only — Linux/Windows compatible)
- **Python runtime:** `runtime.txt` (`python-3.11`)
- **Dependencies:** `requirements.txt` (`streamlit>=1.49.0`, `lightgbm`, `xgboost`, `shap`, `pyarrow`, `plotly`, etc.)
- **Theme & upload config:** `.streamlit/config.toml` (`dark` theme, `headless=true`, `maxUploadSize=15`)
- **Tracked repo footprint:** `~22.3 MB` across compact artifacts (`.gitignore` excludes all multi-GB `.zip`, raw/cleaned CSVs, and full EMBER Parquet splits!)
- **Runtime RAM:** `16.8 MB` steady / `131.5 MB` peak load + SHAP init (well under Streamlit Cloud's `1 GB` limit)
- **Zero secrets required:** No API keys, credentials, or external databases needed.

---

## 2. Step 1 — Push to GitHub

```bash
cd "C:\Users\LENOVO\.gemini\antigravity\scratch\MalShield-PE"
git init
git add .
git status   # Confirm NO .zip, raw CSV, or full EMBER parquet files are staged!
git commit -m "Initial release: MalShield PE (EMBER 2018 v2 Explainable Malware Detection)"
git branch -M main
git remote add origin https://github.com/<your-username>/MalShield-PE.git
git push -u origin main
```

---

## 3. Step 2 — Deploy Free on Streamlit Community Cloud
1. Sign in at **[share.streamlit.io](https://share.streamlit.io)** with your GitHub account.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Select:
   - **Repository:** `<your-username>/MalShield-PE`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Advanced settings** → verify **Python version: `3.11`** (no secrets needed).
5. Click **Deploy!** First build typically finishes in 2–4 minutes.

---

## 4. Alternative Free Host — Hugging Face Spaces
1. Create a new Space at **[huggingface.co/spaces](https://huggingface.co/spaces)** with SDK **Streamlit** (CPU Basic free tier: `2 vCPU`, `16 GB RAM`).
2. Push this same repository to the Space remote (all files and `app.py` work directly).

---

## 5. Post-Deployment Verification Checklist
- Open the live URL and verify all 8 sidebar pages load cleanly.
- On **Malware Detection**, test selecting a sample binary and clicking **Export Triage Report (JSON)**.
- Verify **Model Performance** threshold slider updates the Confusion Matrix live.
- Verify **Concept Drift Monitoring** displays the honest no-timestamp notice and simulated label.
