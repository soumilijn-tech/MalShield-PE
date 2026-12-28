"""Exploratory Data Analysis (EDA) visualizations for MalShield PE.

Produces clean, high-resolution, publication-ready charts saved to reports/figures/.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import CLEANED_CSV, FIGURES_DIR, REPORTS_DIR, TARGET_COL

# Dark cybersecurity palette
BG = "#0B1120"
PANEL = "#111827"
TEXT = "#E2E8F0"
MUTED = "#94A3B8"
BENIGN_COLOR = "#22D3EE"   # cyan
MALWARE_COLOR = "#F43F5E"  # rose-red
ACCENT = "#A78BFA"         # violet
WARN = "#FBBF24"           # amber

plt.rcParams.update(
    {
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": "#334155",
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": "#1E293B",
        "grid.linewidth": 0.8,
        "font.family": "DejaVu Sans",
        "savefig.facecolor": BG,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def run_eda() -> dict:
    df = pd.read_csv(CLEANED_CSV, low_memory=False)
    audit = json.loads((REPORTS_DIR / "cleaning_audit.json").read_text(encoding="utf-8"))
    summary: dict = {}

    # 1. Class distribution: Raw vs Cleaned (reveals duplicate inflation!)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, title, counts in [
        (axes[0], "Raw Dataset (50,181 rows)", [audit["raw_class_counts"]["0"], audit["raw_class_counts"]["1"]]),
        (axes[1], "Cleaned Unique SHA1 (43,393 rows)", [audit["cleaned_class_counts"]["0"], audit["cleaned_class_counts"]["1"]]),
    ]:
        bars = ax.bar(["Benign (0)", "Malware (1)"], counts, color=[BENIGN_COLOR, MALWARE_COLOR], width=0.55)
        total = sum(counts)
        for b, v in zip(bars, counts):
            ax.text(b.get_x() + b.get_width() / 2, v + total * 0.015, f"{v:,}\n({100*v/total:.1f}%)", ha="center", va="bottom", fontsize=10, color=TEXT, fontweight="bold")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_ylabel("Number of PE Records")
        ax.set_ylim(0, total * 0.75)
        ax.grid(axis="y", alpha=0.5)
    fig.suptitle("Class Balance Before vs. After SHA1 Deduplication", fontsize=14, fontweight="bold", y=1.02)
    fig.savefig(FIGURES_DIR / "01_class_balance_before_after.png")
    plt.close(fig)

    # 2. Data cleaning funnel
    stages = [
        "Raw Rows\n(brazilian-malware.csv)",
        "After Exact\nRow Dedup",
        "After Conflict\nSHA1 Removal",
        "After SHA1\nDeduplication",
    ]
    r0 = audit["raw_malware_csv_shape"][0]
    r1 = r0 - audit["exact_duplicate_rows_removed"]
    r2 = r1 - audit["conflicting_sha1_rows_removed"]
    r3 = audit["cleaned_shape"][0]
    vals = [r0, r1, r2, r3]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.barh(stages[::-1], vals[::-1], color=["#10B981", "#38BDF8", "#818CF8", "#64748B"], height=0.55)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 400, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(0, r0 * 1.15)
    ax.set_title("Data Cleaning Funnel — Removing Genuine Duplicates & Conflicts", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Record Count")
    ax.grid(axis="x", alpha=0.5)
    fig.savefig(FIGURES_DIR / "02_cleaning_funnel.png")
    plt.close(fig)

    # 3. Entropy distribution by class
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.kdeplot(df.loc[df[TARGET_COL] == 0, "Entropy"], fill=True, color=BENIGN_COLOR, alpha=0.45, linewidth=2, label="Benign (0)", ax=ax)
    sns.kdeplot(df.loc[df[TARGET_COL] == 1, "Entropy"], fill=True, color=MALWARE_COLOR, alpha=0.45, linewidth=2, label="Malware (1)", ax=ax)
    ax.axvline(7.0, color=WARN, linestyle="--", linewidth=1.6, label="Packing threshold (Entropy = 7.0)")
    ax.set_title("Whole-File Shannon Entropy Distribution (Benign vs Malware)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Shannon Entropy (bits/byte)")
    ax.set_ylabel("Density")
    ax.legend(facecolor=PANEL, edgecolor="#334155")
    ax.grid(alpha=0.4)
    fig.savefig(FIGURES_DIR / "03_entropy_distribution.png")
    plt.close(fig)

    # 4. Key PE numeric distributions (log1p transformed for visibility of heavy tails)
    key_cols = ["Size", "SizeOfCode", "SizeOfImage", "SizeOfInitializedData", "NumberOfSections", "BaseOfData"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, c in zip(axes.ravel(), key_cols):
        vals_b = np.log1p(df.loc[df[TARGET_COL] == 0, c].clip(lower=0)) if c != "NumberOfSections" else df.loc[df[TARGET_COL] == 0, c]
        vals_m = np.log1p(df.loc[df[TARGET_COL] == 1, c].clip(lower=0)) if c != "NumberOfSections" else df.loc[df[TARGET_COL] == 1, c]
        ax.hist(vals_b, bins=35, alpha=0.55, color=BENIGN_COLOR, density=True, label="Benign")
        ax.hist(vals_m, bins=35, alpha=0.55, color=MALWARE_COLOR, density=True, label="Malware")
        xlabel = f"log1p({c})" if c != "NumberOfSections" else c
        ax.set_title(xlabel, fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.3)
        if c == "Size":
            ax.legend(facecolor=PANEL, edgecolor="#334155", fontsize=8.5)
    fig.suptitle("Key PE Header Feature Distributions (Benign vs Malware)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_pe_feature_distributions.png")
    plt.close(fig)

    # 5. Correlation heatmap of core numeric PE features + Target
    corr_cols = [
        "Entropy", "Size", "SizeOfCode", "SizeOfImage", "SizeOfInitializedData",
        "SizeOfHeaders", "NumberOfSections", "Characteristics", "DllCharacteristics",
        "ImageBase", "BaseOfCode", "BaseOfData", "FileAlignment", TARGET_COL,
    ]
    corr = df[corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
        linewidths=0.5, linecolor=BG, annot_kws={"size": 7.5}, ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Spearman Rank Correlation Heatmap (Robust to Heavy-Tailed PE Outliers)", fontsize=12.5, fontweight="bold", pad=12)
    fig.savefig(FIGURES_DIR / "05_correlation_heatmap.png")
    plt.close(fig)

    # 6. Compiler / Packer family (from Identify column — EDA only, missing = 28.3%!)
    top_fam = df["CompilerFamily"].value_counts().head(10).index
    fam_df = df[df["CompilerFamily"].isin(top_fam)]
    ct = pd.crosstab(fam_df["CompilerFamily"], fam_df[TARGET_COL], normalize="index") * 100
    ct = ct.reindex(df["CompilerFamily"].value_counts().head(10).index)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ct.plot(kind="barh", stacked=True, color=[BENIGN_COLOR, MALWARE_COLOR], ax=ax, edgecolor=BG)
    ax.set_xlabel("Percentage of Samples (%)")
    ax.set_title("Top 10 PEiD Compiler / Packer Families — Benign vs Malware Share\n(Note: 'unknown' includes 28.3% missing raw Identify values)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(["Benign (0)", "Malware (1)"], loc="lower right", facecolor=PANEL, edgecolor="#334155")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.4)
    fig.savefig(FIGURES_DIR / "06_compiler_packer_families.png")
    plt.close(fig)

    # 7. Temporal provenance check (FirstSeenDate year distribution by class)
    fsd_yr = pd.to_datetime(df["FirstSeenDate"], errors="coerce").dt.year
    yr_range = range(2005, 2020)
    b_cnt = [int(((fsd_yr == y) & (df[TARGET_COL] == 0)).sum()) for y in yr_range]
    m_cnt = [int(((fsd_yr == y) & (df[TARGET_COL] == 1)).sum()) for y in yr_range]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(yr_range))
    w = 0.4
    ax.bar(x - w / 2, b_cnt, width=w, color=BENIGN_COLOR, label="Benign (= PE compile year, 100% match!)")
    ax.bar(x + w / 2, m_cnt, width=w, color=MALWARE_COLOR, label="Malware (= Feed FirstSeenDate, real submission)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in yr_range], rotation=35)
    ax.set_ylabel("Unique PE Binaries")
    ax.set_title("CRITICAL PROVENANCE CHECK: Asymmetric `FirstSeenDate` (2005–2019)\n(Excluded from ML features to prevent temporal shortcut leakage!)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(facecolor=PANEL, edgecolor="#334155")
    ax.grid(axis="y", alpha=0.4)
    fig.savefig(FIGURES_DIR / "07_temporal_provenance_check.png")
    plt.close(fig)

    # 8. Summary stats JSON for Streamlit UI
    summary["total_cleaned"] = int(len(df))
    summary["benign_entropy_mean"] = round(float(df.loc[df[TARGET_COL] == 0, "Entropy"].mean()), 3)
    summary["malware_entropy_mean"] = round(float(df.loc[df[TARGET_COL] == 1, "Entropy"].mean()), 3)
    summary["benign_size_median_kb"] = round(float(df.loc[df[TARGET_COL] == 0, "Size"].median() / 1024.0), 1)
    summary["malware_size_median_kb"] = round(float(df.loc[df[TARGET_COL] == 1, "Size"].median() / 1024.0), 1)
    summary["high_entropy_benign_pct"] = round(float(100.0 * (df.loc[df[TARGET_COL] == 0, "Entropy"] >= 7.0).mean()), 2)
    summary["high_entropy_malware_pct"] = round(float(100.0 * (df.loc[df[TARGET_COL] == 1, "Entropy"] >= 7.0).mean()), 2)
    summary["spearman_with_target"] = {
        k: round(float(v), 4)
        for k, v in corr[TARGET_COL].drop(TARGET_COL).sort_values(key=abs, ascending=False).items()
    }
    summary["top_compiler_families"] = df["CompilerFamily"].value_counts().head(12).to_dict()
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_eda()
    print("EDA complete! Figures saved to:", FIGURES_DIR)
    print(json.dumps(s, indent=2))
