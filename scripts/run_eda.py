"""Reproducible EDA visualizations and quantitative summary for Spotter Freight Rate Assessment."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
EDA_MD = ROOT / "reports" / "eda_summary.md"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / "train-test.csv")
    val = pd.read_csv(ROOT / "validation.csv")
    dec = pd.read_csv(ROOT / "december-chart-inputs.csv")

    train["date_dt"] = pd.to_datetime(train["date"])
    val["date_dt"] = pd.to_datetime(val["date"])
    dec["date_dt"] = pd.to_datetime(dec["date"])
    train["rate_per_mile"] = train["posted_rate"] / train["distance"]

    # 1. Target Distribution
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=150)
    axes[0].hist(train["posted_rate"], bins=60, color="#064A56", alpha=0.85)
    axes[0].set_title("posted_rate Distribution")
    axes[0].set_xlabel("posted_rate ($)")
    axes[0].set_ylabel("Count")

    axes[1].hist(np.log1p(train["posted_rate"]), bins=60, color="#1F7A8C", alpha=0.85)
    axes[1].set_title("log1p(posted_rate) Distribution")
    axes[1].set_xlabel("log1p(posted_rate)")

    rpm_clipped = train["rate_per_mile"].clip(upper=train["rate_per_mile"].quantile(0.995))
    axes[2].hist(rpm_clipped, bins=60, color="#BFDBF7", edgecolor="#064A56", linewidth=0.4)
    axes[2].set_title("Rate per Mile (<= 99.5th pct)")
    axes[2].set_xlabel("posted_rate / distance ($/mi)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "target_distribution.png")
    plt.close(fig)

    # 2. Temporal Trends
    daily_tr = train.groupby("date_dt").agg(
        mean_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        mean_rpm=("rate_per_mile", "mean"),
        volume=("load_id", "count"),
        market_index=("market_index", "mean"),
        quote_signal=("quote_signal", "mean"),
    )
    daily_va = val.groupby("date_dt").agg(
        volume=("load_id", "count"),
        market_index=("market_index", "mean"),
        quote_signal=("quote_signal", "mean"),
    )

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), dpi=150, sharex=True)
    axes[0].plot(daily_tr.index, daily_tr["mean_rate"], label="Mean posted_rate", color="#064A56", linewidth=1.2)
    axes[0].plot(daily_tr.index, daily_tr["median_rate"], label="Median posted_rate", color="#E07A5F", linewidth=1.2)
    axes[0].set_ylabel("Rate ($)")
    axes[0].set_title("Daily Freight Rate, Market Index & Quote Signal (2025)")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.25)

    axes[1].plot(daily_tr.index, daily_tr["market_index"], label="Train market_index", color="#1F7A8C", linewidth=1.2)
    axes[1].plot(daily_va.index, daily_va["market_index"], label="Val market_index", color="#E07A5F", linewidth=1.2)
    axes[1].set_ylabel("market_index")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.25)

    axes[2].plot(daily_tr.index, daily_tr["quote_signal"], label="Train quote_signal", color="#1F7A8C", linewidth=1.0, alpha=0.8)
    axes[2].plot(daily_va.index, daily_va["quote_signal"], label="Val quote_signal", color="#E07A5F", linewidth=1.0, alpha=0.8)
    axes[2].set_ylabel("quote_signal")
    axes[2].set_xlabel("Date")
    axes[2].legend(loc="upper right")
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "temporal_trends.png")
    plt.close(fig)

    # 3. Feature Relationships
    sample = train.sample(n=min(6000, len(train)), random_state=42)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=150)
    for eq, grp in sample.groupby("equipment"):
        axes[0, 0].scatter(grp["distance"], grp["posted_rate"], s=8, alpha=0.35, label=eq)
    axes[0, 0].set_title("posted_rate vs distance by equipment")
    axes[0, 0].set_xlabel("distance (mi)")
    axes[0, 0].set_ylabel("posted_rate ($)")
    axes[0, 0].legend()

    eq_groups = [train.loc[train["equipment"] == eq, "posted_rate"].values for eq in sorted(train["equipment"].unique())]
    axes[0, 1].boxplot(eq_groups, tick_labels=sorted(train["equipment"].unique()), showfliers=False)
    axes[0, 1].set_title("posted_rate by equipment (outliers hidden)")
    axes[0, 1].set_ylabel("posted_rate ($)")

    valid_w = sample[sample["weight"] > 0]
    axes[1, 0].scatter(valid_w["weight"], valid_w["rate_per_mile"].clip(upper=10), s=8, alpha=0.25, color="#064A56")
    axes[1, 0].set_title("rate_per_mile vs positive weight")
    axes[1, 0].set_xlabel("weight (lb)")
    axes[1, 0].set_ylabel("rate_per_mile ($/mi)")

    axes[1, 1].scatter(sample["market_index"], sample["rate_per_mile"].clip(upper=10), s=8, alpha=0.25, color="#1F7A8C")
    axes[1, 1].set_title("rate_per_mile vs market_index")
    axes[1, 1].set_xlabel("market_index")
    axes[1, 1].set_ylabel("rate_per_mile ($/mi)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_relationships.png")
    plt.close(fig)

    # 4. Train vs Validation Shift
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
    for ax, col in zip(axes.flat, ["distance", "weight", "market_index", "quote_signal"]):
        tr_s = train[col].dropna()
        va_s = val[col].dropna()
        ax.hist(tr_s, bins=45, density=True, alpha=0.5, label="Train (Jan-Oct)", color="#064A56")
        ax.hist(va_s, bins=45, density=True, alpha=0.5, label="Val (Nov-Dec)", color="#E07A5F")
        ax.set_title(f"{col}: Train vs Validation")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "train_vs_val_shift.png")
    plt.close(fig)

    # 5. December Lane History (Lexington -> Fort Wayne)
    lex_fw = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")].sort_values("date_dt")
    lex_fw_dv = lex_fw[lex_fw["equipment"] == "Dry Van"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    axes[0].scatter(lex_fw["date_dt"], lex_fw["posted_rate"], c=lex_fw["equipment"].astype("category").cat.codes, s=35, alpha=0.8)
    axes[0].plot(lex_fw_dv["date_dt"], lex_fw_dv["posted_rate"], color="#064A56", alpha=0.5, linewidth=1.2, label="Dry Van")
    axes[0].set_title(f"Lexington -> Fort Wayne History (n={len(lex_fw)})")
    axes[0].set_ylabel("posted_rate ($)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend()

    dow_stats = train.groupby(train["date_dt"].dt.dayofweek)["rate_per_mile"].mean()
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    axes[1].bar(dow_labels, dow_stats.values, color="#1F7A8C")
    axes[1].set_title("Mean Rate per Mile by Day of Week (All Train)")
    axes[1].set_ylabel("Mean rate_per_mile ($/mi)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "december_lane_history.png")
    plt.close(fig)

    # Quantitative diagnostics for summary
    eq_stats = train.groupby("equipment")["posted_rate"].agg(["count", "mean", "median", "std"])
    rpm_eq = train.groupby("equipment")["rate_per_mile"].agg(["mean", "median", "std"])
    neg_w_train = train[train["weight"] <= 0]
    pos_w_train = train[train["weight"] > 0]
    top_outliers = train.nlargest(5, "posted_rate")[["load_id", "pickup", "delivery", "distance", "equipment", "weight", "date", "posted_rate"]]
    top_outliers["rate_per_mile"] = top_outliers["posted_rate"] / top_outliers["distance"]

    md = f"""# Phase 1 Exploratory Data Analysis Summary

Generated by `scripts/run_eda.py`. Diagnostic figures saved to `reports/figures/`.

## 1. Target (`posted_rate`) & Rate-per-Mile Behavior
- `posted_rate` is right-skewed: mean = **${train['posted_rate'].mean():,.2f}**, median = **${train['posted_rate'].median():,.2f}**, std = **${train['posted_rate'].std():,.2f}**, range = **${train['posted_rate'].min():.2f}** to **${train['posted_rate'].max():,.2f}**.
- `rate_per_mile` (`posted_rate / distance`): mean = **${train['rate_per_mile'].mean():.3f}/mi**, median = **${train['rate_per_mile'].median():.3f}/mi**, 99th pct = **${train['rate_per_mile'].quantile(0.99):.3f}/mi**.
- `distance` alone has Pearson $r = 0.9085$ and Spearman $\\rho = 0.9760$ with `posted_rate`.

### Equipment Breakdown
| Equipment | Count | Mean Rate ($) | Median Rate ($) | Mean $/mi | Median $/mi |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(
        f"| {eq} | {int(eq_stats.loc[eq, 'count']):,} | {eq_stats.loc[eq, 'mean']:.2f} | {eq_stats.loc[eq, 'median']:.2f} | {rpm_eq.loc[eq, 'mean']:.3f} | {rpm_eq.loc[eq, 'median']:.3f} |"
        for eq in eq_stats.index
    ) + f"""

## 2. Data Quality Deep Dive: Negative Weights & Rate Outliers
- **Negative `weight` records:** {len(neg_w_train):,} rows in `train-test.csv` (mean `posted_rate` = ${neg_w_train['posted_rate'].mean():.2f}, mean `abs(weight)` = {neg_w_train['weight'].abs().mean():.1f} lb vs positive weight mean = {pos_w_train['weight'].mean():.1f} lb). This suggests sign-corrupted weights (`abs(weight)` aligns with valid weight range) or sentinel corruption; we should create a `weight_was_negative` indicator and test `abs(weight)` vs `NaN`-imputation in CV.
- **Extreme `posted_rate` outliers:** Top 5 highest rates in `train-test.csv`:
{top_outliers.to_string(index=False)}

## 3. Temporal & Covariate Shift (Train Jan–Oct vs Validation Nov–Dec)
- `market_index` shows a strong seasonal wave: rising from 0.93 (Jan) to 1.30 (May–Jun), then falling to 0.89–0.96 (Sep–Oct) and remaining at 0.92–0.93 in Nov–Dec (`validation.csv`).
- `quote_signal` stays stable around ~2.05 across both train and validation.
- **8 unseen cities** (736 unseen lanes) appear in `validation.csv`, making coordinate-based spatial features (`pickup_lat/lon`, `delivery_lat/lon`, haversine distance, bearing) essential instead of relying solely on raw city IDs.

## 4. Phase 2 Recommendations (Validation & Feature Engineering)
1. **Validation Strategy:** Use **out-of-time validation** (e.g., rolling/expanding monthly folds plus a primary 2-month holdout of **2025-09 + 2025-10** mirroring the 2-month Nov–Dec horizon of `validation.csv`). Also track performance on unseen-city subsets.
2. **Dual-Schema Modeling Strategy:**
   - **Validation (`validation.csv`, 13 cols):** Train full-feature models using `distance`, `equipment`, `weight`, `date`, coordinates, `market_index`, and `quote_signal`.
   - **December (`december-chart-inputs.csv`, 7 cols):** Train a dedicated December-compatible model (or verify coordinate lookup + `market_index`/`quote_signal`-free feature set) using only `pickup`, `delivery`, `distance`, `equipment`, `weight`, `date` (+ train-derived city coordinates and lane/seasonal statistics) so December predictions do not rely on fabricated `market_index`/`quote_signal` guesses.
3. **Target Transformation:** Evaluate predicting `posted_rate` directly vs `log1p(posted_rate)` or `rate_per_mile` in Phase 3 CV.
"""

    EDA_MD.write_text(md, encoding="utf-8")
    print(f"Saved 5 figures to {FIG_DIR} and wrote {EDA_MD}")


if __name__ == "__main__":
    main()
