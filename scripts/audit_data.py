"""Reproducible data quality, schema, overlap, and leakage audit for Spotter Freight Rate Assessment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_MD = ROOT / "reports" / "data_audit.md"


def format_missing(df: pd.DataFrame) -> str:
    lines = ["| Column | Dtype | Non-Null | Missing | Missing % | Unique |", "|---|---|---:|---:|---:|---:|"]
    n = len(df)
    for col in df.columns:
        miss = int(df[col].isna().sum())
        pct = 100.0 * miss / n if n else 0.0
        uniq = int(df[col].nunique(dropna=True))
        lines.append(f"| `{col}` | `{df[col].dtype}` | {n - miss:,} | {miss:,} | {pct:.2f}% | {uniq:,} |")
    return "\n".join(lines)


def format_numeric_summary(df: pd.DataFrame, cols: list[str]) -> str:
    lines = [
        "| Column | Count | Mean | Std | Min | P01 | Median | P99 | Max | <=0 Count |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for col in cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        non_pos = int((s <= 0).sum())
        lines.append(
            f"| `{col}` | {len(s):,} | {s.mean():.4f} | {s.std():.4f} | {s.min():.4f} | "
            f"{s.quantile(0.01):.4f} | {s.median():.4f} | {s.quantile(0.99):.4f} | {s.max():.4f} | {non_pos:,} |"
        )
    return "\n".join(lines)


def main() -> None:
    OUTPUT_MD.parent.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(ROOT / "train-test.csv")
    val = pd.read_csv(ROOT / "validation.csv")
    dec = pd.read_csv(ROOT / "december-chart-inputs.csv")
    tmpl = pd.read_csv(ROOT / "validation-predictions-template.csv")

    for df in (train, val, dec):
        df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")

    # Duplicate checks
    train_exact_dup = int(train.drop(columns=["date_dt"]).duplicated().sum())
    train_id_dup = int(train["load_id"].duplicated().sum())
    sig_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date"]
    train_sig_dup = int(train.duplicated(subset=sig_cols).sum())
    val_exact_dup = int(val.drop(columns=["date_dt"]).duplicated().sum())
    val_id_dup = int(val["load_id"].duplicated().sum())
    val_sig_dup = int(val.duplicated(subset=sig_cols).sum())

    # Cross-set overlap on load_id and signature
    id_overlap = len(set(train["load_id"]) & set(val["load_id"]))
    tmpl_match = set(val["load_id"]) == set(tmpl["load_id"]) and list(val["load_id"]) == list(tmpl["load_id"])

    # Monthly counts
    train_months = train["date_dt"].dt.to_period("M").value_counts().sort_index()
    val_months = val["date_dt"].dt.to_period("M").value_counts().sort_index()

    # Category overlap
    cat_lines = ["| Feature | Train Unique | Val Unique | Unseen in Val | Dec Values | Unseen in Dec |", "|---|---:|---:|---:|---:|---:|"]
    for col in ["pickup", "delivery", "equipment"]:
        tr_set = set(train[col].dropna().unique())
        va_set = set(val[col].dropna().unique())
        de_set = set(dec[col].dropna().unique())
        cat_lines.append(
            f"| `{col}` | {len(tr_set):,} | {len(va_set):,} | {len(va_set - tr_set):,} | {len(de_set):,} | {len(de_set - tr_set):,} |"
        )

    train_lanes = set(zip(train["pickup"], train["delivery"]))
    val_lanes = set(zip(val["pickup"], val["delivery"]))
    dec_lanes = set(zip(dec["pickup"], dec["delivery"]))
    cat_lines.append(
        f"| `(pickup, delivery)` lane | {len(train_lanes):,} | {len(val_lanes):,} | {len(val_lanes - train_lanes):,} | {len(dec_lanes):,} | {len(dec_lanes - train_lanes):,} |"
    )

    # Lexington -> Fort Wayne history
    lex_fw_train = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")]
    lex_fw_val = val[(val["pickup"] == "Lexington") & (val["delivery"] == "Fort Wayne")]
    lex_pickups = train[train["pickup"] == "Lexington"][["pickup_lat", "pickup_lon"]].drop_duplicates()
    fw_deliveries = train[train["delivery"] == "Fort Wayne"][["delivery_lat", "delivery_lon"]].drop_duplicates()

    # Correlations & rate per mile
    train_num = train.copy()
    train_num["rate_per_mile"] = train_num["posted_rate"] / train_num["distance"]
    corr_cols = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "weight", "market_index", "quote_signal", "posted_rate", "rate_per_mile"]
    pearson_rate = train_num[corr_cols].corr(method="pearson")["posted_rate"].drop("posted_rate")
    spearman_rate = train_num[corr_cols].corr(method="spearman")["posted_rate"].drop("posted_rate")
    pearson_rpm = train_num[corr_cols].corr(method="pearson")["rate_per_mile"].drop("rate_per_mile")

    corr_lines = ["| Feature | Pearson(posted_rate) | Spearman(posted_rate) | Pearson(rate_per_mile) |", "|---|---:|---:|---:|"]
    for c in pearson_rate.index:
        if c == "rate_per_mile":
            continue
        corr_lines.append(f"| `{c}` | {pearson_rate[c]:.4f} | {spearman_rate[c]:.4f} | {pearson_rpm[c]:.4f} |")

    # Check quote_signal and market_index distribution across train vs val
    qs_train_desc = train["quote_signal"].describe()
    qs_val_desc = val["quote_signal"].describe()
    mi_train_desc = train["market_index"].describe()
    mi_val_desc = val["market_index"].describe()

    # Build report
    md = f"""# Phase 1 Data Quality, Schema & Leakage Audit

Generated by `scripts/audit_data.py` on `{ROOT}`.

## 1. File Inventory & Schema Reconciliation

| File | Rows | Columns | Date Range |
|---|---:|---:|---|
| `train-test.csv` | {len(train):,} | {len(train.columns) - 1} | {train['date_dt'].min().date()} to {train['date_dt'].max().date()} |
| `validation.csv` | {len(val):,} | {len(val.columns) - 1} | {val['date_dt'].min().date()} to {val['date_dt'].max().date()} |
| `december-chart-inputs.csv` | {len(dec):,} | {len(dec.columns) - 1} | {dec['date_dt'].min().date()} to {dec['date_dt'].max().date()} |
| `validation-predictions-template.csv` | {len(tmpl):,} | {len(tmpl.columns)} | N/A |

**Critical Schema Findings:**
1. All CSV files reside in the repository root with hyphenated filenames (unlike `data/` underscore paths referenced in `readme.md` and `prd.md`).
2. `validation-predictions-template.csv` `load_id` order and set match `validation.csv` identically: `{tmpl_match}`.
3. `december-chart-inputs.csv` has **7 columns** (`pickup, delivery, distance, equipment, weight, date, predicted_rate`) and **omits 6 columns** present in `train-test.csv` and `validation.csv`: `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `market_index`, `quote_signal`.

## 2. Missing Values & Data Types

### `train-test.csv`
{format_missing(train.drop(columns=['date_dt']))}

### `validation.csv`
{format_missing(val.drop(columns=['date_dt']))}

### `december-chart-inputs.csv`
{format_missing(dec.drop(columns=['date_dt']))}

## 3. Duplicate & Identifier Audit

- `train-test.csv`: exact row duplicates = **{train_exact_dup:,}**, duplicate `load_id` = **{train_id_dup:,}**, duplicate feature signatures `(pickup, delivery, distance, equipment, weight, date)` = **{train_sig_dup:,}**.
- `validation.csv`: exact row duplicates = **{val_exact_dup:,}**, duplicate `load_id` = **{val_id_dup:,}**, duplicate feature signatures = **{val_sig_dup:,}**.
- `load_id` overlap between `train-test.csv` and `validation.csv`: **{id_overlap:,}**.

## 4. Temporal Coverage (Monthly Row Counts)

### `train-test.csv`
| Month | Rows | Mean `posted_rate` | Mean `market_index` | Mean `quote_signal` |
|---|---:|---:|---:|---:|
""" + "\n".join(
        f"| {m} | {cnt:,} | {train[train['date_dt'].dt.to_period('M') == m]['posted_rate'].mean():.2f} | "
        f"{train[train['date_dt'].dt.to_period('M') == m]['market_index'].mean():.4f} | "
        f"{train[train['date_dt'].dt.to_period('M') == m]['quote_signal'].mean():.4f} |"
        for m, cnt in train_months.items()
    ) + f"""

### `validation.csv`
| Month | Rows | Mean `market_index` | Mean `quote_signal` |
|---|---:|---:|---:|
""" + "\n".join(
        f"| {m} | {cnt:,} | {val[val['date_dt'].dt.to_period('M') == m]['market_index'].mean():.4f} | "
        f"{val[val['date_dt'].dt.to_period('M') == m]['quote_signal'].mean():.4f} |"
        for m, cnt in val_months.items()
    ) + f"""

## 5. Numerical Distributions

### `train-test.csv`
{format_numeric_summary(train, ['pickup_lat', 'pickup_lon', 'delivery_lat', 'delivery_lon', 'distance', 'weight', 'market_index', 'quote_signal', 'posted_rate'])}

### `validation.csv`
{format_numeric_summary(val, ['pickup_lat', 'pickup_lon', 'delivery_lat', 'delivery_lon', 'distance', 'weight', 'market_index', 'quote_signal'])}

## 6. Categorical & Lane Overlap

{chr(10).join(cat_lines)}

- Historical `Lexington -> Fort Wayne` rows in `train-test.csv`: **{len(lex_fw_train):,}** (Dry Van rows: **{int((lex_fw_train['equipment'] == 'Dry Van').sum()):,}**)
- `Lexington -> Fort Wayne` rows in `validation.csv`: **{len(lex_fw_val):,}**
- Unique `(pickup_lat, pickup_lon)` for `Lexington` in train: **{len(lex_pickups):,}**
- Unique `(delivery_lat, delivery_lon)` for `Fort Wayne` in train: **{len(fw_deliveries):,}**

## 7. Correlations & `quote_signal` / `market_index` Leakage Audit

{chr(10).join(corr_lines)}

- `quote_signal` in `train-test.csv`: mean={qs_train_desc['mean']:.4f}, std={qs_train_desc['std']:.4f}, min={qs_train_desc['min']:.4f}, max={qs_train_desc['max']:.4f}
- `quote_signal` in `validation.csv`: mean={qs_val_desc['mean']:.4f}, std={qs_val_desc['std']:.4f}, min={qs_val_desc['min']:.4f}, max={qs_val_desc['max']:.4f}
- `market_index` in `train-test.csv`: mean={mi_train_desc['mean']:.4f}, std={mi_train_desc['std']:.4f}, min={mi_train_desc['min']:.4f}, max={mi_train_desc['max']:.4f}
- `market_index` in `validation.csv`: mean={mi_val_desc['mean']:.4f}, std={mi_val_desc['std']:.4f}, min={mi_val_desc['min']:.4f}, max={mi_val_desc['max']:.4f}

**Interpretation:**
- `quote_signal` is present in both `train-test.csv` and `validation.csv` with virtually identical scale/distribution, so it IS available at prediction time for `validation.csv`. However, its correlation with `rate_per_mile` vs `posted_rate` must be inspected carefully in EDA, and it is **absent** in `december-chart-inputs.csv`.
- Therefore, our modeling architecture must explicitly evaluate whether we need: (a) a full-feature model for `validation.csv` (using `market_index`, `quote_signal`, lat/lon), AND (b) a December-compatible model (using only `pickup, delivery, distance, equipment, weight, date` + historical lane/geo/seasonal statistics from `train-test.csv`, without `quote_signal` or `market_index`).
"""

    OUTPUT_MD.write_text(md, encoding="utf-8")
    print(f"Wrote {OUTPUT_MD}")
    print(f"Train rows: {len(train):,} ({train['date_dt'].min().date()}..{train['date_dt'].max().date()})")
    print(f"Val rows:   {len(val):,} ({val['date_dt'].min().date()}..{val['date_dt'].max().date()})")
    print(f"Dec rows:   {len(dec):,} ({dec['date_dt'].min().date()}..{dec['date_dt'].max().date()})")
    print(f"Train missing total: {int(train.drop(columns=['date_dt']).isna().sum().sum())}, Val missing total: {int(val.drop(columns=['date_dt']).isna().sum().sum())}")


if __name__ == "__main__":
    main()
