"""Targeted hyperparameter tuning and OOT residual diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.config import FIGURES_DIR, MODELS_DIR, RANDOM_SEED, REPORTS_DIR, TARGET_COL
from src.data_loader import load_train_test
from src.evaluate import compute_regression_metrics, evaluate_model_cv
from src.feature_engineering import FreightFeaturePipeline
from src.utils import get_logger, set_seed
from src.validation import get_oot_holdout_split

logger = get_logger("tune")

PARAM_GRID: list[dict[str, Any]] = [
    {"max_iter": 500, "learning_rate": 0.03, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 1.0},
    {"max_iter": 500, "learning_rate": 0.03, "max_leaf_nodes": 63, "min_samples_leaf": 30, "l2_regularization": 2.0},
    {"max_iter": 600, "learning_rate": 0.03, "max_leaf_nodes": 31, "min_samples_leaf": 40, "l2_regularization": 5.0},
    {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 30, "l2_regularization": 2.0},
    {"max_iter": 500, "learning_rate": 0.04, "max_leaf_nodes": 45, "min_samples_leaf": 25, "l2_regularization": 3.0},
]


def tune_schema(df: pd.DataFrame, feature_set: str) -> dict[str, Any]:
    """Evaluate targeted HistGBR_log1p configs and return the best by CV mean RMSE."""
    best: dict[str, Any] | None = None
    best_params: dict[str, Any] | None = None

    for idx, params in enumerate(PARAM_GRID, start=1):
        res = evaluate_model_cv(
            lambda p=params: HistGradientBoostingRegressor(random_state=RANDOM_SEED, **p),
            df,
            model_name=f"HistGBR_log1p_tuned_{idx}",
            feature_set=feature_set,
            target_transform="log1p",
            params=params,
        )
        if best is None or res["cv_mean_rmse"] < best["cv_mean_rmse"]:
            best = res
            best_params = params

    assert best is not None and best_params is not None
    logger.info(
        "Best [%s]: %s | CV Mean RMSE=%.2f | OOT Fold3 RMSE=%.2f | OOT MAE=%.2f | OOT R2=%.4f",
        feature_set,
        best["model_name"],
        best["cv_mean_rmse"],
        best["oot_fold3_rmse"],
        best["oot_fold3_mae"],
        best["oot_fold3_r2"],
    )
    return {"summary": best, "params": best_params}


def run_residual_analysis(df: pd.DataFrame, best_params: dict[str, Any]) -> None:
    """Compute OOT Fold 3 slice-level error analysis and save diagnostic plots."""
    set_seed(RANDOM_SEED)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    tr_idx, va_idx = get_oot_holdout_split(df)
    df_tr, df_va = df.iloc[tr_idx].copy(), df.iloc[va_idx].copy()
    y_tr = np.log1p(df_tr[TARGET_COL].to_numpy(dtype=np.float64))
    y_va = df_va[TARGET_COL].to_numpy(dtype=np.float64)

    fe = FreightFeaturePipeline(feature_set="full")
    X_tr = fe.fit_transform(df_tr, df_tr[TARGET_COL].to_numpy(dtype=np.float64))
    X_va = fe.transform(df_va)

    model = HistGradientBoostingRegressor(random_state=RANDOM_SEED, **best_params)
    model.fit(X_tr, y_tr)
    preds = np.maximum(np.expm1(model.predict(X_va)), 1.0)

    df_va["pred"] = preds
    df_va["residual"] = df_va[TARGET_COL] - df_va["pred"]
    df_va["abs_error"] = df_va["residual"].abs()
    df_va["dist_bucket"] = pd.cut(
        df_va["distance"],
        bins=[0, 300, 800, 1500, 5000],
        labels=["0-300 mi", "300-800 mi", "800-1500 mi", "1500+ mi"],
    )

    overall = compute_regression_metrics(y_va, preds)

    # Plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=150)
    axes[0, 0].scatter(df_va["pred"], df_va[TARGET_COL], s=6, alpha=0.25, color="#064A56")
    lim = max(df_va[TARGET_COL].quantile(0.995), df_va["pred"].quantile(0.995))
    axes[0, 0].plot([0, lim], [0, lim], "r--", linewidth=1.2)
    axes[0, 0].set_title(f"OOT Actual vs Predicted (R²={overall['r2']:.4f})")
    axes[0, 0].set_xlabel("Predicted Rate ($)")
    axes[0, 0].set_ylabel("Actual Rate ($)")

    axes[0, 1].scatter(df_va["distance"], df_va["residual"], s=6, alpha=0.25, color="#1F7A8C")
    axes[0, 1].axhline(0, color="r", linestyle="--", linewidth=1.0)
    axes[0, 1].set_title("Residuals vs Distance")
    axes[0, 1].set_xlabel("Distance (mi)")
    axes[0, 1].set_ylabel("Actual - Predicted ($)")

    clipped_res = df_va["residual"].clip(df_va["residual"].quantile(0.01), df_va["residual"].quantile(0.99))
    axes[1, 0].hist(clipped_res, bins=60, color="#064A56", alpha=0.85)
    axes[1, 0].axvline(0, color="r", linestyle="--", linewidth=1.0)
    axes[1, 0].set_title("OOT Residual Distribution (1st-99th pct)")
    axes[1, 0].set_xlabel("Residual ($)")

    eq_mae = df_va.groupby("equipment")["abs_error"].mean()
    axes[1, 1].bar(eq_mae.index, eq_mae.values, color="#E07A5F")
    axes[1, 1].set_title("OOT Mean Absolute Error by Equipment")
    axes[1, 1].set_ylabel("MAE ($)")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "residual_diagnostics.png")
    plt.close(fig)

    # Slice tables
    eq_rows = []
    for eq, grp in df_va.groupby("equipment"):
        m = compute_regression_metrics(grp[TARGET_COL].to_numpy(), grp["pred"].to_numpy())
        eq_rows.append(f"| {eq} | {len(grp):,} | ${m['rmse']:.2f} | ${m['mae']:.2f} | {m['r2']:.4f} |")

    dist_rows = []
    for bkt, grp in df_va.groupby("dist_bucket", observed=False):
        m = compute_regression_metrics(grp[TARGET_COL].to_numpy(), grp["pred"].to_numpy())
        dist_rows.append(f"| {bkt} | {len(grp):,} | ${m['rmse']:.2f} | ${m['mae']:.2f} | {m['r2']:.4f} |")

    md = f"""# Phase 4 Residual & Slice Error Analysis (OOT Fold 3: Sep–Oct 2025)

## Overall OOT Performance (`full` schema, tuned `HistGBR_log1p`)
- **RMSE:** ${overall['rmse']:.2f}
- **MAE:** ${overall['mae']:.2f}
- **MedAE:** ${overall['medae']:.2f}
- **R²:** {overall['r2']:.4f}
- **MAPE:** {overall['mape']:.2f}%

## Error by Equipment
| Equipment | Count | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
{chr(10).join(eq_rows)}

## Error by Distance Bucket
| Distance Bucket | Count | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
{chr(10).join(dist_rows)}
"""
    (REPORTS_DIR / "residual_analysis.md").write_text(md, encoding="utf-8")


def main() -> None:
    df = load_train_test()
    best_full = tune_schema(df, "full")
    best_dec = tune_schema(df, "december")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "best_params.json").write_text(
        json.dumps({"full": best_full, "december": best_dec}, indent=2),
        encoding="utf-8",
    )
    run_residual_analysis(df, best_full["params"])


if __name__ == "__main__":
    main()
