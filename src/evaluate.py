"""Unified regression metrics, temporal CV evaluator, and experiment logger."""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import EXPERIMENTS_DIR, RANDOM_SEED, TARGET_COL
from src.data_loader import load_train_test
from src.feature_engineering import FreightFeaturePipeline
from src.utils import get_logger, set_seed
from src.validation import get_expanding_temporal_folds

LOG_PATH: Path = EXPERIMENTS_DIR / "experiment_log.csv"
LOG_COLUMNS: list[str] = [
    "timestamp",
    "model_name",
    "feature_set",
    "target_transform",
    "params",
    "cv_mean_rmse",
    "cv_std_rmse",
    "cv_mean_mae",
    "cv_mean_r2",
    "cv_mean_medae",
    "oot_fold3_rmse",
    "oot_fold3_mae",
    "oot_fold3_r2",
    "train_seconds",
]

logger = get_logger("evaluate")


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute core regression metrics for freight rate prediction."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.maximum(np.asarray(y_pred, dtype=np.float64), 1.0)
    mape = float(np.mean(np.abs(y_t - y_p) / np.maximum(np.abs(y_t), 1e-6)) * 100.0)
    return {
        "rmse": float(root_mean_squared_error(y_t, y_p)),
        "mae": float(mean_absolute_error(y_t, y_p)),
        "r2": float(r2_score(y_t, y_p)),
        "medae": float(median_absolute_error(y_t, y_p)),
        "mape": mape,
    }


def append_experiment_log(row: dict[str, Any], log_path: Path = LOG_PATH) -> None:
    """Append a single experiment result row to experiments/experiment_log.csv."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.is_file()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_COLUMNS})


def evaluate_model_cv(
    model_factory: Callable[[], Any],
    df: pd.DataFrame,
    model_name: str,
    feature_set: str = "full",
    target_transform: str = "none",
    params: dict[str, Any] | None = None,
    log_result: bool = True,
) -> dict[str, Any]:
    """Evaluate a model across 3 expanding temporal folds with leak-free preprocessing."""
    set_seed(RANDOM_SEED)
    folds = get_expanding_temporal_folds(df)
    fold_metrics: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        df_tr = df.iloc[tr_idx]
        df_va = df.iloc[va_idx]
        y_tr_raw = df_tr[TARGET_COL].to_numpy(dtype=np.float64)
        y_va_raw = df_va[TARGET_COL].to_numpy(dtype=np.float64)

        fe = FreightFeaturePipeline(feature_set=feature_set)
        X_tr = fe.fit_transform(df_tr, y_tr_raw)
        X_va = fe.transform(df_va)

        if target_transform == "log1p":
            y_tr = np.log1p(y_tr_raw)
        elif target_transform == "rpm":
            y_tr = y_tr_raw / np.maximum(df_tr["distance"].to_numpy(dtype=np.float64), 1.0)
        else:
            y_tr = y_tr_raw

        model = model_factory()
        model.fit(X_tr, y_tr)
        preds_raw = model.predict(X_va)

        if target_transform == "log1p":
            preds = np.expm1(preds_raw)
        elif target_transform == "rpm":
            preds = preds_raw * df_va["distance"].to_numpy(dtype=np.float64)
        else:
            preds = preds_raw

        m = compute_regression_metrics(y_va_raw, preds)
        fold_metrics.append(m)
        logger.info(
            "%s [%s | %s] Fold %d: RMSE=%.2f MAE=%.2f R2=%.4f",
            model_name,
            feature_set,
            target_transform,
            fold_idx,
            m["rmse"],
            m["mae"],
            m["r2"],
        )

    elapsed = time.perf_counter() - t0
    rmses = [m["rmse"] for m in fold_metrics]
    maes = [m["mae"] for m in fold_metrics]
    r2s = [m["r2"] for m in fold_metrics]
    medaes = [m["medae"] for m in fold_metrics]
    fold3 = fold_metrics[-1]

    summary: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": model_name,
        "feature_set": feature_set,
        "target_transform": target_transform,
        "params": json.dumps(params or {}, sort_keys=True),
        "cv_mean_rmse": round(float(np.mean(rmses)), 4),
        "cv_std_rmse": round(float(np.std(rmses)), 4),
        "cv_mean_mae": round(float(np.mean(maes)), 4),
        "cv_mean_r2": round(float(np.mean(r2s)), 5),
        "cv_mean_medae": round(float(np.mean(medaes)), 4),
        "oot_fold3_rmse": round(fold3["rmse"], 4),
        "oot_fold3_mae": round(fold3["mae"], 4),
        "oot_fold3_r2": round(fold3["r2"], 5),
        "train_seconds": round(elapsed, 2),
    }
    if log_result:
        append_experiment_log(summary)
    return summary


def run_baselines() -> None:
    df = load_train_test()
    for fs in ("full", "december"):
        evaluate_model_cv(
            lambda: DummyRegressor(strategy="median"),
            df,
            model_name="DummyMedian",
            feature_set=fs,
            target_transform="none",
        )
        evaluate_model_cv(
            lambda: Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0, random_state=RANDOM_SEED))]),
            df,
            model_name="Ridge",
            feature_set=fs,
            target_transform="none",
            params={"alpha": 10.0},
        )


if __name__ == "__main__":
    run_baselines()
