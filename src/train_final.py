"""Retrain final selected models on full 48,000-row train-test.csv and persist artifacts."""

from __future__ import annotations

import json
import time
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from src.config import DATE_COL, MODELS_DIR, RANDOM_SEED, TARGET_COL
from src.data_loader import load_train_test
from src.feature_engineering import FreightFeaturePipeline
from src.utils import get_logger, set_seed

logger = get_logger("train_final")


def fit_and_save(
    df: Any,
    feature_set: str,
    params: dict[str, Any],
    artifact_name: str,
) -> dict[str, Any]:
    """Fit feature pipeline + HistGBR_log1p on full labeled dataset and save bundle."""
    y_raw = df[TARGET_COL].to_numpy(dtype=np.float64)
    y_log = np.log1p(y_raw)

    fe = FreightFeaturePipeline(feature_set=feature_set)
    X_full = fe.fit_transform(df, y_raw)

    model = HistGradientBoostingRegressor(random_state=RANDOM_SEED, **params)
    t0 = time.perf_counter()
    model.fit(X_full, y_log)
    elapsed = time.perf_counter() - t0

    bundle = {
        "feature_pipeline": fe,
        "model": model,
        "feature_set": feature_set,
        "target_transform": "log1p",
        "feature_names": list(X_full.columns),
        "params": params,
    }
    out_path = MODELS_DIR / artifact_name
    joblib.dump(bundle, out_path)
    logger.info(
        "Saved %s (%d rows, %d features, %.2fs)",
        out_path,
        len(X_full),
        X_full.shape[1],
        elapsed,
    )
    return {
        "artifact": str(out_path.name),
        "n_rows": int(len(X_full)),
        "n_features": int(X_full.shape[1]),
        "train_seconds": round(elapsed, 2),
        "params": params,
    }


def main() -> None:
    set_seed(RANDOM_SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_train_test()

    best_path = MODELS_DIR / "best_params.json"
    if best_path.is_file():
        best_cfg = json.loads(best_path.read_text(encoding="utf-8"))
        full_params = best_cfg["full"]["params"]
        dec_params = best_cfg["december"]["params"]
        cv_summary = {
            "full": best_cfg["full"]["summary"],
            "december": best_cfg["december"]["summary"],
        }
    else:
        default_params = {
            "max_iter": 600,
            "learning_rate": 0.03,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 40,
            "l2_regularization": 5.0,
        }
        full_params = default_params
        dec_params = default_params
        cv_summary = {}

    full_info = fit_and_save(df, "full", full_params, "model_full.joblib")
    dec_info = fit_and_save(df, "december", dec_params, "model_december.joblib")

    metadata = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "random_seed": RANDOM_SEED,
        "train_date_min": str(df[DATE_COL].min().date()),
        "train_date_max": str(df[DATE_COL].max().date()),
        "models": {"full": full_info, "december": dec_info},
        "cv_summary": cv_summary,
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    logger.info("Wrote models/model_metadata.json")


if __name__ == "__main__":
    main()
