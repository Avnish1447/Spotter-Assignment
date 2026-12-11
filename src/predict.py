"""Generate final validation and December predictions from serialized model bundles."""

from __future__ import annotations

import shutil
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DEC_BACKUP_PATH,
    DEC_PATH,
    ID_COL,
    MODELS_DIR,
    OUTPUT_PRED_PATH,
)
from src.data_loader import load_december_inputs, load_template, load_validation
from src.utils import get_logger

logger = get_logger("predict")


def _predict_bundle(bundle_path: Any, df: pd.DataFrame) -> np.ndarray:
    bundle = joblib.load(bundle_path)
    fe = bundle["feature_pipeline"]
    model = bundle["model"]
    X = fe.transform(df)
    raw = model.predict(X)
    if bundle.get("target_transform") == "log1p":
        preds = np.expm1(raw)
    else:
        preds = raw
    preds = np.round(np.maximum(preds, 1.0), 2)
    if not np.isfinite(preds).all() or (preds <= 0).any():
        raise ValueError("Non-finite or non-positive predictions generated")
    return preds


def generate_validation_predictions() -> None:
    val_df = load_validation()
    tmpl_df = load_template()

    preds = _predict_bundle(MODELS_DIR / "model_full.joblib", val_df)
    pred_map = dict(zip(val_df[ID_COL].astype(str), preds))

    out = tmpl_df[[ID_COL]].copy()
    out["predicted_rate"] = out[ID_COL].astype(str).map(pred_map)
    if out["predicted_rate"].isna().any():
        raise ValueError("Missing load_id match while populating validation_predictions.csv")

    out.to_csv(OUTPUT_PRED_PATH, index=False)
    logger.info(
        "Wrote %s (%d rows) | min=$%.2f median=$%.2f mean=$%.2f max=$%.2f",
        OUTPUT_PRED_PATH,
        len(out),
        out["predicted_rate"].min(),
        out["predicted_rate"].median(),
        out["predicted_rate"].mean(),
        out["predicted_rate"].max(),
    )


def generate_december_predictions() -> None:
    if not DEC_BACKUP_PATH.is_file():
        shutil.copy2(DEC_PATH, DEC_BACKUP_PATH)
        logger.info("Saved untouched backup to %s", DEC_BACKUP_PATH)

    dec_raw = pd.read_csv(DEC_BACKUP_PATH)
    dec_df = load_december_inputs(DEC_BACKUP_PATH)
    preds = _predict_bundle(MODELS_DIR / "model_december.joblib", dec_df)

    dec_out = dec_raw.copy()
    dec_out["predicted_rate"] = preds
    dec_out.to_csv(DEC_PATH, index=False)
    logger.info(
        "Updated %s (%d rows) | min=$%.2f median=$%.2f mean=$%.2f max=$%.2f",
        DEC_PATH,
        len(dec_out),
        dec_out["predicted_rate"].min(),
        dec_out["predicted_rate"].median(),
        dec_out["predicted_rate"].mean(),
        dec_out["predicted_rate"].max(),
    )


def main() -> None:
    generate_validation_predictions()
    generate_december_predictions()


if __name__ == "__main__":
    main()
