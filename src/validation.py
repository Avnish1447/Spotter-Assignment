"""Temporal validation splitters mirroring the Nov-Dec forecasting horizon."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATE_COL, OOT_CUTOFF_DATE


def get_oot_holdout_split(
    df: pd.DataFrame, cutoff_date: str = OOT_CUTOFF_DATE
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx) for a 2-month out-of-time holdout."""
    dates = pd.to_datetime(df[DATE_COL])
    cutoff = pd.Timestamp(cutoff_date)
    train_mask = dates < cutoff
    val_mask = dates >= cutoff
    train_idx = np.flatnonzero(train_mask.to_numpy())
    val_idx = np.flatnonzero(val_mask.to_numpy())
    assert len(train_idx) > 0 and len(val_idx) > 0, "Empty OOT split"
    assert dates.iloc[train_idx].max() < dates.iloc[val_idx].min(), "Temporal overlap detected"
    return train_idx, val_idx


def get_expanding_temporal_folds(
    df: pd.DataFrame,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 3 expanding-window 2-month validation folds across 2025."""
    dates = pd.to_datetime(df[DATE_COL])
    boundaries = [
        ("2025-05-01", "2025-07-01"),
        ("2025-07-01", "2025-09-01"),
        ("2025-09-01", "2025-11-01"),
    ]
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for train_end, val_end in boundaries:
        t_end = pd.Timestamp(train_end)
        v_end = pd.Timestamp(val_end)
        tr_idx = np.flatnonzero((dates < t_end).to_numpy())
        va_idx = np.flatnonzero(((dates >= t_end) & (dates < v_end)).to_numpy())
        assert len(tr_idx) > 0 and len(va_idx) > 0, f"Empty fold for {train_end}..{val_end}"
        assert dates.iloc[tr_idx].max() < dates.iloc[va_idx].min(), "Temporal leakage in fold"
        folds.append((tr_idx, va_idx))
    return folds
