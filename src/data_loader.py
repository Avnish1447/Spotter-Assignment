"""Validated CSV loaders and train-only city coordinate lookup."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import DATE_COL, DEC_PATH, TEMPLATE_PATH, TRAIN_PATH, VAL_PATH


def _load_csv(path: Path, parse_date: bool = True) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset not found: {path}")
    df = pd.read_csv(path)
    if parse_date and DATE_COL in df.columns:
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="raise")
    return df


def load_train_test(path: Path = TRAIN_PATH) -> pd.DataFrame:
    """Load labeled development dataset (48,000 rows)."""
    return _load_csv(path, parse_date=True)


def load_validation(path: Path = VAL_PATH) -> pd.DataFrame:
    """Load final evaluation dataset (12,000 rows)."""
    return _load_csv(path, parse_date=True)


def load_december_inputs(path: Path = DEC_PATH) -> pd.DataFrame:
    """Load 31-row December 2025 fixed-lane prediction inputs."""
    return _load_csv(path, parse_date=True)


def load_template(path: Path = TEMPLATE_PATH) -> pd.DataFrame:
    """Load validation predictions template."""
    return _load_csv(path, parse_date=False)


def build_city_coord_lookup(train_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Build city -> (lat, lon) mapping strictly from training rows."""
    pickup_coords = train_df[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    delivery_coords = train_df[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    combined = pd.concat([pickup_coords, delivery_coords], ignore_index=True)
    grouped = combined.groupby("city")[["lat", "lon"]].median()
    return {city: (float(row["lat"]), float(row["lon"])) for city, row in grouped.iterrows()}
