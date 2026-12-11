"""Leak-free data cleaning and imputation transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data_loader import build_city_coord_lookup


class FreightPreprocessor(BaseEstimator, TransformerMixin):
    """Clean negative/missing weights, impute market_index, and fill missing city coords."""

    def __init__(self, include_market_features: bool = True) -> None:
        self.include_market_features = include_market_features

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> FreightPreprocessor:
        raw_w = pd.to_numeric(X["weight"], errors="coerce")
        abs_w = raw_w.abs()
        self.global_weight_median_: float = float(abs_w.median())
        self.eq_weight_medians_: dict[str, float] = (
            abs_w.groupby(X["equipment"]).median().dropna().to_dict()
        )

        self.city_coords_: dict[str, tuple[float, float]] = {}
        if {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"}.issubset(X.columns):
            self.city_coords_ = build_city_coord_lookup(X)
            self.fallback_lat_: float = float(X["pickup_lat"].median())
            self.fallback_lon_: float = float(X["pickup_lon"].median())
        else:
            self.fallback_lat_ = 35.6
            self.fallback_lon_ = -90.9

        if self.include_market_features and "market_index" in X.columns:
            mi = pd.to_numeric(X["market_index"], errors="coerce")
            self.market_index_median_: float = float(mi.median())
        else:
            self.market_index_median_ = 1.0

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        raw_w = pd.to_numeric(df["weight"], errors="coerce")
        df["weight_missing"] = raw_w.isna().astype(np.float64)
        df["weight_was_negative"] = (raw_w <= 0).fillna(False).astype(np.float64)

        w_abs = raw_w.abs()
        eq_fill = df["equipment"].map(self.eq_weight_medians_).fillna(self.global_weight_median_)
        df["weight_clean"] = w_abs.fillna(eq_fill).astype(np.float64)

        # Ensure coordinate columns exist (fill from train-fitted city lookup for December schema)
        if "pickup_lat" not in df.columns or df["pickup_lat"].isna().any():
            p_coords = df["pickup"].map(self.city_coords_)
            df["pickup_lat"] = [
                c[0] if isinstance(c, tuple) else self.fallback_lat_ for c in p_coords
            ]
            df["pickup_lon"] = [
                c[1] if isinstance(c, tuple) else self.fallback_lon_ for c in p_coords
            ]
        if "delivery_lat" not in df.columns or df["delivery_lat"].isna().any():
            d_coords = df["delivery"].map(self.city_coords_)
            df["delivery_lat"] = [
                c[0] if isinstance(c, tuple) else self.fallback_lat_ for c in d_coords
            ]
            df["delivery_lon"] = [
                c[1] if isinstance(c, tuple) else self.fallback_lon_ for c in d_coords
            ]

        if self.include_market_features:
            if "market_index" in df.columns:
                mi = pd.to_numeric(df["market_index"], errors="coerce")
                df["market_index_missing"] = mi.isna().astype(np.float64)
                df["market_index_clean"] = mi.fillna(self.market_index_median_).astype(np.float64)
            else:
                df["market_index_missing"] = 1.0
                df["market_index_clean"] = self.market_index_median_

        return df
