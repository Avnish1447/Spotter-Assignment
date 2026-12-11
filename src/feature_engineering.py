"""Dual-schema, leak-free feature engineering pipeline for freight rate prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import DATE_COL, EQUIPMENT_LEVELS
from src.preprocessing import FreightPreprocessor
from src.utils import bearing_sin_cos, haversine_miles


def _fit_smoothed_group_mean(
    keys: pd.Series, values: pd.Series, prior: float, smoothing_m: float
) -> dict[str, float]:
    stats = values.groupby(keys).agg(["count", "sum"])
    smoothed = (stats["sum"] + smoothing_m * prior) / (stats["count"] + smoothing_m)
    return smoothed.to_dict()


class FreightFeaturePipeline(BaseEstimator, TransformerMixin):
    """Leak-free feature pipeline supporting 'full' (13-col) and 'december' (7-col) schemas."""

    def __init__(self, feature_set: str = "full", smoothing_m: float = 20.0) -> None:
        if feature_set not in ("full", "december"):
            raise ValueError(f"Unsupported feature_set: {feature_set}")
        self.feature_set = feature_set
        self.smoothing_m = smoothing_m

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> FreightFeaturePipeline:
        include_market = self.feature_set == "full"
        self.preprocessor_ = FreightPreprocessor(include_market_features=include_market).fit(X, y)

        y_arr = np.asarray(y, dtype=np.float64)
        dist = pd.to_numeric(X["distance"], errors="coerce").to_numpy(dtype=np.float64)
        rpm = pd.Series(y_arr / np.maximum(dist, 1.0), index=X.index)

        self.global_rpm_mean_: float = float(rpm.mean())
        self.eq_rpm_map_: dict[str, float] = _fit_smoothed_group_mean(
            X["equipment"], rpm, self.global_rpm_mean_, smoothing_m=5.0
        )
        self.pickup_rpm_map_: dict[str, float] = _fit_smoothed_group_mean(
            X["pickup"], rpm, self.global_rpm_mean_, self.smoothing_m
        )
        self.delivery_rpm_map_: dict[str, float] = _fit_smoothed_group_mean(
            X["delivery"], rpm, self.global_rpm_mean_, self.smoothing_m
        )
        lanes = X["pickup"].astype(str) + "__" + X["delivery"].astype(str)
        self.lane_rpm_map_: dict[str, float] = _fit_smoothed_group_mean(
            lanes, rpm, self.global_rpm_mean_, self.smoothing_m
        )

        self.pickup_freq_map_: dict[str, float] = X["pickup"].value_counts().to_dict()
        self.delivery_freq_map_: dict[str, float] = X["delivery"].value_counts().to_dict()
        self.lane_freq_map_: dict[str, float] = lanes.value_counts().to_dict()

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self.preprocessor_.transform(X)
        dates = pd.to_datetime(df[DATE_COL])

        out = pd.DataFrame(index=df.index)

        # Load & distance features
        dist = pd.to_numeric(df["distance"], errors="coerce").to_numpy(dtype=np.float64)
        weight = df["weight_clean"].to_numpy(dtype=np.float64)
        out["distance"] = dist
        out["log_distance"] = np.log1p(np.maximum(dist, 0.0))
        out["sqrt_distance"] = np.sqrt(np.maximum(dist, 0.0))
        out["weight_clean"] = weight
        out["weight_missing"] = df["weight_missing"].to_numpy(dtype=np.float64)
        out["weight_was_negative"] = df["weight_was_negative"].to_numpy(dtype=np.float64)
        out["weight_per_mile"] = weight / (dist + 1.0)
        out["is_heavy_load"] = (weight >= 40_000.0).astype(np.float64)

        # Temporal features
        month = dates.dt.month.to_numpy(dtype=np.float64)
        dow = dates.dt.dayofweek.to_numpy(dtype=np.float64)
        doy = dates.dt.dayofyear.to_numpy(dtype=np.float64)
        out["month"] = month
        out["day_of_week"] = dow
        out["day_of_year"] = doy
        out["is_weekend"] = (dow >= 5).astype(np.float64)
        out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
        out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
        out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

        # Spatial features
        plat = df["pickup_lat"].to_numpy(dtype=np.float64)
        plon = df["pickup_lon"].to_numpy(dtype=np.float64)
        dlat = df["delivery_lat"].to_numpy(dtype=np.float64)
        dlon = df["delivery_lon"].to_numpy(dtype=np.float64)
        hav = haversine_miles(plat, plon, dlat, dlon)
        b_sin, b_cos = bearing_sin_cos(plat, plon, dlat, dlon)

        out["pickup_lat"] = plat
        out["pickup_lon"] = plon
        out["delivery_lat"] = dlat
        out["delivery_lon"] = dlon
        out["haversine_miles"] = hav
        out["circuity_ratio"] = dist / np.maximum(hav, 1.0)
        out["delta_lat"] = dlat - plat
        out["delta_lon"] = dlon - plon
        out["abs_delta_lat"] = np.abs(dlat - plat)
        out["abs_delta_lon"] = np.abs(dlon - plon)
        out["bearing_sin"] = b_sin
        out["bearing_cos"] = b_cos

        # Equipment one-hot
        for eq in EQUIPMENT_LEVELS:
            col_name = f"eq_{eq.replace(' ', '_')}"
            out[col_name] = (df["equipment"] == eq).astype(np.float64).to_numpy()

        # Train-fitted smoothed historical RPM & frequencies (fallback to prior for unseen)
        lanes = df["pickup"].astype(str) + "__" + df["delivery"].astype(str)
        out["eq_rpm_enc"] = df["equipment"].map(self.eq_rpm_map_).fillna(self.global_rpm_mean_).to_numpy(dtype=np.float64)
        out["pickup_rpm_enc"] = df["pickup"].map(self.pickup_rpm_map_).fillna(self.global_rpm_mean_).to_numpy(dtype=np.float64)
        out["delivery_rpm_enc"] = df["delivery"].map(self.delivery_rpm_map_).fillna(self.global_rpm_mean_).to_numpy(dtype=np.float64)
        out["lane_rpm_enc"] = lanes.map(self.lane_rpm_map_).fillna(self.global_rpm_mean_).to_numpy(dtype=np.float64)
        out["expected_rate_prior"] = dist * out["lane_rpm_enc"]

        out["pickup_freq"] = np.log1p(df["pickup"].map(self.pickup_freq_map_).fillna(0.0).to_numpy(dtype=np.float64))
        out["delivery_freq"] = np.log1p(df["delivery"].map(self.delivery_freq_map_).fillna(0.0).to_numpy(dtype=np.float64))
        out["lane_freq"] = np.log1p(lanes.map(self.lane_freq_map_).fillna(0.0).to_numpy(dtype=np.float64))

        # Full-schema market & quote signals
        if self.feature_set == "full":
            mi = df["market_index_clean"].to_numpy(dtype=np.float64)
            qs = pd.to_numeric(df["quote_signal"], errors="coerce").to_numpy(dtype=np.float64)
            out["market_index"] = mi
            out["market_index_missing"] = df["market_index_missing"].to_numpy(dtype=np.float64)
            out["quote_signal"] = qs
            out["market_x_distance"] = mi * dist
            out["quote_x_distance"] = qs * dist
            out["market_x_quote"] = mi * qs

        if out.isna().any().any():
            raise ValueError("NaN values detected in engineered feature matrix")
        return out
