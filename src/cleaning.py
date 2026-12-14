"""Leakage-safe, scikit-learn-compatible data cleaning transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.config import DATE_COL, TARGET_COL

EARTH_RADIUS_MILES = 3958.7613
WEIGHT_CAP_LB = 47_500.0
DISTANCE_MIN_MILES = 1.0
DISTANCE_RATIO_LOW = 0.90
DISTANCE_RATIO_HIGH = 2.50
DISTANCE_ANOMALY_THRESHOLD = 2.0


def haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute great-circle distance in miles between lat/lon pairs."""
    lat1_rad = np.radians(np.asarray(lat1, dtype=float))
    lon1_rad = np.radians(np.asarray(lon1, dtype=float))
    lat2_rad = np.radians(np.asarray(lat2, dtype=float))
    lon2_rad = np.radians(np.asarray(lon2, dtype=float))

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return EARTH_RADIUS_MILES * c


class DataCleaner(BaseEstimator, TransformerMixin):
    """Clean freight load inputs using statistics fit strictly on training data.

    Handles:
    - Missing city coordinates (e.g. December chart inputs) via training city-coordinate lookup
      with training-median fallback for unseen cities.
    - Missing and negative/capped weights (`abs(weight)` for sign-flip errors, equipment-median
      imputation fit on training data, missing/negative/cap binary indicators).
    - Missing `market_index` (including full absence in December inputs) via training-median
      imputation plus missingness indicator.
    - Optional `quote_signal` fallback (training-median imputation plus missingness indicator).
    - Haversine distance and winsorized `distance_ratio` with an anomaly flag (> 2.0),
      preserving raw `distance` because posted_rate scales with reported distance.
    """

    def __init__(
        self,
        weight_cap: float = WEIGHT_CAP_LB,
        distance_ratio_low: float = DISTANCE_RATIO_LOW,
        distance_ratio_high: float = DISTANCE_RATIO_HIGH,
        distance_anomaly_threshold: float = DISTANCE_ANOMALY_THRESHOLD,
    ) -> None:
        self.weight_cap = weight_cap
        self.distance_ratio_low = distance_ratio_low
        self.distance_ratio_high = distance_ratio_high
        self.distance_anomaly_threshold = distance_anomaly_threshold

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> DataCleaner:
        """Learn imputation medians and city-coordinate table from training data only."""
        df = X.copy()

        # 1. City coordinate table (for inputs lacking lat/lon such as December benchmark)
        coord_frames = []
        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(df.columns):
            coord_frames.append(
                df[["pickup", "pickup_lat", "pickup_lon"]].rename(
                    columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
                )
            )
        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(df.columns):
            coord_frames.append(
                df[["delivery", "delivery_lat", "delivery_lon"]].rename(
                    columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
                )
            )
        if coord_frames:
            all_coords = pd.concat(coord_frames, ignore_index=True).dropna(subset=["city", "lat", "lon"])
            city_summary = all_coords.groupby("city")[["lat", "lon"]].median()
            self.city_lat_map_: dict[str, float] = city_summary["lat"].to_dict()
            self.city_lon_map_: dict[str, float] = city_summary["lon"].to_dict()
            self.global_lat_median_: float = float(all_coords["lat"].median())
            self.global_lon_median_: float = float(all_coords["lon"].median())
        else:
            self.city_lat_map_ = {}
            self.city_lon_map_ = {}
            self.global_lat_median_ = 0.0
            self.global_lon_median_ = 0.0

        # 2. Weight medians on |weight| grouped by equipment (plus global fallback)
        abs_w = df["weight"].abs()
        self.global_weight_median_: float = float(abs_w.median())
        self.equip_weight_medians_: dict[str, float] = (
            abs_w.groupby(df["equipment"]).median().dropna().to_dict()
        )

        # 3. Market index & quote signal medians
        if "market_index" in df.columns and df["market_index"].notna().any():
            self.market_index_median_: float = float(df["market_index"].median())
        else:
            self.market_index_median_ = 1.0

        if "quote_signal" in df.columns and df["quote_signal"].notna().any():
            self.quote_signal_median_: float = float(df["quote_signal"].median())
        else:
            self.quote_signal_median_ = 2.0

        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply deterministic cleaning rules without dropping rows."""
        check_is_fitted(self, "is_fitted_")
        df = X.copy()
        df[DATE_COL] = pd.to_datetime(df[DATE_COL])

        # 1. Coordinates (fill missing columns or NaNs from training city map)
        for prefix, city_col in [("pickup", "pickup"), ("delivery", "delivery")]:
            lat_col = f"{prefix}_lat"
            lon_col = f"{prefix}_lon"
            mapped_lat = df[city_col].map(self.city_lat_map_).fillna(self.global_lat_median_)
            mapped_lon = df[city_col].map(self.city_lon_map_).fillna(self.global_lon_median_)
            if lat_col not in df.columns:
                df[lat_col] = mapped_lat.astype(float)
            else:
                df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce").fillna(mapped_lat).astype(float)
            if lon_col not in df.columns:
                df[lon_col] = mapped_lon.astype(float)
            else:
                df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce").fillna(mapped_lon).astype(float)

        # 2. Weight cleaning: missingness/sign/cap flags + abs(weight) + grouped median imputation
        raw_weight = pd.to_numeric(df["weight"], errors="coerce")
        df["weight_is_missing"] = raw_weight.isna().astype(int)
        df["weight_was_negative"] = (raw_weight < 0).fillna(False).astype(int)
        abs_weight = raw_weight.abs()
        df["weight_at_cap"] = (abs_weight >= self.weight_cap).fillna(False).astype(int)

        equip_fill = df["equipment"].map(self.equip_weight_medians_).fillna(self.global_weight_median_)
        df["weight_clean"] = abs_weight.fillna(equip_fill).clip(lower=0.0, upper=self.weight_cap).astype(float)

        # 3. Market index cleaning
        if "market_index" in df.columns:
            raw_mi = pd.to_numeric(df["market_index"], errors="coerce")
            df["market_index_missing"] = raw_mi.isna().astype(int)
            df["market_index_clean"] = raw_mi.fillna(self.market_index_median_).astype(float)
        else:
            df["market_index_missing"] = np.ones(len(df), dtype=int)
            df["market_index_clean"] = np.full(len(df), self.market_index_median_, dtype=float)

        # 4. Quote signal cleaning (preserved cleanly for Phase 4 ablation)
        if "quote_signal" in df.columns:
            raw_qs = pd.to_numeric(df["quote_signal"], errors="coerce")
            df["quote_signal_missing"] = raw_qs.isna().astype(int)
            df["quote_signal_clean"] = raw_qs.fillna(self.quote_signal_median_).astype(float)
        else:
            df["quote_signal_missing"] = np.ones(len(df), dtype=int)
            df["quote_signal_clean"] = np.full(len(df), self.quote_signal_median_, dtype=float)

        # 5. Distance & haversine diagnostics (preserve raw distance; winsorize extreme ratio)
        df["distance_clean"] = pd.to_numeric(df["distance"], errors="coerce").clip(lower=DISTANCE_MIN_MILES).astype(float)
        df["haversine_miles"] = haversine_miles(
            df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
        )
        raw_ratio = df["distance_clean"] / np.maximum(df["haversine_miles"], 1.0)
        df["distance_ratio_anomaly"] = (raw_ratio > self.distance_anomaly_threshold).astype(int)
        df["distance_ratio"] = np.clip(raw_ratio, self.distance_ratio_low, self.distance_ratio_high).astype(float)

        return df


def compute_target_outlier_flags(
    df: pd.DataFrame,
    low_mult: float = 0.50,
    high_mult: float = 2.00,
) -> pd.Series:
    """Flag training target outliers relative to (equipment, 20-quantile distance) medians.

    Intended strictly for training-fold diagnostics or robust weighting/ablations;
    validation rows do not have targets and are never filtered.
    """
    if TARGET_COL not in df.columns:
        raise ValueError(f"{TARGET_COL} not present in DataFrame.")
    dist_bin = pd.qcut(df["distance"], q=20, labels=False, duplicates="drop")
    cell_med = df.assign(_db=dist_bin).groupby(["equipment", "_db"], observed=False)[TARGET_COL].transform("median")
    ratio = df[TARGET_COL] / np.maximum(cell_med, 1.0)
    return (ratio < low_mult) | (ratio > high_mult)


def summarize_cleaning_before_after(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:
    """Build a quantitative before/after data-quality summary table."""
    raw_hav = (
        pd.Series(
            haversine_miles(raw_df["pickup_lat"], raw_df["pickup_lon"], raw_df["delivery_lat"], raw_df["delivery_lon"]),
            index=raw_df.index,
        )
        if {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"}.issubset(raw_df.columns)
        else pd.Series(np.nan, index=raw_df.index)
    )
    raw_ratio = raw_df["distance"] / raw_hav.replace(0, np.nan)

    rows = [
        {
            "dataset": dataset_name,
            "metric": "row_count",
            "before": len(raw_df),
            "after": len(cleaned_df),
        },
        {
            "dataset": dataset_name,
            "metric": "weight_missing_count",
            "before": int(raw_df["weight"].isna().sum()),
            "after": int(cleaned_df["weight_clean"].isna().sum()),
        },
        {
            "dataset": dataset_name,
            "metric": "weight_negative_count",
            "before": int((raw_df["weight"] < 0).sum()),
            "after": int((cleaned_df["weight_clean"] < 0).sum()),
        },
        {
            "dataset": dataset_name,
            "metric": "weight_at_cap_47500_count",
            "before": int((raw_df["weight"].abs() >= WEIGHT_CAP_LB).sum()),
            "after": int(cleaned_df["weight_at_cap"].sum()),
        },
        {
            "dataset": dataset_name,
            "metric": "market_index_missing_count",
            "before": int(raw_df["market_index"].isna().sum()) if "market_index" in raw_df.columns else len(raw_df),
            "after": int(cleaned_df["market_index_clean"].isna().sum()),
        },
        {
            "dataset": dataset_name,
            "metric": "coords_missing_count",
            "before": int(raw_df[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].isna().sum().sum())
            if {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"}.issubset(raw_df.columns)
            else len(raw_df) * 4,
            "after": int(cleaned_df[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].isna().sum().sum()),
        },
        {
            "dataset": dataset_name,
            "metric": "distance_ratio_max",
            "before": round(float(raw_ratio.max()), 4) if raw_ratio.notna().any() else float("nan"),
            "after": round(float(cleaned_df["distance_ratio"].max()), 4),
        },
        {
            "dataset": dataset_name,
            "metric": "distance_ratio_gt2_flagged",
            "before": int((raw_ratio > DISTANCE_ANOMALY_THRESHOLD).sum()) if raw_ratio.notna().any() else 0,
            "after": int(cleaned_df["distance_ratio_anomaly"].sum()),
        },
    ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from src.data import load_december_inputs, load_train_test, load_validation

    train_raw = load_train_test()
    val_raw = load_validation()
    dec_raw = load_december_inputs()

    cleaner = DataCleaner().fit(train_raw)
    train_clean = cleaner.transform(train_raw)
    val_clean = cleaner.transform(val_raw)
    dec_clean = cleaner.transform(dec_raw)

    summary_df = pd.concat(
        [
            summarize_cleaning_before_after(train_raw, train_clean, "train_test"),
            summarize_cleaning_before_after(val_raw, val_clean, "validation"),
            summarize_cleaning_before_after(dec_raw, dec_clean, "december"),
        ],
        ignore_index=True,
    )
    print(summary_df.to_string(index=False))

