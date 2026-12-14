"""Leakage-safe, scikit-learn-compatible feature engineering transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_is_fitted

from src.config import DATE_COL, RANDOM_SEED


def _bearing_sin_cos(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sine and cosine of initial great-circle bearing from origin to destination."""
    phi1 = np.radians(np.asarray(lat1, dtype=float))
    phi2 = np.radians(np.asarray(lat2, dtype=float))
    dlon = np.radians(np.asarray(lon2, dtype=float) - np.asarray(lon1, dtype=float))

    y = np.sin(dlon) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlon)
    theta = np.arctan2(y, x)
    return np.sin(theta), np.cos(theta)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Build numeric, leakage-free modeling features from a DataCleaner output frame.

    Target-based city/lane/region residual rate effects are computed strictly from training-fold
    data (using internal 5-fold out-of-fold estimation inside `fit_transform` so training rows
    never encode their own targets), with smoothed zero-effect fallbacks for unseen cities/lanes.
    """

    def __init__(
        self,
        n_regions: int = 6,
        city_smoothing: float = 20.0,
        lane_smoothing: float = 10.0,
        region_smoothing: float = 30.0,
        include_time_trend: bool = True,
        include_target_encoding: bool = True,
        include_market_index: bool = True,
        include_quote_signal: bool = False,
        n_oof_splits: int = 5,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.n_regions = n_regions
        self.city_smoothing = city_smoothing
        self.lane_smoothing = lane_smoothing
        self.region_smoothing = region_smoothing
        self.include_time_trend = include_time_trend
        self.include_target_encoding = include_target_encoding
        self.include_market_index = include_market_index
        self.include_quote_signal = include_quote_signal
        self.n_oof_splits = n_oof_splits
        self.random_state = random_state

    def _fit_target_maps(
        self,
        df: pd.DataFrame,
        y_log: np.ndarray,
        pu_reg: np.ndarray,
        de_reg: np.ndarray,
    ) -> dict[str, object]:
        """Fit baseline OLS log(rate) ~ log(distance) + equipment and smoothed residual maps."""
        eq_cats = self.equipment_categories_
        eq_mat = np.column_stack([(df["equipment"].to_numpy() == c).astype(float) for c in eq_cats])
        log_dist = np.log(df["distance_clean"].to_numpy(dtype=float))
        X_base = np.column_stack([log_dist, eq_mat])
        beta, *_ = np.linalg.lstsq(X_base, y_log, rcond=None)
        resid = y_log - X_base @ beta

        work = pd.DataFrame(
            {
                "pickup": df["pickup"].to_numpy(),
                "delivery": df["delivery"].to_numpy(),
                "lane": list(zip(df["pickup"].to_numpy(), df["delivery"].to_numpy())),
                "pu_reg": pu_reg,
                "de_reg": de_reg,
                "resid": resid,
            }
        )

        def _smoothed_map(col: str, m: float) -> dict[object, float]:
            grp = work.groupby(col)["resid"].agg(["count", "sum"])
            return (grp["sum"] / (grp["count"] + m)).to_dict()

        return {
            "pu_effect": _smoothed_map("pickup", self.city_smoothing),
            "de_effect": _smoothed_map("delivery", self.city_smoothing),
            "lane_effect": _smoothed_map("lane", self.lane_smoothing),
            "pu_reg_effect": _smoothed_map("pu_reg", self.region_smoothing),
            "de_reg_effect": _smoothed_map("de_reg", self.region_smoothing),
        }

    @staticmethod
    def _apply_target_maps(
        df: pd.DataFrame,
        pu_reg: np.ndarray,
        de_reg: np.ndarray,
        maps: dict[str, object],
    ) -> pd.DataFrame:
        """Map city/lane/region residual effects with safe zero fallback for unseen keys."""
        pu_eff = df["pickup"].map(maps["pu_effect"]).fillna(0.0).to_numpy(dtype=float)
        de_eff = df["delivery"].map(maps["de_effect"]).fillna(0.0).to_numpy(dtype=float)
        lanes = pd.Series(list(zip(df["pickup"].to_numpy(), df["delivery"].to_numpy())), index=df.index)
        lane_fallback = 0.5 * (pu_eff + de_eff)
        lane_eff = lanes.map(maps["lane_effect"]).fillna(pd.Series(lane_fallback, index=df.index)).to_numpy(dtype=float)
        pu_reg_eff = pd.Series(pu_reg, index=df.index).map(maps["pu_reg_effect"]).fillna(0.0).to_numpy(dtype=float)
        de_reg_eff = pd.Series(de_reg, index=df.index).map(maps["de_reg_effect"]).fillna(0.0).to_numpy(dtype=float)
        return pd.DataFrame(
            {
                "pickup_rate_effect": pu_eff,
                "delivery_rate_effect": de_eff,
                "lane_rate_effect": lane_eff,
                "pickup_region_rate_effect": pu_reg_eff,
                "delivery_region_rate_effect": de_reg_eff,
            },
            index=df.index,
        )

    def _fit_non_target_state(self, df: pd.DataFrame) -> None:
        """Fit unsupervised encoders, KMeans coordinate regions, frequencies, and date origin."""
        self.equipment_categories_: list[str] = sorted(df["equipment"].dropna().unique().tolist())
        self.train_min_date_: pd.Timestamp = pd.to_datetime(df[DATE_COL]).min()

        # Fit KMeans on unique training city coordinates so unseen cities map cleanly to regions
        pu_coords = df[["pickup_lat", "pickup_lon"]].rename(columns={"pickup_lat": "lat", "pickup_lon": "lon"})
        de_coords = df[["delivery_lat", "delivery_lon"]].rename(columns={"delivery_lat": "lat", "delivery_lon": "lon"})
        unique_coords = pd.concat([pu_coords, de_coords], ignore_index=True).drop_duplicates().to_numpy(dtype=float)
        n_clusters = min(self.n_regions, len(unique_coords))
        self.kmeans_ = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
        self.kmeans_.fit(unique_coords)
        self.actual_n_regions_ = n_clusters

        # Training-fold frequency maps (log1p relative density)
        n_rows = float(max(len(df), 1))
        pu_counts = df["pickup"].value_counts()
        de_counts = df["delivery"].value_counts()
        lanes = pd.Series(list(zip(df["pickup"].to_numpy(), df["delivery"].to_numpy())))
        lane_counts = lanes.value_counts()

        self.pickup_freq_map_: dict[str, float] = {k: float(np.log1p(v / n_rows * 1000.0)) for k, v in pu_counts.items()}
        self.delivery_freq_map_: dict[str, float] = {k: float(np.log1p(v / n_rows * 1000.0)) for k, v in de_counts.items()}
        self.lane_freq_map_: dict[tuple[str, str], float] = {
            k: float(np.log1p(v / n_rows * 1000.0)) for k, v in lane_counts.items()
        }

    def _assign_regions(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Assign pickup and delivery KMeans region IDs from coordinates."""
        pu_reg = self.kmeans_.predict(df[["pickup_lat", "pickup_lon"]].to_numpy(dtype=float))
        de_reg = self.kmeans_.predict(df[["delivery_lat", "delivery_lon"]].to_numpy(dtype=float))
        return pu_reg, de_reg

    def _build_base_features(self, df: pd.DataFrame, pu_reg: np.ndarray, de_reg: np.ndarray) -> pd.DataFrame:
        """Build deterministic, non-target features."""
        dates = pd.to_datetime(df[DATE_COL])
        month = dates.dt.month.to_numpy(dtype=float)
        dow = dates.dt.dayofweek.to_numpy(dtype=float)
        doy = dates.dt.dayofyear.to_numpy(dtype=float)
        time_trend = (dates - self.train_min_date_).dt.days.to_numpy(dtype=float) / 365.0

        b_sin, b_cos = _bearing_sin_cos(
            df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
        )
        lat_diff = df["delivery_lat"].to_numpy(dtype=float) - df["pickup_lat"].to_numpy(dtype=float)
        lon_diff = df["delivery_lon"].to_numpy(dtype=float) - df["pickup_lon"].to_numpy(dtype=float)

        dist = df["distance_clean"].to_numpy(dtype=float)
        wt = df["weight_clean"].to_numpy(dtype=float)

        feats: dict[str, np.ndarray] = {
            "distance": dist,
            "log_distance": np.log(dist),
            "haversine_miles": df["haversine_miles"].to_numpy(dtype=float),
            "distance_ratio": df["distance_ratio"].to_numpy(dtype=float),
            "distance_ratio_anomaly": df["distance_ratio_anomaly"].to_numpy(dtype=float),
            "weight_clean": wt,
            "log1p_weight": np.log1p(wt),
            "weight_is_missing": df["weight_is_missing"].to_numpy(dtype=float),
            "weight_was_negative": df["weight_was_negative"].to_numpy(dtype=float),
            "weight_at_cap": df["weight_at_cap"].to_numpy(dtype=float),
            "pickup_lat": df["pickup_lat"].to_numpy(dtype=float),
            "pickup_lon": df["pickup_lon"].to_numpy(dtype=float),
            "delivery_lat": df["delivery_lat"].to_numpy(dtype=float),
            "delivery_lon": df["delivery_lon"].to_numpy(dtype=float),
            "lat_diff": lat_diff,
            "lon_diff": lon_diff,
            "abs_lat_diff": np.abs(lat_diff),
            "abs_lon_diff": np.abs(lon_diff),
            "bearing_sin": b_sin,
            "bearing_cos": b_cos,
            "month": month,
            "month_sin": np.sin(2.0 * np.pi * month / 12.0),
            "month_cos": np.cos(2.0 * np.pi * month / 12.0),
            "day_of_week": dow,
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
            "is_weekend": (dow >= 5).astype(float),
            "day_of_year": doy,
            "doy_sin": np.sin(2.0 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2.0 * np.pi * doy / 365.25),
            "same_region": (pu_reg == de_reg).astype(float),
            "pickup_freq": df["pickup"].map(self.pickup_freq_map_).fillna(0.0).to_numpy(dtype=float),
            "delivery_freq": df["delivery"].map(self.delivery_freq_map_).fillna(0.0).to_numpy(dtype=float),
            "lane_freq": pd.Series(list(zip(df["pickup"].to_numpy(), df["delivery"].to_numpy())), index=df.index)
            .map(self.lane_freq_map_)
            .fillna(0.0)
            .to_numpy(dtype=float),
        }

        if self.include_time_trend:
            feats["time_trend"] = time_trend

        if self.include_market_index:
            feats["market_index"] = df["market_index_clean"].to_numpy(dtype=float)
            feats["market_index_missing"] = df["market_index_missing"].to_numpy(dtype=float)

        if self.include_quote_signal:
            feats["quote_signal"] = df["quote_signal_clean"].to_numpy(dtype=float)
            feats["quote_signal_missing"] = df["quote_signal_missing"].to_numpy(dtype=float)

        for eq in self.equipment_categories_:
            col_name = f"eq_{eq.lower().replace(' ', '_')}"
            feats[col_name] = (df["equipment"].to_numpy() == eq).astype(float)

        for r in range(self.actual_n_regions_):
            feats[f"pickup_region_{r}"] = (pu_reg == r).astype(float)
            feats[f"delivery_region_{r}"] = (de_reg == r).astype(float)

        return pd.DataFrame(feats, index=df.index)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> FeatureEngineer:
        """Fit region clusters, frequencies, and target-encoded city/lane maps on training data."""
        self._fit_non_target_state(X)
        pu_reg, de_reg = self._assign_regions(X)

        if self.include_target_encoding:
            if y is None:
                raise ValueError("y (raw posted_rate) is required when include_target_encoding=True.")
            y_arr = np.asarray(y, dtype=float)
            y_log = np.log(np.maximum(y_arr, 1e-6))
            self.target_maps_ = self._fit_target_maps(X, y_log, pu_reg, de_reg)
        else:
            self.target_maps_ = {}

        # Record canonical feature column order
        base = self._build_base_features(X.iloc[:1], pu_reg[:1], de_reg[:1])
        if self.include_target_encoding:
            te = self._apply_target_maps(X.iloc[:1], pu_reg[:1], de_reg[:1], self.target_maps_)
            sample_out = pd.concat([base, te], axis=1)
        else:
            sample_out = base
        self.feature_names_out_: list[str] = list(sample_out.columns)
        self.is_fitted_ = True
        return self

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> pd.DataFrame:
        """Fit on X and transform X using out-of-fold target encoding to prevent self-leakage."""
        self.fit(X, y)
        pu_reg, de_reg = self._assign_regions(X)
        base = self._build_base_features(X, pu_reg, de_reg)

        if not self.include_target_encoding:
            return base[self.feature_names_out_]

        y_arr = np.asarray(y, dtype=float)
        y_log = np.log(np.maximum(y_arr, 1e-6))
        kf = KFold(n_splits=self.n_oof_splits, shuffle=True, random_state=self.random_state)
        te_cols = [
            "pickup_rate_effect",
            "delivery_rate_effect",
            "lane_rate_effect",
            "pickup_region_rate_effect",
            "delivery_region_rate_effect",
        ]
        te_arr = np.empty((len(X), len(te_cols)), dtype=float)
        for tr_idx, val_idx in kf.split(X):
            fold_maps = self._fit_target_maps(X.iloc[tr_idx], y_log[tr_idx], pu_reg[tr_idx], de_reg[tr_idx])
            oof_te = self._apply_target_maps(X.iloc[val_idx], pu_reg[val_idx], de_reg[val_idx], fold_maps)
            te_arr[val_idx] = oof_te[te_cols].to_numpy(dtype=float)

        te_full = pd.DataFrame(te_arr, columns=te_cols, index=X.index)
        out = pd.concat([base, te_full], axis=1)
        return out[self.feature_names_out_]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform new data (CV fold, validation, or December) using training-fit state."""
        check_is_fitted(self, "is_fitted_")
        pu_reg, de_reg = self._assign_regions(X)
        base = self._build_base_features(X, pu_reg, de_reg)
        if self.include_target_encoding:
            te = self._apply_target_maps(X, pu_reg, de_reg, self.target_maps_)
            out = pd.concat([base, te], axis=1)
        else:
            out = base
        return out[self.feature_names_out_]
