"""Modular, leakage-safe freight rate models on the log-rate scale."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.cleaning import DataCleaner
from src.config import RANDOM_SEED
from src.features import FeatureEngineer

MIN_PRED_RATE = 20.0
MAX_PRED_RATE = 50_000.0


class FreightRateModel(BaseEstimator, RegressorMixin):
    """End-to-end pipeline: DataCleaner -> FeatureEngineer -> log(posted_rate) regressor.

    Fits strictly on training data, transforms any raw DataFrame (train fold, validation,
    or December inputs), and guarantees strictly positive, finite dollar-scale predictions.
    """

    def __init__(
        self,
        estimator: BaseEstimator,
        cleaner_params: dict[str, Any] | None = None,
        feature_params: dict[str, Any] | None = None,
        min_rate: float = MIN_PRED_RATE,
        max_rate: float = MAX_PRED_RATE,
    ) -> None:
        self.estimator = estimator
        self.cleaner_params = cleaner_params
        self.feature_params = feature_params
        self.min_rate = min_rate
        self.max_rate = max_rate

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> FreightRateModel:
        """Fit cleaner, feature engineer, and log-target estimator on training data."""
        self.cleaner_ = DataCleaner(**(self.cleaner_params or {}))
        self.features_ = FeatureEngineer(**(self.feature_params or {}))
        self.estimator_ = clone(self.estimator)

        y_arr = np.asarray(y, dtype=float)
        y_log = np.log(np.maximum(y_arr, 1e-6))

        X_clean = self.cleaner_.fit_transform(X, y_arr)
        X_feat = self.features_.fit_transform(X_clean, y_arr)
        self.feature_names_in_feat_ = list(X_feat.columns)
        self.estimator_.fit(X_feat, y_log)

        self.log_min_bound_ = float(min(np.log(self.min_rate), y_log.min() - 0.5))
        self.log_max_bound_ = float(max(np.log(self.max_rate), y_log.max() + 0.5))
        return self

    def transform_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform raw DataFrame into the model's exact numeric feature matrix."""
        X_clean = self.cleaner_.transform(X)
        return self.features_.transform(X_clean)

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        """Predict bounded log(posted_rate)."""
        X_feat = self.transform_features(X)
        raw_log = np.asarray(self.estimator_.predict(X_feat), dtype=float)
        return np.clip(raw_log, self.log_min_bound_, self.log_max_bound_)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict strictly positive dollar-scale posted_rate."""
        return np.exp(self.predict_log(X))


class LogSpaceBlend(BaseEstimator, RegressorMixin):
    """Weighted average of multiple FreightRateModel instances in log-rate space."""

    def __init__(self, named_models: list[tuple[str, FreightRateModel, float]]) -> None:
        self.named_models = named_models

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> LogSpaceBlend:
        """Fit each constituent model independently on (X, y)."""
        total_w = sum(w for _, _, w in self.named_models)
        self.fitted_models_: list[tuple[str, FreightRateModel, float]] = []
        for name, model, weight in self.named_models:
            fitted = clone(model).fit(X, y)
            self.fitted_models_.append((name, fitted, weight / total_w))
        return self

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        """Compute weighted log-rate blend prediction."""
        log_pred = np.zeros(len(X), dtype=float)
        for _, model, weight in self.fitted_models_:
            log_pred += weight * model.predict_log(X)
        return log_pred

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return strictly positive dollar-scale blend prediction."""
        return np.exp(self.predict_log(X))


def make_ridge_log(alpha: float = 10.0, **feature_params: Any) -> FreightRateModel:
    """Build a standardized Ridge regression pipeline on log(posted_rate)."""
    est = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha, random_state=RANDOM_SEED)),
        ]
    )
    return FreightRateModel(estimator=est, feature_params=feature_params)


def make_huber_log(
    alpha: float = 1.0,
    epsilon: float = 1.35,
    drop_linear_calendar: bool = True,
    **feature_params: Any,
) -> FreightRateModel:
    """Build a robust HuberRegressor GLM pipeline on log(posted_rate).

    Drops raw monotonic calendar integers (`month`, `day_of_week`, `day_of_year`,
    `time_trend`) when `drop_linear_calendar=True` so cyclical Fourier terms
    capture seasonality without linear out-of-time extrapolation.
    """
    linear_cal_cols = ["month", "day_of_week", "day_of_year"]
    if feature_params.get("include_time_trend", True):
        linear_cal_cols.append("time_trend")
    steps: list[tuple[str, Any]] = []
    if drop_linear_calendar:
        steps.append(
            (
                "drop_cal",
                ColumnTransformer(
                    [("drop_cal", "drop", linear_cal_cols)],
                    remainder="passthrough",
                    verbose_feature_names_out=False,
                ),
            )
        )
    steps.extend(
        [
            ("scaler", StandardScaler()),
            ("huber", HuberRegressor(alpha=alpha, epsilon=epsilon, max_iter=500)),
        ]
    )
    return FreightRateModel(estimator=Pipeline(steps), feature_params=feature_params)


def make_hgb_log(
    loss: str = "squared_error",
    max_iter: int = 350,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 31,
    min_samples_leaf: int = 30,
    l2_regularization: float = 1.0,
    **feature_params: Any,
) -> FreightRateModel:
    """Build a HistGradientBoostingRegressor pipeline on log(posted_rate)."""
    est = HistGradientBoostingRegressor(
        loss=loss,
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        early_stopping=False,
        random_state=RANDOM_SEED,
    )
    return FreightRateModel(estimator=est, feature_params=feature_params)


def make_lgbm_log(
    objective: str = "regression",
    n_estimators: int = 450,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
    min_child_samples: int = 30,
    subsample: float = 0.85,
    colsample_bytree: float = 0.85,
    reg_alpha: float = 0.1,
    reg_lambda: float = 1.0,
    **feature_params: Any,
) -> FreightRateModel:
    """Build a LightGBM regressor pipeline on log(posted_rate)."""
    est = LGBMRegressor(
        objective=objective,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        subsample=subsample,
        subsample_freq=1,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        n_jobs=-1,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    return FreightRateModel(estimator=est, feature_params=feature_params)
