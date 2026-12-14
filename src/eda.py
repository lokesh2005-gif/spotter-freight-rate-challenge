"""Comprehensive quantitative EDA and figure generation for Spotter Freight Rate Challenge."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, pearsonr, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DATE_COL, FIGURES_DIR, ID_COL, RANDOM_SEED, REPORTS_DIR, TARGET_COL
from src.data import load_december_inputs, load_train_test, load_validation

EARTH_RADIUS_MILES = 3958.7613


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


def compute_psi(train_vals: np.ndarray, val_vals: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index using quantile bins fit on train_vals only."""
    tr = train_vals[np.isfinite(train_vals)]
    va = val_vals[np.isfinite(val_vals)]
    if len(tr) == 0 or len(va) == 0:
        return float("nan")

    edges = np.unique(np.quantile(tr, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    tr_counts, _ = np.histogram(tr, bins=edges)
    va_counts, _ = np.histogram(va, bins=edges)

    eps = 1e-6
    tr_pct = np.clip(tr_counts / max(len(tr), 1), eps, None)
    va_pct = np.clip(va_counts / max(len(va), 1), eps, None)
    tr_pct = tr_pct / tr_pct.sum()
    va_pct = va_pct / va_pct.sum()
    return float(np.sum((va_pct - tr_pct) * np.log(va_pct / tr_pct)))


def compute_categorical_psi(train_s: pd.Series, val_s: pd.Series) -> tuple[float, float]:
    """Return (PSI, total variation distance) for categorical distributions."""
    tr_dist = train_s.fillna("__MISSING__").value_counts(normalize=True)
    va_dist = val_s.fillna("__MISSING__").value_counts(normalize=True)
    cats = sorted(set(tr_dist.index) | set(va_dist.index))
    eps = 1e-6
    tr_p = np.array([max(tr_dist.get(c, 0.0), eps) for c in cats], dtype=float)
    va_p = np.array([max(va_dist.get(c, 0.0), eps) for c in cats], dtype=float)
    tr_p /= tr_p.sum()
    va_p /= va_p.sum()
    psi = float(np.sum((va_p - tr_p) * np.log(va_p / tr_p)))
    tvd = float(0.5 * sum(abs(tr_dist.get(c, 0.0) - va_dist.get(c, 0.0)) for c in cats))
    return psi, tvd


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Attach non-leaking geometric and calendar columns for EDA."""
    out = df.copy()
    out["haversine_miles"] = haversine_miles(
        out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"]
    )
    out["distance_ratio"] = np.where(
        out["haversine_miles"] > 0, out["distance"] / out["haversine_miles"], np.nan
    )
    out["year_month"] = out[DATE_COL].dt.to_period("M").astype(str)
    out["day_of_week"] = out[DATE_COL].dt.day_name()
    out["dow_num"] = out[DATE_COL].dt.dayofweek
    if TARGET_COL in out.columns:
        out["rate_per_mile"] = out[TARGET_COL] / out["distance"]
        out["log_rate"] = np.log(out[TARGET_COL])
    return out


def section_1_schema_quality(train: pd.DataFrame, val: pd.DataFrame) -> dict:
    """1. Schema, dtypes, missingness, duplicates, and value ranges."""
    print("\n" + "=" * 80)
    print("SECTION 1: SCHEMA, DTYPES, MISSINGNESS, DUPLICATES, VALUE RANGES")
    print("=" * 80)

    print("\n--- Train dtypes & missingness ---")
    for col in train.columns:
        miss = int(train[col].isna().sum())
        print(f"  {col:16s} dtype={str(train[col].dtype):15s} missing={miss:5d} ({miss/len(train)*100:5.2f}%) nunique={train[col].nunique()}")

    print("\n--- Validation dtypes & missingness ---")
    for col in val.columns:
        miss = int(val[col].isna().sum())
        print(f"  {col:16s} dtype={str(val[col].dtype):15s} missing={miss:5d} ({miss/len(val)*100:5.2f}%) nunique={val[col].nunique()}")

    feature_cols_no_id = [c for c in val.columns if c != ID_COL]
    tr_dup_exact = int(train.duplicated().sum())
    tr_dup_id = int(train[ID_COL].duplicated().sum())
    tr_dup_feats = int(train.duplicated(subset=feature_cols_no_id).sum())
    tr_dup_feats_target = int(train.duplicated(subset=feature_cols_no_id + [TARGET_COL]).sum())
    va_dup_exact = int(val.duplicated().sum())
    va_dup_id = int(val[ID_COL].duplicated().sum())
    va_dup_feats = int(val.duplicated(subset=feature_cols_no_id).sum())

    print("\n--- Duplicates ---")
    print(f"  Train: exact={tr_dup_exact}, dup_id={tr_dup_id}, dup_features_no_id={tr_dup_feats}, dup_feats_and_target={tr_dup_feats_target}")
    print(f"  Val:   exact={va_dup_exact}, dup_id={va_dup_id}, dup_features_no_id={va_dup_feats}")

    num_cols_tr = train.select_dtypes(include=[np.number]).columns.tolist()
    num_cols_va = val.select_dtypes(include=[np.number]).columns.tolist()

    print("\n--- Train numeric summary ---")
    tr_desc = train[num_cols_tr].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    print(tr_desc[["count", "mean", "std", "min", "1%", "50%", "99%", "max"]].to_string())

    print("\n--- Validation numeric summary ---")
    va_desc = val[num_cols_va].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    print(va_desc[["count", "mean", "std", "min", "1%", "50%", "99%", "max"]].to_string())

    return {
        "train_missing": train.isna().sum().to_dict(),
        "val_missing": val.isna().sum().to_dict(),
        "duplicates": {
            "train_exact": tr_dup_exact,
            "train_id": tr_dup_id,
            "train_features_no_id": tr_dup_feats,
            "train_features_and_target": tr_dup_feats_target,
            "val_exact": va_dup_exact,
            "val_id": va_dup_id,
            "val_features_no_id": va_dup_feats,
        },
    }


def section_2_confirm_facts(train: pd.DataFrame, val: pd.DataFrame, dec: pd.DataFrame) -> dict:
    """2. Confirm or refute every verified fact from Phase 0."""
    print("\n" + "=" * 80)
    print("SECTION 2: CONFIRM / REFUTE PHASE 0 DATA FACTS")
    print("=" * 80)

    tr_min_date, tr_max_date = train[DATE_COL].min(), train[DATE_COL].max()
    va_min_date, va_max_date = val[DATE_COL].min(), val[DATE_COL].max()
    print(f"1. Dates: train={tr_min_date.date()}..{tr_max_date.date()} | val={va_min_date.date()}..{va_max_date.date()} | strictly_after={va_min_date > tr_max_date}")

    w_miss_tr, w_miss_va = int(train["weight"].isna().sum()), int(val["weight"].isna().sum())
    m_miss_tr, m_miss_va = int(train["market_index"].isna().sum()), int(val["market_index"].isna().sum())
    print(f"2. Missing: weight=(train={w_miss_tr}, val={w_miss_va}) | market_index=(train={m_miss_tr}, val={m_miss_va})")

    w_neg_tr = int((train["weight"] < 0).sum())
    w_neg_va = int((val["weight"] < 0).sum())
    w_min_tr, w_max_tr = float(train["weight"].min()), float(train["weight"].max())
    w_min_va, w_max_va = float(val["weight"].min()), float(val["weight"].max())
    print(f"3. Negative weight: train={w_neg_tr}, val={w_neg_va} | train min/max=({w_min_tr}, {w_max_tr}) | val min/max=({w_min_va}, {w_max_va})")

    rate_min, rate_max = float(train[TARGET_COL].min()), float(train[TARGET_COL].max())
    rate_skew = float(train[TARGET_COL].skew())
    rpm_by_eq = train.groupby("equipment")["rate_per_mile"].agg(["count", "mean", "median", "std"])
    corr_dist_rate = float(train["distance"].corr(train[TARGET_COL]))
    print(f"4. Target: min={rate_min:.2f}, max={rate_max:.2f}, skew={rate_skew:.3f}, corr(distance, rate)={corr_dist_rate:.4f}")
    print("   Rate/mile by equipment:")
    print(rpm_by_eq.to_string())

    dr_tr = train["distance_ratio"]
    dr_va = val["distance_ratio"]
    print(
        f"5. distance/haversine: train(median={dr_tr.median():.4f}, mean={dr_tr.mean():.4f}, max={dr_tr.max():.4f}) | "
        f"val(median={dr_va.median():.4f}, mean={dr_va.mean():.4f}, max={dr_va.max():.4f})"
    )

    # Check city coordinate constancy
    all_cities_coords = pd.concat(
        [
            train[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
            train[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
            val[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
            val[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
        ],
        ignore_index=True,
    ).drop_duplicates()
    coord_counts_per_city = all_cities_coords.groupby("city").size()
    non_const_cities = coord_counts_per_city[coord_counts_per_city > 1]
    sf_row = all_cities_coords[all_cities_coords["city"] == "San Francisco"]
    print(f"6. City coord constancy: total_cities={len(coord_counts_per_city)}, cities_with_multiple_coords={len(non_const_cities)}")
    if not sf_row.empty:
        print(f"   San Francisco coords: lat={sf_row.iloc[0]['lat']:.3f}, lon={sf_row.iloc[0]['lon']:.3f}")

    train_cities = set(train["pickup"]) | set(train["delivery"])
    val_cities = set(val["pickup"]) | set(val["delivery"])
    val_only_cities = sorted(val_cities - train_cities)
    val_only_mask = val["pickup"].isin(val_only_cities) | val["delivery"].isin(val_only_cities)
    print(f"7. Val-only cities ({len(val_only_cities)}): {val_only_cities} | val rows affected={int(val_only_mask.sum())}")

    mi_tr_mean, mi_va_mean = float(train["market_index"].mean()), float(val["market_index"].mean())
    qs_corr_rate = float(train["quote_signal"].corr(train[TARGET_COL]))
    qs_corr_rpm = float(train["quote_signal"].corr(train["rate_per_mile"]))
    print(f"8. market_index mean: train={mi_tr_mean:.4f}, val={mi_va_mean:.4f} | quote_signal corr(rate={qs_corr_rate:.5f}, rpm={qs_corr_rpm:.5f})")

    print(f"9. December columns: {list(dec.columns)} | rows={len(dec)} | date={dec[DATE_COL].min().date()}..{dec[DATE_COL].max().date()}")
    return {
        "val_only_cities": val_only_cities,
        "val_only_rows": int(val_only_mask.sum()),
        "corr_dist_rate": corr_dist_rate,
        "mi_tr_mean": mi_tr_mean,
        "mi_va_mean": mi_va_mean,
        "qs_corr_rate": qs_corr_rate,
    }


def section_3_target_analysis(train: pd.DataFrame) -> dict:
    """3. Target distribution, log distribution, rate/mile breakdowns, outliers."""
    print("\n" + "=" * 80)
    print("SECTION 3: TARGET & RATE-PER-MILE ANALYSIS")
    print("=" * 80)

    r = train[TARGET_COL]
    lr = train["log_rate"]
    rpm = train["rate_per_mile"]

    print(f"posted_rate: mean={r.mean():.2f}, std={r.std():.2f}, skew={r.skew():.3f}, kurt={r.kurt():.3f}")
    print("  quantiles:", {k: round(float(v), 2) for k, v in r.quantile([0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]).items()})
    print(f"log(posted_rate): mean={lr.mean():.4f}, std={lr.std():.4f}, skew={lr.skew():.3f}, kurt={lr.kurt():.3f}")
    print(f"rate_per_mile: mean={rpm.mean():.4f}, std={rpm.std():.4f}, skew={rpm.skew():.3f}, median={rpm.median():.4f}")
    print("  quantiles:", {k: round(float(v), 4) for k, v in rpm.quantile([0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]).items()})

    print("\n--- Rate per mile by month ---")
    print(train.groupby("year_month")["rate_per_mile"].agg(["count", "mean", "median", "std"]).to_string())

    print("\n--- Rate per mile by day of week ---")
    dow_df = train.groupby(["dow_num", "day_of_week"])["rate_per_mile"].agg(["count", "mean", "median", "std"])
    print(dow_df.to_string())

    dist_bins = [0, 100, 250, 500, 1000, 1500, 2500, 10000]
    train_b = train.assign(dist_bucket=pd.cut(train["distance"], bins=dist_bins))
    print("\n--- Rate & Rate/mile by distance bucket ---")
    print(train_b.groupby("dist_bucket", observed=False).agg(
        count=(TARGET_COL, "count"),
        rate_mean=(TARGET_COL, "mean"),
        rate_median=(TARGET_COL, "median"),
        rpm_mean=("rate_per_mile", "mean"),
        rpm_median=("rate_per_mile", "median"),
    ).to_string())

    # Outliers via IQR on posted_rate, log_rate, and rate_per_mile
    for name, s in [("posted_rate", r), ("log_rate", lr), ("rate_per_mile", rpm)]:
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_lo, n_hi = int((s < lo).sum()), int((s > hi).sum())
        print(f"IQR outliers [{name}]: lo={lo:.3f} (n={n_lo}), hi={hi:.3f} (n={n_hi}, {(n_lo+n_hi)/len(s)*100:.2f}%)")

    n_rpm_gt10 = int((rpm > 10.0).sum())
    n_rpm_lt05 = int((rpm < 0.5).sum())
    print(f"Extreme rate_per_mile: >$10/mi={n_rpm_gt10} ({n_rpm_gt10/len(train)*100:.2f}%), <$0.50/mi={n_rpm_lt05} ({n_rpm_lt05/len(train)*100:.2f}%)")

    dist_q20 = pd.qcut(train["distance"], q=20, labels=False)
    cell_med = train.assign(dq=dist_q20).groupby(["equipment", "dq"], observed=False)[TARGET_COL].transform("median")
    rate_ratio_to_cell = train[TARGET_COL] / cell_med
    print("Target ratio to (equipment, 20-quantile distance) median quantiles:")
    print(" ", {k: round(float(v), 4) for k, v in rate_ratio_to_cell.quantile([0.001, 0.005, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.995, 0.999]).items()})
    print(f"  Rows <0.5x cell median: {int((rate_ratio_to_cell < 0.5).sum())} ({(rate_ratio_to_cell < 0.5).mean()*100:.2f}%) | >2.0x cell median: {int((rate_ratio_to_cell > 2.0).sum())} ({(rate_ratio_to_cell > 2.0).mean()*100:.2f}%)")
    print("\nTop 8 highest posted_rate rows:")
    cols_show = [ID_COL, "pickup", "delivery", "equipment", "distance", "haversine_miles", "distance_ratio", "weight", "market_index", TARGET_COL, "rate_per_mile"]
    print(train.nlargest(8, TARGET_COL)[cols_show].to_string(index=False))
    print("\nTop 8 highest rate_per_mile rows:")
    print(train.nlargest(8, "rate_per_mile")[cols_show].to_string(index=False))
    print("\nBottom 8 lowest rate_per_mile rows:")
    print(train.nsmallest(8, "rate_per_mile")[cols_show].to_string(index=False))

    return {"rate_skew": float(r.skew()), "log_rate_skew": float(lr.skew()), "n_rpm_gt10": n_rpm_gt10}


def section_4_relationships(train: pd.DataFrame, val: pd.DataFrame) -> dict:
    """4. Feature relationships and signal stability over time."""
    print("\n" + "=" * 80)
    print("SECTION 4: FEATURE RELATIONSHIPS & SIGNAL STABILITY OVER TIME")
    print("=" * 80)

    # Simple OLS baseline: log(posted_rate) ~ log(distance) + equipment dummies (no leakage check)
    eq_dummies = pd.get_dummies(train["equipment"], drop_first=True, dtype=float)
    X_ols = np.column_stack([np.ones(len(train)), np.log(train["distance"].to_numpy()), eq_dummies.to_numpy()])
    y_ols = train["log_rate"].to_numpy()
    beta, *_ = np.linalg.lstsq(X_ols, y_ols, rcond=None)
    log_resid = y_ols - X_ols @ beta
    train_r = train.assign(log_resid=log_resid)

    cand_cols = ["distance", "haversine_miles", "weight", "market_index", "quote_signal"]
    print("\n--- Correlations with posted_rate, log_rate, rate_per_mile, and log_resid ---")
    rows = []
    for col in cand_cols:
        sub = train_r[[col, TARGET_COL, "log_rate", "rate_per_mile", "log_resid"]].dropna()
        rows.append({
            "feature": col,
            "n": len(sub),
            "pearson_rate": pearsonr(sub[col], sub[TARGET_COL]).statistic,
            "spearman_rate": spearmanr(sub[col], sub[TARGET_COL]).statistic,
            "pearson_log_rate": pearsonr(sub[col], sub["log_rate"]).statistic,
            "pearson_rpm": pearsonr(sub[col], sub["rate_per_mile"]).statistic,
            "pearson_log_resid": pearsonr(sub[col], sub["log_resid"]).statistic,
            "spearman_log_resid": spearmanr(sub[col], sub["log_resid"]).statistic,
        })
    # Also abs(weight)
    sub_aw = train_r[["weight", TARGET_COL, "log_rate", "rate_per_mile", "log_resid"]].dropna().copy()
    sub_aw["abs_weight"] = sub_aw["weight"].abs()
    rows.append({
        "feature": "abs(weight)",
        "n": len(sub_aw),
        "pearson_rate": pearsonr(sub_aw["abs_weight"], sub_aw[TARGET_COL]).statistic,
        "spearman_rate": spearmanr(sub_aw["abs_weight"], sub_aw[TARGET_COL]).statistic,
        "pearson_log_rate": pearsonr(sub_aw["abs_weight"], sub_aw["log_rate"]).statistic,
        "pearson_rpm": pearsonr(sub_aw["abs_weight"], sub_aw["rate_per_mile"]).statistic,
        "pearson_log_resid": pearsonr(sub_aw["abs_weight"], sub_aw["log_resid"]).statistic,
        "spearman_log_resid": spearmanr(sub_aw["abs_weight"], sub_aw["log_resid"]).statistic,
    })
    corr_df = pd.DataFrame(rows)
    print(corr_df.round(5).to_string(index=False))

    print("\n--- Monthly correlation stability for market_index and quote_signal ---")
    dist_q20 = pd.qcut(train["distance"], q=20, labels=False)
    cell_log_med = train.assign(dq=dist_q20).groupby(["equipment", "dq"], observed=False)["log_rate"].transform("median")
    train_r = train_r.assign(tight_log_resid=train_r["log_rate"] - cell_log_med)
    m_rows = []
    for ym, grp in train_r.groupby("year_month"):
        mi_sub = grp[["market_index", "rate_per_mile", "log_resid", "tight_log_resid"]].dropna()
        qs_sub = grp[["quote_signal", "distance", "rate_per_mile", "log_resid", "tight_log_resid"]].dropna()
        m_rows.append({
            "month": ym,
            "n": len(grp),
            "mi_mean": grp["market_index"].mean(),
            "mi_corr_resid": mi_sub["market_index"].corr(mi_sub["log_resid"]),
            "mi_corr_tight": mi_sub["market_index"].corr(mi_sub["tight_log_resid"]),
            "qs_mean": grp["quote_signal"].mean(),
            "qs_corr_dist": qs_sub["quote_signal"].corr(qs_sub["distance"]),
            "qs_corr_rpm": qs_sub["quote_signal"].corr(qs_sub["rate_per_mile"]),
            "qs_corr_tight": qs_sub["quote_signal"].corr(qs_sub["tight_log_resid"]),
        })
    m_df = pd.DataFrame(m_rows)
    print(m_df.round(4).to_string(index=False))

    print("\n--- Validation monthly market_index and quote_signal (plus corr with distance) ---")
    va_m_rows = []
    for ym, grp in val.groupby("year_month"):
        va_m_rows.append({
            "month": ym,
            "n": len(grp),
            "mi_mean": grp["market_index"].mean(),
            "mi_std": grp["market_index"].std(),
            "qs_mean": grp["quote_signal"].mean(),
            "qs_std": grp["quote_signal"].std(),
            "qs_corr_dist": grp["quote_signal"].corr(grp["distance"]),
        })
    print(pd.DataFrame(va_m_rows).round(4).to_string(index=False))

    return {"corr_table": corr_df.to_dict(orient="records"), "monthly_signal": m_df.to_dict(orient="records")}


def section_5_weight_analysis(train: pd.DataFrame, val: pd.DataFrame) -> dict:
    """5. Investigate negative weights and +/-47,500 cap."""
    print("\n" + "=" * 80)
    print("SECTION 5: WEIGHT ANOMALIES (NEGATIVES & +/-47,500 CAP)")
    print("=" * 80)

    for label, df in [("Train", train), ("Val", val)]:
        w = df["weight"]
        print(
            f"  {label}: missing={int(w.isna().sum())}, neg={int((w < 0).sum())}, zero={int((w == 0).sum())}, "
            f"pos={int((w > 0).sum())}, eq_-47500={int((w == -47500).sum())}, eq_+47500={int((w == 47500).sum())}, "
            f"lt_-47000={int((w <= -47000).sum())}, gt_+47000={int((w >= 47000).sum())}"
        )

    tr_w = train.dropna(subset=["weight"]).copy()
    tr_w["is_neg"] = tr_w["weight"] < 0
    tr_w["abs_weight"] = tr_w["weight"].abs()

    # Check distribution of |weight| for negative vs positive
    print("\n--- |weight| quantiles: negative vs positive rows (train) ---")
    print("  Negative rows:", tr_w[tr_w["is_neg"]]["abs_weight"].quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).round(1).to_dict())
    print("  Positive rows:", tr_w[~tr_w["is_neg"]]["abs_weight"].quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).round(1).to_dict())

    # Residual log rate controlling for distance + equipment
    eq_dummies = pd.get_dummies(tr_w["equipment"], drop_first=True, dtype=float)
    X_ols = np.column_stack([np.ones(len(tr_w)), np.log(tr_w["distance"].to_numpy()), eq_dummies.to_numpy()])
    beta, *_ = np.linalg.lstsq(X_ols, tr_w["log_rate"].to_numpy(), rcond=None)
    tr_w["log_resid"] = tr_w["log_rate"].to_numpy() - X_ols @ beta

    # Compare negative weight rows against positive weight rows matched by (equipment, distance bucket, |weight| bucket)
    tr_w["dist_bin"] = pd.qcut(tr_w["distance"], q=5, labels=False)
    tr_w["abs_w_bin"] = pd.cut(tr_w["abs_weight"], bins=[0, 15000, 30000, 40000, 47501], include_lowest=True)

    pos_matched = (
        tr_w[~tr_w["is_neg"]]
        .groupby(["equipment", "dist_bin", "abs_w_bin"], observed=False)
        .agg(pos_rpm_mean=("rate_per_mile", "mean"), pos_resid_mean=("log_resid", "mean"), pos_n=("rate_per_mile", "count"))
        .reset_index()
    )
    neg_rows = tr_w[tr_w["is_neg"]].merge(pos_matched, on=["equipment", "dist_bin", "abs_w_bin"], how="left")
    print("\n--- Matched comparison: negative weight vs positive weight in same (equipment, dist_bin, |weight|_bin) ---")
    print(
        f"  Neg rows (n={len(neg_rows)}): mean rpm={neg_rows['rate_per_mile'].mean():.4f} vs matched pos mean rpm={neg_rows['pos_rpm_mean'].mean():.4f} | "
        f"neg log_resid={neg_rows['log_resid'].mean():.4f} vs matched pos log_resid={neg_rows['pos_resid_mean'].mean():.4f}"
    )

    # Also compare weight slope on positive-only vs abs(weight) on all rows
    pos_only = tr_w[~tr_w["is_neg"]]
    print(f"  corr(weight, log_resid) on positive rows: {pos_only['weight'].corr(pos_only['log_resid']):.5f}")
    print(f"  corr(weight, log_resid) on ALL non-null:  {tr_w['weight'].corr(tr_w['log_resid']):.5f}")
    print(f"  corr(|weight|, log_resid) on ALL non-null:{tr_w['abs_weight'].corr(tr_w['log_resid']):.5f}")
    print(f"  corr(|weight|, log_resid) on NEG rows:    {neg_rows['abs_weight'].corr(neg_rows['log_resid']):.5f}")
    print(f"  Missing weight rows (n={int(train['weight'].isna().sum())}): mean rpm={train[train['weight'].isna()]['rate_per_mile'].mean():.4f} vs non-missing={tr_w['rate_per_mile'].mean():.4f}")

    # Check if weight at exact +/-47,500 behaves like a cap
    cap_pos = tr_w[tr_w["weight"] == 47500]
    cap_neg = tr_w[tr_w["weight"] == -47500]
    near_cap = tr_w[(tr_w["abs_weight"] >= 45000) & (tr_w["abs_weight"] < 47500)]
    print(
        f"  Exact +47500 (n={len(cap_pos)}): mean rpm={cap_pos['rate_per_mile'].mean():.4f}, log_resid={cap_pos['log_resid'].mean():.4f} | "
        f"Exact -47500 (n={len(cap_neg)}): mean rpm={cap_neg['rate_per_mile'].mean():.4f}, log_resid={cap_neg['log_resid'].mean():.4f} | "
        f"45k..47.5k (n={len(near_cap)}): mean rpm={near_cap['rate_per_mile'].mean():.4f}, log_resid={near_cap['log_resid'].mean():.4f}"
    )
    return {
        "neg_mean_rpm": float(neg_rows["rate_per_mile"].mean()),
        "matched_pos_mean_rpm": float(neg_rows["pos_rpm_mean"].mean()),
        "corr_abs_weight_resid": float(tr_w["abs_weight"].corr(tr_w["log_resid"])),
    }


def section_6_distance_anomalies(train: pd.DataFrame, val: pd.DataFrame) -> dict:
    """6. Distance vs haversine distance anomalies."""
    print("\n" + "=" * 80)
    print("SECTION 6: DISTANCE ANOMALIES (DISTANCE VS HAVERSINE)")
    print("=" * 80)

    for label, df in [("Train", train), ("Val", val)]:
        dr = df["distance_ratio"]
        print(
            f"  {label}: zero_hav={int((df['haversine_miles'] == 0).sum())}, ratio<0.9={int((dr < 0.9).sum())}, "
            f"ratio>1.5={int((dr > 1.5).sum())}, ratio>2.0={int((dr > 2.0).sum())}, ratio>3.0={int((dr > 3.0).sum())}"
        )
        print("    quantiles:", {k: round(float(v), 4) for k, v in dr.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1.0]).items()})

    # Diagnostic on anomalous distance rows in train: does posted_rate follow distance or haversine?
    tr_norm = train[(train["distance_ratio"] >= 1.0) & (train["distance_ratio"] <= 1.5)]
    tr_anom = train[train["distance_ratio"] > 2.0].copy()
    tr_anom["rate_per_hav"] = tr_anom[TARGET_COL] / tr_anom["haversine_miles"]
    print(f"\n--- Train anomalous rows (ratio > 2.0, n={len(tr_anom)}) vs normal (1.0..1.5, n={len(tr_norm)}) ---")
    print(
        f"  Normal: median rate/distance={tr_norm['rate_per_mile'].median():.4f} | "
        f"Anomalous: median rate/distance={tr_anom['rate_per_mile'].median():.4f}, median rate/haversine={tr_anom['rate_per_hav'].median():.4f}"
    )

    cols_tr = [ID_COL, "pickup", "delivery", "equipment", "distance", "haversine_miles", "distance_ratio", TARGET_COL, "rate_per_mile"]
    print("\nTop 12 extreme distance_ratio rows in TRAIN:")
    print(train.nlargest(12, "distance_ratio")[cols_tr].round(3).to_string(index=False))

    cols_va = [ID_COL, "pickup", "delivery", "equipment", "distance", "haversine_miles", "distance_ratio"]
    print("\nTop 12 extreme distance_ratio rows in VALIDATION:")
    print(val.nlargest(12, "distance_ratio")[cols_va].round(3).to_string(index=False))

    # Also check ratio < 0.95 (reported distance shorter than great circle!)
    print(f"\nRows with distance_ratio < 0.95: train={int((train['distance_ratio'] < 0.95).sum())}, val={int((val['distance_ratio'] < 0.95).sum())}")
    if (train["distance_ratio"] < 0.95).any():
        print("Smallest 5 distance_ratio rows in TRAIN:")
        print(train.nsmallest(5, "distance_ratio")[cols_tr].round(3).to_string(index=False))

    return {
        "train_ratio_gt2": int((train["distance_ratio"] > 2.0).sum()),
        "val_ratio_gt2": int((val["distance_ratio"] > 2.0).sum()),
        "anom_median_rate_per_dist": float(tr_anom["rate_per_mile"].median()),
        "anom_median_rate_per_hav": float(tr_anom["rate_per_hav"].median()),
    }


def section_7_cities_and_lanes(train: pd.DataFrame, val: pd.DataFrame, dec: pd.DataFrame) -> dict:
    """7. Cities, coordinate consistency, validation-only cities, and December lane history."""
    print("\n" + "=" * 80)
    print("SECTION 7: CITIES, COORDINATES, VALIDATION-ONLY CITIES, DECEMBER LANE")
    print("=" * 80)

    tr_pu = train["pickup"].value_counts()
    tr_de = train["delivery"].value_counts()
    va_pu = val["pickup"].value_counts()
    va_de = val["delivery"].value_counts()
    print(f"Unique cities: train(pickup={len(tr_pu)}, delivery={len(tr_de)}, union={len(set(tr_pu.index)|set(tr_de.index))})")
    print(f"Unique cities: val(pickup={len(va_pu)}, delivery={len(va_de)}, union={len(set(va_pu.index)|set(va_de.index))})")

    # Build city table
    coord_df = pd.concat(
        [
            train[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
            train[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
            val[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
            val[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
        ],
        ignore_index=True,
    )
    city_coords = coord_df.groupby("city").agg(
        lat_nunique=("lat", "nunique"),
        lon_nunique=("lon", "nunique"),
        lat=("lat", "first"),
        lon=("lon", "first"),
    )
    city_coords["tr_pickup"] = city_coords.index.map(tr_pu).fillna(0).astype(int)
    city_coords["tr_delivery"] = city_coords.index.map(tr_de).fillna(0).astype(int)
    city_coords["va_pickup"] = city_coords.index.map(va_pu).fillna(0).astype(int)
    city_coords["va_delivery"] = city_coords.index.map(va_de).fillna(0).astype(int)
    city_coords["val_only"] = (city_coords["tr_pickup"] + city_coords["tr_delivery"]) == 0

    print("\n--- All cities & coordinates ---")
    print(city_coords.sort_values(["val_only", "tr_pickup"], ascending=[False, False]).round(4).to_string())

    val_only = city_coords[city_coords["val_only"]]
    print("\n--- 8 Validation-only cities breakdown ---")
    print(val_only[["lat", "lon", "va_pickup", "va_delivery"]].to_string())

    tr_only = city_coords[(city_coords["va_pickup"] + city_coords["va_delivery"]) == 0]
    print(f"Train-only cities (missing in val): {list(tr_only.index)}")

    # Lane overlap
    tr_lanes = set(zip(train["pickup"], train["delivery"]))
    va_lanes = set(zip(val["pickup"], val["delivery"]))
    unseen_lanes = va_lanes - tr_lanes
    unseen_lane_rows = int(val.apply(lambda r: (r["pickup"], r["delivery"]) in unseen_lanes, axis=1).sum())
    print(f"Lanes: train={len(tr_lanes)}, val={len(va_lanes)}, unseen_in_val={len(unseen_lanes)}, val_rows_on_unseen_lanes={unseen_lane_rows} ({unseen_lane_rows/len(val)*100:.2f}%)")

    # December lane: Lexington -> Fort Wayne
    lex_fw = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")]
    fw_lex = train[(train["pickup"] == "Fort Wayne") & (train["delivery"] == "Lexington")]
    lex_fw_val = val[(val["pickup"] == "Lexington") & (val["delivery"] == "Fort Wayne")]
    print(f"\n--- December lane Lexington -> Fort Wayne ---")
    print(f"  Train Lexington -> Fort Wayne rows: {len(lex_fw)} | Reverse Fort Wayne -> Lexington rows: {len(fw_lex)} | Val Lexington -> Fort Wayne rows: {len(lex_fw_val)}")
    if not lex_fw.empty:
        print(lex_fw[["distance", "haversine_miles", "distance_ratio", "weight", TARGET_COL, "rate_per_mile"]].describe().round(3).to_string())
        print("  By equipment:")
        print(lex_fw.groupby("equipment").agg(n=(TARGET_COL, "count"), rate_mean=(TARGET_COL, "mean"), rpm_mean=("rate_per_mile", "mean")).round(3).to_string())
    lex_dry_32k = lex_fw[lex_fw["equipment"] == "Dry Van"]
    if not lex_dry_32k.empty:
        print(f"  Lexington -> Fort Wayne Dry Van (n={len(lex_dry_32k)}): mean rate={lex_dry_32k[TARGET_COL].mean():.2f}, median={lex_dry_32k[TARGET_COL].median():.2f}, mean rpm={lex_dry_32k['rate_per_mile'].mean():.4f}")

    return {
        "n_cities_total": len(city_coords),
        "n_val_only_cities": len(val_only),
        "n_train_lanes": len(tr_lanes),
        "n_val_lanes": len(va_lanes),
        "unseen_lane_rows": unseen_lane_rows,
        "lex_fw_train_rows": len(lex_fw),
    }


def section_8_train_val_shift(train: pd.DataFrame, val: pd.DataFrame) -> dict:
    """8. Unlabeled train vs validation distribution shift & adversarial validation."""
    print("\n" + "=" * 80)
    print("SECTION 8: TRAIN VS VALIDATION SHIFT (UNLABELED DIAGNOSTICS ONLY)")
    print("=" * 80)

    tr_ext = train.copy()
    va_ext = val.copy()
    tr_ext["abs_weight"] = tr_ext["weight"].abs()
    va_ext["abs_weight"] = va_ext["weight"].abs()
    tr_ext["weight_missing"] = tr_ext["weight"].isna().astype(float)
    va_ext["weight_missing"] = va_ext["weight"].isna().astype(float)
    tr_ext["market_index_missing"] = tr_ext["market_index"].isna().astype(float)
    va_ext["market_index_missing"] = va_ext["market_index"].isna().astype(float)

    num_features = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "haversine_miles",
        "distance_ratio",
        "weight",
        "abs_weight",
        "weight_missing",
        "market_index",
        "market_index_missing",
        "quote_signal",
    ]
    shift_rows = []
    for col in num_features:
        t_vals = tr_ext[col].dropna().to_numpy(dtype=float)
        v_vals = va_ext[col].dropna().to_numpy(dtype=float)
        ks_stat, ks_p = ks_2samp(t_vals, v_vals)
        psi = compute_psi(t_vals, v_vals, bins=10)
        smd = (v_vals.mean() - t_vals.mean()) / max(np.sqrt(0.5 * (v_vals.var() + t_vals.var())), 1e-9)
        shift_rows.append({
            "feature": col,
            "train_mean": float(t_vals.mean()),
            "val_mean": float(v_vals.mean()),
            "smd": float(smd),
            "ks_stat": float(ks_stat),
            "ks_p": float(ks_p),
            "psi": float(psi),
        })
    shift_df = pd.DataFrame(shift_rows).sort_values("psi", ascending=False)
    print("\n--- Numeric feature shift (KS + PSI) ---")
    print(shift_df.round(5).to_string(index=False))

    print("\n--- Categorical feature shift (PSI + TVD) ---")
    for col in ["equipment", "pickup", "delivery"]:
        psi, tvd = compute_categorical_psi(train[col], val[col])
        print(f"  {col:12s}: PSI={psi:.5f}, TVD={tvd:.5f}")

    # Adversarial validation (excluding date, load_id, posted_rate)
    adv_num_all = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "haversine_miles", "distance_ratio", "weight", "market_index", "quote_signal"]
    adv_cat = ["equipment", "pickup", "delivery"]

    X_adv_all = pd.concat([train[adv_num_all + adv_cat], val[adv_num_all + adv_cat]], ignore_index=True)
    y_adv = np.concatenate([np.zeros(len(train), dtype=int), np.ones(len(val), dtype=int)])

    def run_adv(feat_cols_num: list[str], feat_cols_cat: list[str], use_hgb: bool = True) -> tuple[float, float, pd.DataFrame]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        aucs = []
        imp_list = []
        X_sub = X_adv_all[feat_cols_num + feat_cols_cat].copy()
        for col in feat_cols_cat:
            X_sub[col] = X_sub[col].astype("category")

        for tr_idx, va_idx in skf.split(X_sub, y_adv):
            X_tr, X_va = X_sub.iloc[tr_idx], X_sub.iloc[va_idx]
            y_tr, y_va = y_adv[tr_idx], y_adv[va_idx]
            if use_hgb:
                model = HistGradientBoostingClassifier(
                    max_iter=150,
                    max_depth=5,
                    learning_rate=0.08,
                    categorical_features=feat_cols_cat if feat_cols_cat else None,
                    random_state=RANDOM_SEED,
                )
            else:
                pre = ColumnTransformer(
                    [
                        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), feat_cols_num),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), feat_cols_cat),
                    ]
                )
                model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=500, random_state=RANDOM_SEED))])
            model.fit(X_tr, y_tr)
            preds = model.predict_proba(X_va)[:, 1]
            aucs.append(roc_auc_score(y_va, preds))
            if use_hgb:
                perm = permutation_importance(model, X_va, y_va, scoring="roc_auc", n_repeats=3, random_state=RANDOM_SEED)
                imp_list.append(perm.importances_mean)
        mean_auc = float(np.mean(aucs))
        std_auc = float(np.std(aucs))
        imp_df = pd.DataFrame()
        if imp_list:
            imp_df = pd.DataFrame({
                "feature": feat_cols_num + feat_cols_cat,
                "perm_importance": np.mean(imp_list, axis=0),
            }).sort_values("perm_importance", ascending=False)
        return mean_auc, std_auc, imp_df

    auc_all, std_all, imp_all = run_adv(adv_num_all, adv_cat, use_hgb=True)
    auc_lr, std_lr, _ = run_adv(adv_num_all, adv_cat, use_hgb=False)
    # Also run without market_index and without city/lat/lon to test non-market/non-geo shift
    auc_nomi, std_nomi, imp_nomi = run_adv(
        ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "haversine_miles", "distance_ratio", "weight", "quote_signal"],
        adv_cat,
        use_hgb=True,
    )
    auc_core, std_core, _ = run_adv(["distance", "weight", "quote_signal"], ["equipment"], use_hgb=True)

    print("\n--- Adversarial Validation (5-fold StratifiedKFold ROC-AUC) ---")
    print(f"  HGB (all non-date features):           AUC = {auc_all:.4f} +/- {std_all:.4f}")
    print(f"  LogisticReg (all non-date features):   AUC = {auc_lr:.4f} +/- {std_lr:.4f}")
    print(f"  HGB (excluding market_index):          AUC = {auc_nomi:.4f} +/- {std_nomi:.4f}")
    print(f"  HGB (distance, weight, quote, equip):  AUC = {auc_core:.4f} +/- {std_core:.4f}")
    print("\n  Top HGB permutation importances (all non-date features):")
    print(imp_all.head(10).round(5).to_string(index=False))

    return {
        "shift_table": shift_df.to_dict(orient="records"),
        "adv_auc_hgb_all": auc_all,
        "adv_auc_lr_all": auc_lr,
        "adv_auc_hgb_no_market_index": auc_nomi,
        "adv_auc_hgb_core_load_only": auc_core,
        "adv_importances": imp_all.to_dict(orient="records"),
    }


def make_figures(train: pd.DataFrame, val: pd.DataFrame, shift_summary: dict, out_dir: Path) -> None:
    """Generate clean diagnostic plots saved to reports/figures/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

    # 1. Target and log-target + rate/mile by equipment
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].hist(train[TARGET_COL], bins=60, color="#064A56", alpha=0.85)
    axes[0].set_title("posted_rate Distribution")
    axes[0].set_xlabel("posted_rate ($)")
    axes[0].set_ylabel("Count")

    axes[1].hist(train["log_rate"], bins=60, color="#0F766E", alpha=0.85)
    axes[1].set_title("log(posted_rate) Distribution")
    axes[1].set_xlabel("log(posted_rate)")

    eq_order = ["Reefer", "Flatbed", "Dry Van"]
    eq_data = [train.loc[train["equipment"] == eq, "rate_per_mile"].clip(upper=10).to_numpy() for eq in eq_order]
    axes[2].boxplot(eq_data, tick_labels=eq_order, showfliers=False)
    axes[2].set_title("Rate/Mile by Equipment (outliers hidden)")
    axes[2].set_ylabel("posted_rate / distance ($/mi)")
    fig.tight_layout()
    fig.savefig(out_dir / "01_target_and_log_target.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Temporal patterns: monthly rpm by equipment + market_index drift Jan-Dec
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for eq, grp in train.groupby("equipment"):
        m = grp.groupby("year_month")["rate_per_mile"].median()
        axes[0].plot(m.index, m.values, marker="o", label=eq)
    axes[0].set_title("Median Rate/Mile by Month & Equipment")
    axes[0].set_ylabel("Median $/mi")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend()

    dow_m = train.groupby(["dow_num", "day_of_week"])["rate_per_mile"].agg(["mean", "median"]).reset_index()
    axes[1].bar(dow_m["day_of_week"].str[:3], dow_m["median"], color="#064A56", alpha=0.85)
    axes[1].set_title("Median Rate/Mile by Day of Week")
    axes[1].set_ylabel("Median $/mi")

    tr_mi = train.groupby("year_month")["market_index"].mean()
    va_mi = val.groupby("year_month")["market_index"].mean()
    all_months = list(tr_mi.index) + list(va_mi.index)
    axes[2].plot(list(tr_mi.index), tr_mi.values, marker="o", color="#064A56", label="Train (Jan-Oct)")
    axes[2].plot(list(va_mi.index), va_mi.values, marker="s", color="#D97706", label="Validation (Nov-Dec)")
    axes[2].set_title("Monthly Mean market_index (Train -> Val)")
    axes[2].set_ylabel("Mean market_index")
    axes[2].set_xticks(range(len(all_months)))
    axes[2].set_xticklabels(all_months, rotation=45)
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "02_temporal_patterns.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Feature relationships & monthly signal stability
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sample = train.sample(n=min(6000, len(train)), random_state=RANDOM_SEED)
    for eq, color in [("Dry Van", "#1D4ED8"), ("Flatbed", "#D97706"), ("Reefer", "#059669")]:
        sub = sample[sample["equipment"] == eq]
        axes[0].scatter(sub["distance"], sub[TARGET_COL], s=8, alpha=0.35, color=color, label=eq)
    axes[0].set_title("posted_rate vs distance (6k sample)")
    axes[0].set_xlabel("distance (mi)")
    axes[0].set_ylabel("posted_rate ($)")
    axes[0].legend()

    dist_bins = [0, 100, 250, 500, 1000, 1500, 2500, 10000]
    db = train.assign(db=pd.cut(train["distance"], bins=dist_bins)).groupby("db", observed=False)["rate_per_mile"].median()
    axes[1].bar([str(x) for x in db.index], db.values, color="#0F766E")
    axes[1].set_title("Median Rate/Mile by Distance Bucket")
    axes[1].set_ylabel("Median $/mi")
    axes[1].tick_params(axis="x", rotation=35)

    # Monthly correlation of market_index and quote_signal with log residual
    eq_dummies = pd.get_dummies(train["equipment"], drop_first=True, dtype=float)
    X_ols = np.column_stack([np.ones(len(train)), np.log(train["distance"].to_numpy()), eq_dummies.to_numpy()])
    beta, *_ = np.linalg.lstsq(X_ols, train["log_rate"].to_numpy(), rcond=None)
    tr_r = train.assign(log_resid=train["log_rate"].to_numpy() - X_ols @ beta)
    m_mi = tr_r.groupby("year_month").apply(lambda g: g["market_index"].corr(g["log_resid"]), include_groups=False)
    m_qs = tr_r.groupby("year_month").apply(lambda g: g["quote_signal"].corr(g["log_resid"]), include_groups=False)
    axes[2].plot(m_mi.index, m_mi.values, marker="o", label="market_index vs log_resid", color="#064A56")
    axes[2].plot(m_qs.index, m_qs.values, marker="s", label="quote_signal vs log_resid", color="#DC2626")
    axes[2].axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    axes[2].set_title("Monthly Residual Correlation Stability")
    axes[2].set_ylabel("Pearson r with log_resid")
    axes[2].tick_params(axis="x", rotation=45)
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "03_feature_relationships.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Weight anomalies
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    w_clean = train["weight"].dropna()
    axes[0].hist(w_clean, bins=60, color="#334155", alpha=0.85)
    axes[0].axvline(0, color="#DC2626", linestyle="--", linewidth=1.2, label="0 lb")
    axes[0].axvline(-47500, color="#D97706", linestyle=":", linewidth=1.2, label="-47,500 cap")
    axes[0].axvline(47500, color="#D97706", linestyle=":", linewidth=1.2, label="+47,500 cap")
    axes[0].set_title("Train Weight Distribution (Negatives & Caps)")
    axes[0].set_xlabel("weight (lb)")
    axes[0].legend()

    tr_w = train.dropna(subset=["weight"]).copy()
    tr_w["abs_w_bin"] = pd.cut(tr_w["weight"].abs(), bins=[0, 15000, 30000, 40000, 47501], include_lowest=True)
    neg_g = tr_w[tr_w["weight"] < 0].groupby("abs_w_bin", observed=False)["rate_per_mile"].median()
    pos_g = tr_w[tr_w["weight"] >= 0].groupby("abs_w_bin", observed=False)["rate_per_mile"].median()
    x_pos = np.arange(len(neg_g))
    axes[1].bar(x_pos - 0.18, pos_g.values, width=0.36, label="weight >= 0", color="#064A56")
    axes[1].bar(x_pos + 0.18, neg_g.values, width=0.36, label="weight < 0 (binned by |weight|)", color="#DC2626")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([str(c) for c in neg_g.index], rotation=20)
    axes[1].set_title("Median Rate/Mile: Positive vs Negative Weight")
    axes[1].set_ylabel("Median $/mi")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "04_weight_analysis.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Distance anomalies
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    axes[0].scatter(train["haversine_miles"], train["distance"], s=6, alpha=0.25, color="#064A56", label="Train")
    axes[0].scatter(val["haversine_miles"], val["distance"], s=8, alpha=0.35, color="#D97706", label="Validation")
    lim = max(train["haversine_miles"].max(), val["haversine_miles"].max())
    axes[0].plot([0, lim], [0, lim], "k--", linewidth=1, label="1.0x (haversine)")
    axes[0].plot([0, lim], [0, 1.18 * lim], "r:", linewidth=1, label="1.18x")
    axes[0].set_title("Reported distance vs Haversine miles")
    axes[0].set_xlabel("Haversine distance (mi)")
    axes[0].set_ylabel("Reported distance (mi)")
    axes[0].legend()

    tr_norm = train[(train["distance_ratio"] >= 1.0) & (train["distance_ratio"] <= 1.5)]
    tr_anom = train[train["distance_ratio"] > 2.0].copy()
    tr_anom["rate_per_hav"] = tr_anom[TARGET_COL] / tr_anom["haversine_miles"]
    axes[1].boxplot(
        [
            tr_norm["rate_per_mile"].clip(upper=10),
            tr_anom["rate_per_mile"].clip(upper=10),
            tr_anom["rate_per_hav"].clip(upper=20),
        ],
        tick_labels=["Normal\nrate/dist", "Anom (ratio>2)\nrate/dist", "Anom (ratio>2)\nrate/haversine"],
        showfliers=False,
    )
    axes[1].set_title("Does posted_rate Track distance or haversine?")
    axes[1].set_ylabel("Rate per mile ($/mi)")
    fig.tight_layout()
    fig.savefig(out_dir / "05_distance_anomalies.png", bbox_inches="tight")
    plt.close(fig)

    # 6. Train vs Val shift
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].hist(train["market_index"].dropna(), bins=40, density=True, alpha=0.55, color="#064A56", label="Train (Jan-Oct)")
    axes[0].hist(val["market_index"].dropna(), bins=40, density=True, alpha=0.55, color="#D97706", label="Validation (Nov-Dec)")
    axes[0].set_title("market_index Density Shift (Train vs Validation)")
    axes[0].set_xlabel("market_index")
    axes[0].legend()

    imp_df = pd.DataFrame(shift_summary["adv_importances"]).head(10).iloc[::-1]
    axes[1].barh(imp_df["feature"], imp_df["perm_importance"], color="#0F766E")
    axes[1].set_title(f"Adversarial Validation Top Importances (AUC={shift_summary['adv_auc_hgb_all']:.3f})")
    axes[1].set_xlabel("Permutation ROC-AUC Importance")
    fig.tight_layout()
    fig.savefig(out_dir / "06_shift_and_cities.png", bbox_inches="tight")
    plt.close(fig)


def run_eda() -> None:
    """Execute full quantitative EDA and save figures + JSON summary."""
    train = add_derived_columns(load_train_test())
    val = add_derived_columns(load_validation())
    dec = load_december_inputs()

    s1 = section_1_schema_quality(train, val)
    s2 = section_2_confirm_facts(train, val, dec)
    s3 = section_3_target_analysis(train)
    s4 = section_4_relationships(train, val)
    s5 = section_5_weight_analysis(train, val)
    s6 = section_6_distance_anomalies(train, val)
    s7 = section_7_cities_and_lanes(train, val, dec)
    s8 = section_8_train_val_shift(train, val)

    make_figures(train, val, s8, FIGURES_DIR)
    print(f"\nSaved 6 figures to {FIGURES_DIR}")

    summary = {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5, "s6": s6, "s7": s7, "s8": s8}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)


if __name__ == "__main__":
    run_eda()
