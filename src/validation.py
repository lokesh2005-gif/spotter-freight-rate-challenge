"""Validation framework, metric suite, fold schedule, and baseline benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.cleaning import DataCleaner
from src.config import DATE_COL, FIGURES_DIR, RANDOM_SEED, REPORTS_DIR, TARGET_COL
from src.data import load_train_test, load_validation
from src.features import FeatureEngineer

SELECTION_METRIC = "mape"

HOLDOUT_START = pd.Timestamp("2025-09-01")
HOLDOUT_END = pd.Timestamp("2025-10-31")
GAP_DAYS = 3

TEMPORAL_FOLD_MONTHS = [
    ("temporal_fold_1_may", pd.Timestamp("2025-05-01"), pd.Timestamp("2025-05-31")),
    ("temporal_fold_2_jun", pd.Timestamp("2025-06-01"), pd.Timestamp("2025-06-30")),
    ("temporal_fold_3_jul", pd.Timestamp("2025-07-01"), pd.Timestamp("2025-07-31")),
    ("temporal_fold_4_aug", pd.Timestamp("2025-08-01"), pd.Timestamp("2025-08-31")),
]

LINEAR_CORE_FEATURES = [
    "log_distance",
    "distance",
    "eq_dry_van",
    "eq_flatbed",
    "eq_reefer",
    "weight_clean",
    "weight_is_missing",
    "market_index",
    "market_index_missing",
    "month_sin",
    "month_cos",
]


@dataclass(frozen=True)
class FoldSplit:
    """Container describing a single train/test split."""

    name: str
    scheme: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    gap_days: int
    held_out_cities: str = ""


def compute_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute full regression metric suite on dollar-scale rates."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.maximum(np.asarray(y_pred, dtype=float), 1e-6)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    mape = float(np.mean(np.abs(yt - yp) / np.maximum(np.abs(yt), 1e-6)) * 100.0)
    smape = float(np.mean(2.0 * np.abs(yt - yp) / np.maximum(np.abs(yt) + np.abs(yp), 1e-6)) * 100.0)
    wape = float(np.sum(np.abs(yt - yp)) / np.maximum(np.sum(np.abs(yt)), 1e-6) * 100.0)
    r2 = float(r2_score(yt, yp))
    rmsle = float(np.sqrt(np.mean((np.log1p(yt) - np.log1p(yp)) ** 2)))
    return {
        "n": int(len(yt)),
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "smape": smape,
        "wape": wape,
        "r2": r2,
        "rmsle": rmsle,
    }


def get_dev_and_holdout_masks(df: pd.DataFrame, gap_days: int = GAP_DAYS) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks for development window (<=Aug minus gap) and final holdout (Sep-Oct)."""
    dates = pd.to_datetime(df[DATE_COL])
    dev_cutoff = HOLDOUT_START - pd.Timedelta(days=gap_days + 1)
    dev_mask = (dates <= dev_cutoff).to_numpy()
    holdout_mask = ((dates >= HOLDOUT_START) & (dates <= HOLDOUT_END)).to_numpy()
    return dev_mask, holdout_mask


def build_temporal_folds(df: pd.DataFrame, gap_days: int = GAP_DAYS) -> list[FoldSplit]:
    """Build expanding-window forward-chaining CV folds strictly before the Sep-Oct holdout."""
    dates = pd.to_datetime(df[DATE_COL])
    folds: list[FoldSplit] = []
    for name, test_start, test_end in TEMPORAL_FOLD_MONTHS:
        train_end = test_start - pd.Timedelta(days=gap_days + 1)
        tr_mask = (dates <= train_end).to_numpy()
        te_mask = ((dates >= test_start) & (dates <= test_end)).to_numpy()
        tr_idx = np.flatnonzero(tr_mask)
        te_idx = np.flatnonzero(te_mask)
        folds.append(
            FoldSplit(
                name=name,
                scheme="temporal_expanding",
                train_idx=tr_idx,
                test_idx=te_idx,
                train_start=str(dates.iloc[tr_idx].min().date()),
                train_end=str(dates.iloc[tr_idx].max().date()),
                test_start=str(dates.iloc[te_idx].min().date()),
                test_end=str(dates.iloc[te_idx].max().date()),
                gap_days=gap_days,
            )
        )
    return folds


def build_city_holdout_folds(
    df: pd.DataFrame,
    n_folds: int = 4,
    cities_per_fold: int = 8,
    gap_days: int = GAP_DAYS,
    random_state: int = RANDOM_SEED,
) -> list[FoldSplit]:
    """Build city-group holdout folds on the development window (mimics 8 unseen val cities)."""
    dev_mask, _ = get_dev_and_holdout_masks(df, gap_days=gap_days)
    dev_df = df.loc[dev_mask]
    dates = pd.to_datetime(df[DATE_COL])

    all_cities = sorted(set(dev_df["pickup"]) | set(dev_df["delivery"]))
    rng = np.random.default_rng(random_state)
    shuffled = list(rng.permutation(all_cities))

    folds: list[FoldSplit] = []
    for k in range(n_folds):
        held_cities = sorted(shuffled[k * cities_per_fold : (k + 1) * cities_per_fold])
        held_set = set(held_cities)
        in_held = df["pickup"].isin(held_set) | df["delivery"].isin(held_set)
        tr_mask = dev_mask & (~in_held.to_numpy())
        te_mask = dev_mask & in_held.to_numpy()
        tr_idx = np.flatnonzero(tr_mask)
        te_idx = np.flatnonzero(te_mask)
        folds.append(
            FoldSplit(
                name=f"city_holdout_fold_{k + 1}",
                scheme="city_group_holdout",
                train_idx=tr_idx,
                test_idx=te_idx,
                train_start=str(dates.iloc[tr_idx].min().date()),
                train_end=str(dates.iloc[tr_idx].max().date()),
                test_start=str(dates.iloc[te_idx].min().date()),
                test_end=str(dates.iloc[te_idx].max().date()),
                gap_days=0,
                held_out_cities=", ".join(held_cities),
            )
        )
    return folds


def fit_predict_baseline(
    model_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> np.ndarray:
    """Fit a simple baseline strictly on train_df and predict dollar-scale posted_rate on test_df."""
    if model_name == "baseline_global_rpm":
        global_rpm = float((train_df[TARGET_COL] / train_df["distance"]).mean())
        return global_rpm * test_df["distance"].to_numpy(dtype=float)

    if model_name == "baseline_equip_rpm":
        global_rpm = float((train_df[TARGET_COL] / train_df["distance"]).mean())
        equip_rpm = (train_df[TARGET_COL] / train_df["distance"]).groupby(train_df["equipment"]).mean().to_dict()
        rates = test_df["equipment"].map(equip_rpm).fillna(global_rpm).to_numpy(dtype=float)
        return rates * test_df["distance"].to_numpy(dtype=float)

    if model_name == "baseline_ridge_log":
        prep = Pipeline(
            [
                ("cleaner", DataCleaner()),
                ("features", FeatureEngineer(include_target_encoding=False)),
            ]
        )
        X_tr = prep.fit_transform(train_df, train_df[TARGET_COL])[LINEAR_CORE_FEATURES]
        X_te = prep.transform(test_df)[LINEAR_CORE_FEATURES]
        y_tr_log = np.log(train_df[TARGET_COL].to_numpy(dtype=float))

        reg = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0, random_state=RANDOM_SEED))])
        reg.fit(X_tr, y_tr_log)
        return np.exp(reg.predict(X_te))

    raise ValueError(f"Unknown baseline model: {model_name}")


def evaluate_baseline_on_folds(
    df: pd.DataFrame,
    folds: list[FoldSplit],
    model_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate baseline models across folds and compute overall OOF & subgroup breakdowns."""
    metric_rows: list[dict[str, object]] = []
    breakdown_rows: list[dict[str, object]] = []

    dist_bins = [0, 250, 500, 1000, 1500, 2500, 10000]
    dist_labels = ["<=250", "250-500", "500-1000", "1000-1500", "1500-2500", ">2500"]

    for model_name in model_names:
        oof_y_true: list[np.ndarray] = []
        oof_y_pred: list[np.ndarray] = []
        oof_indices: list[np.ndarray] = []

        for fold in folds:
            tr_df = df.iloc[fold.train_idx]
            te_df = df.iloc[fold.test_idx]
            preds = fit_predict_baseline(model_name, tr_df, te_df)
            y_true = te_df[TARGET_COL].to_numpy(dtype=float)

            m = compute_metrics(y_true, preds)
            metric_rows.append(
                {
                    "model": model_name,
                    "scheme": fold.scheme,
                    "fold": fold.name,
                    "train_n": len(tr_df),
                    "test_n": len(te_df),
                    **m,
                }
            )
            oof_y_true.append(y_true)
            oof_y_pred.append(preds)
            oof_indices.append(fold.test_idx)

        all_yt = np.concatenate(oof_y_true)
        all_yp = np.concatenate(oof_y_pred)
        all_idx = np.concatenate(oof_indices)
        overall_m = compute_metrics(all_yt, all_yp)
        metric_rows.append(
            {
                "model": model_name,
                "scheme": folds[0].scheme,
                "fold": "OVERALL_OOF",
                "train_n": int(np.mean([len(f.train_idx) for f in folds])),
                "test_n": len(all_yt),
                **overall_m,
            }
        )

        # Breakdowns by equipment, distance bucket, and month
        oof_df = df.iloc[all_idx].copy()
        oof_df["y_true"] = all_yt
        oof_df["y_pred"] = all_yp
        oof_df["dist_bucket"] = pd.cut(oof_df["distance"], bins=dist_bins, labels=dist_labels).astype(str)
        oof_df["month"] = pd.to_datetime(oof_df[DATE_COL]).dt.to_period("M").astype(str)

        for group_col in ["equipment", "dist_bucket", "month"]:
            for group_val, grp in oof_df.groupby(group_col, observed=False):
                gm = compute_metrics(grp["y_true"], grp["y_pred"])
                breakdown_rows.append(
                    {
                        "model": model_name,
                        "scheme": folds[0].scheme,
                        "group_type": group_col,
                        "group_value": str(group_val),
                        **gm,
                    }
                )

    return pd.DataFrame(metric_rows), pd.DataFrame(breakdown_rows)


def build_fold_schedule_table(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    temporal_folds: list[FoldSplit],
    city_folds: list[FoldSplit],
) -> pd.DataFrame:
    """Create a complete table of all CV folds, the sealed final holdout, and external validation."""
    rows: list[dict[str, object]] = []
    for f in temporal_folds + city_folds:
        rows.append(
            {
                "scheme": f.scheme,
                "fold": f.name,
                "train_start": f.train_start,
                "train_end": f.train_end,
                "gap_days": f.gap_days,
                "test_start": f.test_start,
                "test_end": f.test_end,
                "train_rows": len(f.train_idx),
                "test_rows": len(f.test_idx),
                "held_out_cities": f.held_out_cities,
            }
        )

    dev_mask, holdout_mask = get_dev_and_holdout_masks(train_df)
    dates_tr = pd.to_datetime(train_df[DATE_COL])
    rows.append(
        {
            "scheme": "final_holdout_sealed",
            "fold": "final_holdout_sep_oct",
            "train_start": str(dates_tr[dev_mask].min().date()),
            "train_end": str(dates_tr[dev_mask].max().date()),
            "gap_days": GAP_DAYS,
            "test_start": str(dates_tr[holdout_mask].min().date()),
            "test_end": str(dates_tr[holdout_mask].max().date()),
            "train_rows": int(dev_mask.sum()),
            "test_rows": int(holdout_mask.sum()),
            "held_out_cities": "(sealed until Phase 5 final selection)",
        }
    )

    dates_va = pd.to_datetime(val_df[DATE_COL])
    rows.append(
        {
            "scheme": "submission_unlabeled",
            "fold": "validation_nov_dec",
            "train_start": str(dates_tr.min().date()),
            "train_end": str(dates_tr.max().date()),
            "gap_days": 0,
            "test_start": str(dates_va.min().date()),
            "test_end": str(dates_va.max().date()),
            "train_rows": len(train_df),
            "test_rows": len(val_df),
            "held_out_cities": "8 validation-only cities (1,447 rows)",
        }
    )
    return pd.DataFrame(rows)


def plot_fold_diagram(
    temporal_folds: list[FoldSplit],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a visual timeline of expanding-window folds, gap, sealed holdout, and validation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dev_mask, holdout_mask = get_dev_and_holdout_masks(train_df)
    dates_tr = pd.to_datetime(train_df[DATE_COL])
    dates_va = pd.to_datetime(val_df[DATE_COL])

    entries = []
    for f in temporal_folds:
        entries.append(
            (
                f.name.replace("temporal_", "").replace("_", " ").title(),
                pd.Timestamp(f.train_start),
                pd.Timestamp(f.train_end),
                pd.Timestamp(f.test_start),
                pd.Timestamp(f.test_end),
                "#0F766E",
                "CV Validation Month",
            )
        )
    entries.append(
        (
            "Final Holdout (Sealed)",
            dates_tr[dev_mask].min(),
            dates_tr[dev_mask].max(),
            dates_tr[holdout_mask].min(),
            dates_tr[holdout_mask].max(),
            "#D97706",
            "Sealed Holdout (Sep-Oct)",
        )
    )
    entries.append(
        (
            "Submission (Unlabeled)",
            dates_tr.min(),
            dates_tr.max(),
            dates_va.min(),
            dates_va.max(),
            "#DC2626",
            "Unlabeled Validation (Nov-Dec)",
        )
    )

    fig, ax = plt.subplots(figsize=(12.5, 4.8), dpi=160)
    y_positions = np.arange(len(entries))[::-1]
    seen_labels: set[str] = set()

    for y, (label, tr_s, tr_e, te_s, te_e, te_color, te_legend) in zip(y_positions, entries):
        tr_width = (tr_e - tr_s).days + 1
        te_width = (te_e - te_s).days + 1
        tr_lbl = "Training Window" if "Training Window" not in seen_labels else None
        seen_labels.add("Training Window")
        ax.barh(y, tr_width, left=mdates.date2num(tr_s), height=0.55, color="#064A56", alpha=0.88, label=tr_lbl)

        gap_days = (te_s - tr_e).days - 1
        if gap_days > 0:
            gap_lbl = f"{gap_days}-Day Embargo Gap" if "gap" not in seen_labels else None
            seen_labels.add("gap")
            ax.barh(
                y,
                gap_days,
                left=mdates.date2num(tr_e + pd.Timedelta(days=1)),
                height=0.55,
                color="#94A3B8",
                hatch="///",
                label=gap_lbl,
            )

        lbl = te_legend if te_legend not in seen_labels else None
        seen_labels.add(te_legend)
        ax.barh(y, te_width, left=mdates.date2num(te_s), height=0.55, color=te_color, alpha=0.9, label=lbl)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([e[0] for e in entries])
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_title("Time-Based Validation Scheme (Expanding Window + 3-Day Gap + Sealed Sep-Oct Holdout)", loc="left", fontweight="bold")
    ax.set_xlabel("Load Date (2025)")
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.15), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_phase4_baselines() -> None:
    """Run expanding-window temporal CV and city-group holdout baselines and save artifacts."""
    train_df = load_train_test()
    val_df = load_validation()

    temporal_folds = build_temporal_folds(train_df)
    city_folds = build_city_holdout_folds(train_df)
    models = ["baseline_global_rpm", "baseline_equip_rpm", "baseline_ridge_log"]

    temp_metrics, temp_breakdowns = evaluate_baseline_on_folds(train_df, temporal_folds, models)
    city_metrics, city_breakdowns = evaluate_baseline_on_folds(train_df, city_folds, models)

    all_metrics = pd.concat([temp_metrics, city_metrics], ignore_index=True)
    all_breakdowns = pd.concat([temp_breakdowns, city_breakdowns], ignore_index=True)
    fold_table = build_fold_schedule_table(train_df, val_df, temporal_folds, city_folds)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    all_metrics.to_csv(REPORTS_DIR / "baseline_metrics.csv", index=False)
    all_breakdowns.to_csv(REPORTS_DIR / "baseline_breakdowns.csv", index=False)
    fold_table.to_csv(REPORTS_DIR / "validation_folds.csv", index=False)
    plot_fold_diagram(temporal_folds, train_df, val_df, FIGURES_DIR / "07_validation_folds.png")

    print("=== VALIDATION FOLD SCHEDULE ===")
    print(fold_table.to_string(index=False))

    print("\n=== OVERALL OOF BASELINE METRICS (FINAL HOLDOUT UNTOUCHED) ===")
    oof_view = all_metrics[all_metrics["fold"] == "OVERALL_OOF"][
        ["scheme", "model", "test_n", "mae", "rmse", "mape", "smape", "wape", "r2", "rmsle"]
    ]
    print(oof_view.round(4).to_string(index=False))

    print("\n=== TEMPORAL PER-FOLD METRICS ===")
    temp_view = all_metrics[(all_metrics["scheme"] == "temporal_expanding") & (all_metrics["fold"] != "OVERALL_OOF")][
        ["model", "fold", "mae", "rmse", "mape", "smape", "wape", "r2"]
    ]
    print(temp_view.round(4).to_string(index=False))

    print("\n=== TEMPORAL BREAKDOWNS FOR baseline_ridge_log ===")
    ridge_bd = all_breakdowns[(all_breakdowns["scheme"] == "temporal_expanding") & (all_breakdowns["model"] == "baseline_ridge_log")]
    print(ridge_bd[["group_type", "group_value", "n", "mae", "rmse", "mape", "wape", "r2"]].round(4).to_string(index=False))


if __name__ == "__main__":
    run_phase4_baselines()
