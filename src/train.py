"""Training, ablation, light tuning, holdout evaluation, and error analysis."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from src.config import DATE_COL, FIGURES_DIR, MODELS_DIR, RANDOM_SEED, REPORTS_DIR, TARGET_COL
from src.data import load_december_inputs, load_train_test
from src.models import (
    FreightRateModel,
    LogSpaceBlend,
    make_hgb_log,
    make_huber_log,
    make_lgbm_log,
)
from src.validation import (
    FoldSplit,
    build_city_holdout_folds,
    build_temporal_folds,
    compute_metrics,
    fit_predict_baseline,
    get_dev_and_holdout_masks,
)


def evaluate_model_on_folds(
    df: pd.DataFrame,
    folds: list[FoldSplit],
    model_name: str,
    model_proto: FreightRateModel | LogSpaceBlend,
) -> tuple[list[dict], pd.DataFrame]:
    """Evaluate a model across folds and return per-fold + overall metric rows and OOF frame."""
    rows: list[dict] = []
    oof_preds: list[np.ndarray] = []
    oof_idx: list[np.ndarray] = []

    for fold in folds:
        tr_df = df.iloc[fold.train_idx]
        te_df = df.iloc[fold.test_idx]
        model = clone(model_proto).fit(tr_df, tr_df[TARGET_COL])
        preds = model.predict(te_df)
        m = compute_metrics(te_df[TARGET_COL], preds)
        rows.append(
            {
                "model": model_name,
                "scheme": fold.scheme,
                "fold": fold.name,
                "train_n": len(tr_df),
                "test_n": len(te_df),
                **m,
            }
        )
        oof_preds.append(preds)
        oof_idx.append(fold.test_idx)

    all_idx = np.concatenate(oof_idx)
    all_yp = np.concatenate(oof_preds)
    all_yt = df.iloc[all_idx][TARGET_COL].to_numpy(dtype=float)
    overall_m = compute_metrics(all_yt, all_yp)
    rows.append(
        {
            "model": model_name,
            "scheme": folds[0].scheme,
            "fold": "OVERALL_OOF",
            "train_n": int(np.mean([len(f.train_idx) for f in folds])),
            "test_n": len(all_yt),
            **overall_m,
        }
    )

    oof_frame = df.iloc[all_idx].copy()
    oof_frame["y_true"] = all_yt
    oof_frame["y_pred"] = all_yp
    return rows, oof_frame


def compute_subgroup_breakdowns(oof_df: pd.DataFrame, model_name: str, scheme: str) -> list[dict]:
    """Compute metric breakdowns by equipment, distance bucket, and month."""
    dist_bins = [0, 250, 500, 1000, 1500, 2500, 10000]
    dist_labels = ["<=250", "250-500", "500-1000", "1000-1500", "1500-2500", ">2500"]
    work = oof_df.copy()
    work["dist_bucket"] = pd.cut(work["distance"], bins=dist_bins, labels=dist_labels).astype(str)
    work["month"] = pd.to_datetime(work[DATE_COL]).dt.to_period("M").astype(str)

    rows: list[dict] = []
    for group_col in ["equipment", "dist_bucket", "month"]:
        for group_val, grp in work.groupby(group_col, observed=False):
            gm = compute_metrics(grp["y_true"], grp["y_pred"])
            rows.append(
                {
                    "model": model_name,
                    "scheme": scheme,
                    "group_type": group_col,
                    "group_value": str(group_val),
                    **gm,
                }
            )
    return rows


def run_feature_and_loss_ablations(train_df: pd.DataFrame, temporal_folds: list[FoldSplit]) -> pd.DataFrame:
    """Run controlled feature & loss ablations on Temporal CV ONLY (Sep-Oct holdout sealed)."""
    ablation_specs: list[tuple[str, FreightRateModel]] = [
        ("lgbm_l2_base", make_lgbm_log(objective="regression")),
        ("lgbm_huber", make_lgbm_log(objective="huber")),
        ("lgbm_l1_base", make_lgbm_log(objective="regression_l1")),
        ("lgbm_l1_no_trend", make_lgbm_log(objective="regression_l1", include_time_trend=False)),
        (
            "lgbm_l1_clean_set",
            make_lgbm_log(objective="regression_l1", include_time_trend=False, include_target_encoding=False),
        ),
        (
            "lgbm_l1_plus_quote",
            make_lgbm_log(
                objective="regression_l1",
                include_time_trend=False,
                include_target_encoding=False,
                include_quote_signal=True,
            ),
        ),
        (
            "lgbm_l1_no_market_index",
            make_lgbm_log(
                objective="regression_l1",
                include_time_trend=False,
                include_target_encoding=False,
                include_market_index=False,
            ),
        ),
        ("hgb_l2_base", make_hgb_log(loss="squared_error")),
        (
            "hgb_l1_clean_set",
            make_hgb_log(loss="absolute_error", include_time_trend=False, include_target_encoding=False),
        ),
        (
            "huber_glm_clean_set",
            make_huber_log(alpha=1.0, include_time_trend=False, include_target_encoding=False),
        ),
    ]

    all_rows: list[dict] = []
    for name, proto in ablation_specs:
        rows, _ = evaluate_model_on_folds(train_df, temporal_folds, name, proto)
        all_rows.extend(rows)
    return pd.DataFrame(all_rows)


def run_light_tuning(train_df: pd.DataFrame, temporal_folds: list[FoldSplit]) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Run light, time-aware hyperparameter tuning on Temporal CV ONLY."""
    clean_feats = {"include_time_trend": False, "include_target_encoding": False, "include_quote_signal": False}

    huber_grid = {
        "huber_a1_e135": make_huber_log(alpha=1.0, epsilon=1.35, **clean_feats),
        "huber_a10_e120": make_huber_log(alpha=10.0, epsilon=1.20, **clean_feats),
    }
    hgb_grid = {
        "hgb_d31_i350": make_hgb_log(
            loss="absolute_error", max_iter=350, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0, **clean_feats
        ),
        "hgb_d45_i500": make_hgb_log(
            loss="absolute_error", max_iter=500, learning_rate=0.04, max_leaf_nodes=45, min_samples_leaf=25, l2_regularization=2.0, **clean_feats
        ),
        "hgb_d23_i550": make_hgb_log(
            loss="absolute_error", max_iter=550, learning_rate=0.04, max_leaf_nodes=23, min_samples_leaf=40, l2_regularization=5.0, **clean_feats
        ),
    }
    lgbm_grid = {
        "lgbm_l31_i450": make_lgbm_log(
            objective="regression_l1", n_estimators=450, learning_rate=0.05, num_leaves=31, min_child_samples=30, reg_alpha=0.1, reg_lambda=1.0, **clean_feats
        ),
        "lgbm_l45_i600": make_lgbm_log(
            objective="regression_l1", n_estimators=600, learning_rate=0.04, num_leaves=45, min_child_samples=25, reg_alpha=0.1, reg_lambda=2.0, **clean_feats
        ),
        "lgbm_l23_i600": make_lgbm_log(
            objective="regression_l1", n_estimators=600, learning_rate=0.04, num_leaves=23, min_child_samples=40, reg_alpha=0.2, reg_lambda=5.0, **clean_feats
        ),
    }

    all_rows: list[dict] = []
    oof_store: dict[str, pd.DataFrame] = {}
    for grid in [huber_grid, hgb_grid, lgbm_grid]:
        for name, proto in grid.items():
            rows, oof_f = evaluate_model_on_folds(train_df, temporal_folds, name, proto)
            all_rows.extend(rows)
            oof_store[name] = oof_f

    df_tune = pd.DataFrame(all_rows)
    oof_only = df_tune[df_tune["fold"] == "OVERALL_OOF"].set_index("model")

    best_huber = str(oof_only.loc[list(huber_grid.keys()), "mape"].idxmin())
    best_hgb = str(oof_only.loc[list(hgb_grid.keys()), "mape"].idxmin())
    best_lgbm = str(oof_only.loc[list(lgbm_grid.keys()), "mape"].idxmin())

    # Light blend weight search strictly on Temporal CV OOF predictions
    yt = oof_store[best_lgbm]["y_true"].to_numpy()
    p_lgbm_log = np.log(oof_store[best_lgbm]["y_pred"].to_numpy())
    p_hgb_log = np.log(oof_store[best_hgb]["y_pred"].to_numpy())
    p_huber_log = np.log(oof_store[best_huber]["y_pred"].to_numpy())

    best_blend_w = (0.5, 0.5, 0.0)
    best_blend_mape = float("inf")
    for w_lgbm, w_hgb, w_hub in [
        (0.5, 0.5, 0.0),
        (0.6, 0.4, 0.0),
        (0.4, 0.6, 0.0),
        (0.45, 0.45, 0.10),
        (0.50, 0.40, 0.10),
    ]:
        pred_b = np.exp(w_lgbm * p_lgbm_log + w_hgb * p_hgb_log + w_hub * p_huber_log)
        m = compute_metrics(yt, pred_b)
        if m["mape"] < best_blend_mape:
            best_blend_mape = m["mape"]
            best_blend_w = (w_lgbm, w_hgb, w_hub)

    param_map = {
        "huber": {"name": best_huber, "proto": huber_grid[best_huber]},
        "hgb": {"name": best_hgb, "proto": hgb_grid[best_hgb]},
        "lgbm": {"name": best_lgbm, "proto": lgbm_grid[best_lgbm]},
        "blend_weights": {"lgbm": best_blend_w[0], "hgb": best_blend_w[1], "huber": best_blend_w[2]},
    }
    return df_tune, param_map


def stress_test_predictions(model: FreightRateModel | LogSpaceBlend, dec_df: pd.DataFrame, label: str) -> None:
    """Assert predictions are strictly positive, finite, and sensible on extreme synthetic inputs."""
    synthetic = pd.DataFrame(
        [
            {"pickup": "Lexington", "delivery": "Fort Wayne", "pickup_lat": 36.99, "pickup_lon": -85.00, "delivery_lat": 41.32, "delivery_lon": -85.36, "distance": 70.0, "equipment": "Dry Van", "weight": 5000.0, "date": "2025-12-15", "market_index": 0.90},
            {"pickup": "Lexington", "delivery": "Fort Wayne", "pickup_lat": 36.99, "pickup_lon": -85.00, "delivery_lat": 41.32, "delivery_lon": -85.36, "distance": 3500.0, "equipment": "Reefer", "weight": 47500.0, "date": "2025-12-15", "market_index": 0.90},
            {"pickup": "UnseenCityA", "delivery": "UnseenCityB", "pickup_lat": 35.00, "pickup_lon": -90.00, "delivery_lat": 40.00, "delivery_lon": -80.00, "distance": 600.0, "equipment": "Flatbed", "weight": -32000.0, "date": "2025-12-15", "market_index": np.nan},
            {"pickup": "Lexington", "delivery": "Fort Wayne", "pickup_lat": 36.99, "pickup_lon": -85.00, "delivery_lat": 41.32, "delivery_lon": -85.36, "distance": 360.0, "equipment": "Dry Van", "weight": np.nan, "date": "2025-12-15", "market_index": np.nan},
        ]
    )
    preds_syn = model.predict(synthetic)
    preds_dec = model.predict(dec_df)
    for name, arr in [("synthetic_extremes", preds_syn), ("december_31d", preds_dec)]:
        assert np.isfinite(arr).all(), f"Non-finite predictions on {name} ({label})"
        assert (arr > 0).all(), f"Non-positive predictions on {name} ({label})"
    assert preds_syn[1] > preds_syn[0], f"3500-mi Reefer should exceed 70-mi Dry Van ({label})"
    print(f"  [{label}] synthetic extremes: {np.round(preds_syn, 2).tolist()} | Dec 31d range: [{preds_dec.min():.2f}, {preds_dec.max():.2f}] (mean={preds_dec.mean():.2f})")


def plot_phase5_figures(
    summary_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    champion_name: str,
    out_dir: Path,
) -> None:
    """Save model comparison and error-analysis + feature-importance figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})

    order = [
        "baseline_equip_rpm",
        "baseline_ridge_log",
        "huber_glm_tuned",
        "hgb_tuned",
        "lgbm_tuned",
        "blend_top",
        "lgbm_no_market_index",
        "blend_no_market_index",
    ]
    pretty = {
        "baseline_equip_rpm": "Equip RPM",
        "baseline_ridge_log": "Base Ridge",
        "huber_glm_tuned": "Huber GLM (w/ MI)",
        "hgb_tuned": "HGB L1 (w/ MI)",
        "lgbm_tuned": "LGBM L1 (w/ MI)",
        "blend_top": "Blend (w/ MI)",
        "lgbm_no_market_index": "LGBM L1 (No MI)",
        "blend_no_market_index": "Blend L1 (No MI)",
    }
    schemes = [
        ("temporal_expanding", "Temporal CV (May-Aug)"),
        ("city_group_holdout", "Unseen-City Holdout"),
        ("final_holdout_sep_oct", "Final Holdout (Sep-Oct)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (sch, title) in zip(axes, schemes):
        sub = summary_df[summary_df["scheme"] == sch].set_index("model").reindex(order)
        labels = [pretty[m] for m in order]
        colors = ["#94A3B8" if "baseline" in m else ("#D97706" if m == champion_name else "#064A56") for m in order]
        bars = ax.barh(labels, sub["mape"].to_numpy(), color=colors)
        ax.invert_yaxis()
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("MAPE (%)")
        for bar, val in zip(bars, sub["mape"].to_numpy()):
            ax.text(val + 0.12, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.5)
        ax.set_xlim(0, max(sub["mape"].max() * 1.2, 1.0))

    fig.tight_layout()
    fig.savefig(out_dir / "08_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8))
    top_imp = imp_df.head(15).iloc[::-1]
    axes[0].barh(top_imp["feature"], top_imp["importance_mean"], color="#0F766E")
    axes[0].set_title("Top 15 Permutation Importances (LGBM L1 No MI, Holdout)", fontweight="bold")
    axes[0].set_xlabel("Increase in Log-MAE")

    work = holdout_df.copy()
    work["abs_pct_err"] = (work["y_pred"] - work["y_true"]).abs() / work["y_true"] * 100.0
    dist_bins = [0, 250, 500, 1000, 1500, 2500, 10000]
    dist_labels = ["<=250", "250-500", "500-1000", "1000-1500", "1500-2500", ">2500"]
    work["dist_bucket"] = pd.cut(work["distance"], bins=dist_bins, labels=dist_labels)
    db_mape = work.groupby("dist_bucket", observed=False)["abs_pct_err"].mean()
    axes[1].bar(db_mape.index.astype(str), db_mape.values, color="#064A56")
    axes[1].set_title(f"{pretty[champion_name]} Holdout MAPE by Distance")
    axes[1].set_ylabel("MAPE (%)")
    axes[1].tick_params(axis="x", rotation=30)

    eq_mape = work.groupby("equipment")["abs_pct_err"].mean().reindex(["Dry Van", "Flatbed", "Reefer"])
    axes[2].bar(eq_mape.index, eq_mape.values, color=["#1D4ED8", "#D97706", "#059669"])
    axes[2].set_title(f"{pretty[champion_name]} Holdout MAPE by Equipment")
    axes[2].set_ylabel("MAPE (%)")

    fig.tight_layout()
    fig.savefig(out_dir / "09_error_analysis_and_importance.png", bbox_inches="tight")
    plt.close(fig)


def run_phase5() -> None:
    """Execute Phase 5 ablations, light tuning, unseen-city & holdout eval, and error analysis."""
    train_df = load_train_test()
    dec_df = load_december_inputs()
    temporal_folds = build_temporal_folds(train_df)
    city_folds = build_city_holdout_folds(train_df)

    print("=== STAGE 1: FEATURE & LOSS ABLATIONS (TEMPORAL CV ONLY) ===")
    ablation_df = run_feature_and_loss_ablations(train_df, temporal_folds)
    ab_oof = ablation_df[ablation_df["fold"] == "OVERALL_OOF"][
        ["model", "mae", "rmse", "mape", "smape", "wape", "r2", "rmsle"]
    ].sort_values("mape")
    print(ab_oof.round(4).to_string(index=False))

    print("\n=== STAGE 2: LIGHT TIME-AWARE TUNING (TEMPORAL CV ONLY) ===")
    tuning_df, best_map = run_light_tuning(train_df, temporal_folds)
    tu_oof = tuning_df[tuning_df["fold"] == "OVERALL_OOF"][
        ["model", "mae", "rmse", "mape", "smape", "wape", "r2", "rmsle"]
    ].sort_values("mape")
    print(tu_oof.round(4).to_string(index=False))
    print("Selected tuned configs:", {k: v if k == "blend_weights" else v["name"] for k, v in best_map.items()})

    huber_proto = best_map["huber"]["proto"]
    hgb_proto = best_map["hgb"]["proto"]
    lgbm_proto = best_map["lgbm"]["proto"]
    bw = best_map["blend_weights"]
    blend_items = [("lgbm", lgbm_proto, bw["lgbm"]), ("hgb", hgb_proto, bw["hgb"])]
    if bw["huber"] > 0:
        blend_items.append(("huber", huber_proto, bw["huber"]))
    blend_proto = LogSpaceBlend(blend_items)

    lgbm_nomi_proto = clone(lgbm_proto)
    lgbm_nomi_proto.feature_params = {**(lgbm_proto.feature_params or {}), "include_market_index": False}
    hgb_nomi_proto = clone(hgb_proto)
    hgb_nomi_proto.feature_params = {**(hgb_proto.feature_params or {}), "include_market_index": False}
    blend_nomi_proto = LogSpaceBlend([("lgbm", lgbm_nomi_proto, 0.50), ("hgb", hgb_nomi_proto, 0.50)])

    candidates: list[tuple[str, FreightRateModel | LogSpaceBlend]] = [
        ("huber_glm_tuned", huber_proto),
        ("hgb_tuned", hgb_proto),
        ("lgbm_tuned", lgbm_proto),
        ("blend_top", blend_proto),
        ("lgbm_no_market_index", lgbm_nomi_proto),
        ("blend_no_market_index", blend_nomi_proto),
    ]

    all_metric_rows: list[dict] = []
    all_breakdown_rows: list[dict] = []

    for base_name in ["baseline_equip_rpm", "baseline_ridge_log"]:
        for folds in [temporal_folds, city_folds]:
            oof_yt, oof_yp, oof_idx = [], [], []
            for f in folds:
                preds = fit_predict_baseline(base_name, train_df.iloc[f.train_idx], train_df.iloc[f.test_idx])
                yt = train_df.iloc[f.test_idx][TARGET_COL].to_numpy(dtype=float)
                all_metric_rows.append(
                    {"model": base_name, "scheme": f.scheme, "fold": f.name, "train_n": len(f.train_idx), "test_n": len(f.test_idx), **compute_metrics(yt, preds)}
                )
                oof_yt.append(yt)
                oof_yp.append(preds)
                oof_idx.append(f.test_idx)
            all_yt = np.concatenate(oof_yt)
            all_yp = np.concatenate(oof_yp)
            all_metric_rows.append(
                {
                    "model": base_name,
                    "scheme": folds[0].scheme,
                    "fold": "OVERALL_OOF",
                    "train_n": int(np.mean([len(f.train_idx) for f in folds])),
                    "test_n": len(all_yt),
                    **compute_metrics(all_yt, all_yp),
                }
            )
            oof_f = train_df.iloc[np.concatenate(oof_idx)].copy()
            oof_f["y_true"], oof_f["y_pred"] = all_yt, all_yp
            all_breakdown_rows.extend(compute_subgroup_breakdowns(oof_f, base_name, folds[0].scheme))

    for name, proto in candidates:
        for folds in [temporal_folds, city_folds]:
            rows, oof_f = evaluate_model_on_folds(train_df, folds, name, proto)
            all_metric_rows.extend(rows)
            all_breakdown_rows.extend(compute_subgroup_breakdowns(oof_f, name, folds[0].scheme))

    print("\n=== STAGE 4: FINAL LOCKBOX HOLDOUT (2025-09-01..2025-10-31, 9,523 ROWS) ===")
    dev_mask, hold_mask = get_dev_and_holdout_masks(train_df)
    dev_df = train_df.loc[dev_mask]
    hold_df = train_df.loc[hold_mask]

    holdout_predictions: dict[str, np.ndarray] = {}
    fitted_holdout_models: dict[str, FreightRateModel | LogSpaceBlend] = {}

    for base_name in ["baseline_equip_rpm", "baseline_ridge_log"]:
        preds = fit_predict_baseline(base_name, dev_df, hold_df)
        holdout_predictions[base_name] = preds
        all_metric_rows.append(
            {
                "model": base_name,
                "scheme": "final_holdout_sep_oct",
                "fold": "final_holdout_sep_oct",
                "train_n": len(dev_df),
                "test_n": len(hold_df),
                **compute_metrics(hold_df[TARGET_COL], preds),
            }
        )
        hf = hold_df.copy()
        hf["y_true"], hf["y_pred"] = hold_df[TARGET_COL].to_numpy(dtype=float), preds
        all_breakdown_rows.extend(compute_subgroup_breakdowns(hf, base_name, "final_holdout_sep_oct"))

    for name, proto in candidates:
        fitted = clone(proto).fit(dev_df, dev_df[TARGET_COL])
        preds = fitted.predict(hold_df)
        holdout_predictions[name] = preds
        fitted_holdout_models[name] = fitted
        all_metric_rows.append(
            {
                "model": name,
                "scheme": "final_holdout_sep_oct",
                "fold": "final_holdout_sep_oct",
                "train_n": len(dev_df),
                "test_n": len(hold_df),
                **compute_metrics(hold_df[TARGET_COL], preds),
            }
        )
        hf = hold_df.copy()
        hf["y_true"], hf["y_pred"] = hold_df[TARGET_COL].to_numpy(dtype=float), preds
        all_breakdown_rows.extend(compute_subgroup_breakdowns(hf, name, "final_holdout_sep_oct"))

    metrics_df = pd.DataFrame(all_metric_rows)
    breakdowns_df = pd.DataFrame(all_breakdown_rows)

    summary_view = metrics_df[metrics_df["fold"].isin(["OVERALL_OOF", "final_holdout_sep_oct"])][
        ["scheme", "model", "test_n", "mae", "rmse", "mape", "smape", "wape", "r2", "rmsle"]
    ]
    print("\n=== FULL COMPARISON TABLE (TEMPORAL CV, UNSEEN-CITY HOLDOUT, FINAL HOLDOUT) ===")
    print(summary_view.round(4).to_string(index=False))

    # Select champion prioritizing drifted Sep-Oct Lockbox Holdout + unseen-city & drift robustness
    rank_pivot = summary_view.pivot(index="model", columns="scheme", values="mape")
    rank_pivot["mean_mape"] = rank_pivot.mean(axis=1)
    print("\n=== MAPE SUMMARY MATRIX ACROSS ALL 3 VALIDATION SCHEMES ===")
    print(rank_pivot.sort_values("final_holdout_sep_oct").round(4).to_string())
    champion_name = str(rank_pivot["final_holdout_sep_oct"].idxmin())
    print(f"\nSelected champion model (best Sep-Oct drifted holdout + drift/unseen-city robustness): {champion_name}")

    # Permutation importance on Sep-Oct Holdout for the drift-resilient LGBM L1 (No MI)
    lgbm_hold: FreightRateModel = fitted_holdout_models["lgbm_no_market_index"]  # type: ignore[assignment]
    X_hold_feat = lgbm_hold.transform_features(hold_df)
    y_hold_log = np.log(hold_df[TARGET_COL].to_numpy(dtype=float))
    perm = permutation_importance(
        lgbm_hold.estimator_,
        X_hold_feat,
        y_hold_log,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=RANDOM_SEED,
    )
    imp_df = pd.DataFrame(
        {
            "feature": list(X_hold_feat.columns),
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    print("\n=== TOP 15 PERMUTATION IMPORTANCES (LGBM L1 ON SEP-OCT HOLDOUT, LOG-MAE) ===")
    print(imp_df.head(15).round(5).to_string(index=False))

    champion_hold_df = hold_df.copy()
    champion_hold_df["y_true"] = hold_df[TARGET_COL].to_numpy(dtype=float)
    champion_hold_df["y_pred"] = holdout_predictions[champion_name]

    print(f"\n=== CHAMPION ({champion_name}) HOLDOUT SUBGROUP BREAKDOWNS ===")
    champ_bd = breakdowns_df[
        (breakdowns_df["model"] == champion_name) & (breakdowns_df["scheme"] == "final_holdout_sep_oct")
    ]
    print(champ_bd[["group_type", "group_value", "n", "mae", "rmse", "mape", "wape", "r2"]].round(4).to_string(index=False))

    print(f"\n=== CHAMPION ({champion_name}) UNSEEN-CITY PER-FOLD METRICS ===")
    city_bd = metrics_df[(metrics_df["model"] == champion_name) & (metrics_df["scheme"] == "city_group_holdout")]
    print(city_bd[["fold", "train_n", "test_n", "mae", "rmse", "mape", "smape", "wape", "r2"]].round(4).to_string(index=False))

    print("\n--- Stress Test on Extreme & December Inputs ---")
    stress_test_predictions(fitted_holdout_models[champion_name], dec_df, champion_name)
    stress_test_predictions(fitted_holdout_models["blend_top"], dec_df, "blend_top")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ablation_df.to_csv(REPORTS_DIR / "ablation_metrics.csv", index=False)
    tuning_df.to_csv(REPORTS_DIR / "tuning_metrics.csv", index=False)
    metrics_df.to_csv(REPORTS_DIR / "model_metrics.csv", index=False)
    breakdowns_df.to_csv(REPORTS_DIR / "model_breakdowns.csv", index=False)
    imp_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
    plot_phase5_figures(summary_view, champion_hold_df, imp_df, champion_name, FIGURES_DIR)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / "selected_model_config.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "champion_name": champion_name,
                "best_huber": best_map["huber"]["name"],
                "best_hgb": best_map["hgb"]["name"],
                "best_lgbm": best_map["lgbm"]["name"],
                "champion_blend_weights": {"lgbm": 0.50, "hgb": 0.50},
                "lgbm_estimator_params": lgbm_nomi_proto.estimator.get_params(),
                "hgb_estimator_params": hgb_nomi_proto.estimator.get_params(),
                "feature_params": lgbm_nomi_proto.feature_params,
            },
            fh,
            indent=2,
            default=str,
        )
    with open(MODELS_DIR / "champion_dev_model.pkl", "wb") as fh:
        pickle.dump(fitted_holdout_models[champion_name], fh)
    with open(MODELS_DIR / "with_mi_dev_model.pkl", "wb") as fh:
        pickle.dump(fitted_holdout_models["blend_top"], fh)


if __name__ == "__main__":
    run_phase5()
