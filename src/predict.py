"""Final full-data training, prediction generation, and sanity checks."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATE_COL,
    DECEMBER_COLUMNS,
    DECEMBER_INPUTS_PATH,
    ID_COL,
    MODELS_DIR,
    OUTPUT_PREDICTIONS_PATH,
    PRED_COL,
    TARGET_COL,
    TEMPLATE_COLUMNS,
)
from src.data import (
    load_december_inputs,
    load_template,
    load_train_test,
    load_validation,
)
from src.models import LogSpaceBlend, make_hgb_log, make_lgbm_log

FINAL_MODEL_PATH = MODELS_DIR / "final_model.pkl"


def build_selected_champion(config_path: Path = MODELS_DIR / "selected_model_config.json") -> LogSpaceBlend:
    """Instantiate the Phase 5 selected champion model from saved configuration."""
    if config_path.is_file():
        with open(config_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        fp = cfg.get("feature_params", {})
        lgbm_p = cfg.get("lgbm_estimator_params", {})
        hgb_p = cfg.get("hgb_estimator_params", {})
        weights = cfg.get("champion_blend_weights", {"lgbm": 0.5, "hgb": 0.5})

        lgbm_model = make_lgbm_log(
            objective=lgbm_p.get("objective", "regression_l1"),
            n_estimators=lgbm_p.get("n_estimators", 600),
            learning_rate=lgbm_p.get("learning_rate", 0.04),
            num_leaves=lgbm_p.get("num_leaves", 45),
            min_child_samples=lgbm_p.get("min_child_samples", 25),
            subsample=lgbm_p.get("subsample", 0.85),
            colsample_bytree=lgbm_p.get("colsample_bytree", 0.85),
            reg_alpha=lgbm_p.get("reg_alpha", 0.1),
            reg_lambda=lgbm_p.get("reg_lambda", 2.0),
            **fp,
        )
        hgb_model = make_hgb_log(
            loss=hgb_p.get("loss", "absolute_error"),
            max_iter=hgb_p.get("max_iter", 550),
            learning_rate=hgb_p.get("learning_rate", 0.04),
            max_leaf_nodes=hgb_p.get("max_leaf_nodes", 23),
            min_samples_leaf=hgb_p.get("min_samples_leaf", 40),
            l2_regularization=hgb_p.get("l2_regularization", 5.0),
            **fp,
        )
        return LogSpaceBlend([("lgbm", lgbm_model, weights["lgbm"]), ("hgb", hgb_model, weights["hgb"])])

    fp = {
        "include_time_trend": False,
        "include_target_encoding": False,
        "include_market_index": False,
        "include_quote_signal": False,
    }
    lgbm_model = make_lgbm_log(
        objective="regression_l1",
        n_estimators=600,
        learning_rate=0.04,
        num_leaves=45,
        min_child_samples=25,
        reg_alpha=0.1,
        reg_lambda=2.0,
        **fp,
    )
    hgb_model = make_hgb_log(
        loss="absolute_error",
        max_iter=550,
        learning_rate=0.04,
        max_leaf_nodes=23,
        min_samples_leaf=40,
        l2_regularization=5.0,
        **fp,
    )
    return LogSpaceBlend([("lgbm", lgbm_model, 0.50), ("hgb", hgb_model, 0.50)])


def fit_final_model(train_df: pd.DataFrame) -> LogSpaceBlend:
    """Refit the selected champion pipeline on all 48,000 rows of train_test.csv."""
    model = build_selected_champion()
    model.fit(train_df, train_df[TARGET_COL])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(FINAL_MODEL_PATH, "wb") as fh:
        pickle.dump(model, fh)
    return model


def generate_validation_predictions(
    model: LogSpaceBlend,
    val_df: pd.DataFrame,
    template_df: pd.DataFrame,
    output_path: Path = OUTPUT_PREDICTIONS_PATH,
) -> pd.DataFrame:
    """Predict all 12,000 validation rows, align to template IDs, validate, and save."""
    val_preds = model.predict(val_df)
    pred_map = dict(zip(val_df[ID_COL].astype(str), val_preds))

    out = template_df[[ID_COL]].copy()
    out[PRED_COL] = out[ID_COL].astype(str).map(pred_map).astype(float)
    out = out[TEMPLATE_COLUMNS]

    assert list(out.columns) == TEMPLATE_COLUMNS, f"Unexpected columns: {list(out.columns)}"
    assert len(out) == 12_000, f"Expected 12,000 rows, got {len(out)}"
    assert out[ID_COL].nunique() == 12_000, "Duplicate load_id values in predictions"
    assert (out[ID_COL].astype(str) == template_df[ID_COL].astype(str)).all(), "ID order mismatch with template"
    assert np.isfinite(out[PRED_COL]).all(), "Non-finite predicted_rate values in validation predictions"
    assert (out[PRED_COL] > 0).all(), "Non-positive predicted_rate values in validation predictions"

    out.to_csv(output_path, index=False)
    return out


def generate_december_predictions(
    model: LogSpaceBlend,
    dec_df: pd.DataFrame,
    output_path: Path = DECEMBER_INPUTS_PATH,
) -> pd.DataFrame:
    """Predict all 31 fixed-lane December rows and write back preserving exact schema."""
    dec_preds = model.predict(dec_df)
    assert np.isfinite(dec_preds).all(), "Non-finite predicted_rate values in December predictions"
    assert (dec_preds > 0).all(), "Non-positive predicted_rate values in December predictions"

    out = dec_df.copy()
    out[DATE_COL] = pd.to_datetime(out[DATE_COL]).dt.strftime("%Y-%m-%d")
    out[PRED_COL] = np.round(dec_preds, 2)
    out = out[DECEMBER_COLUMNS]

    assert list(out.columns) == DECEMBER_COLUMNS, f"Unexpected December columns: {list(out.columns)}"
    assert len(out) == 31, f"Expected 31 December rows, got {len(out)}"

    out.to_csv(output_path, index=False)
    return out


def print_prediction_summaries(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    val_out: pd.DataFrame,
    dec_out: pd.DataFrame,
) -> None:
    """Print quantitative summary stats and December sanity checks vs historical data."""
    print("\n=== VALIDATION PREDICTIONS SUMMARY (12,000 ROWS) ===")
    vp = val_out[PRED_COL]
    print(
        f"  count={len(vp)} | min={vp.min():.2f} | p05={vp.quantile(0.05):.2f} | median={vp.median():.2f} | "
        f"mean={vp.mean():.2f} | p95={vp.quantile(0.95):.2f} | max={vp.max():.2f}"
    )

    val_merged = val_df.merge(val_out, on=ID_COL, how="left")
    val_merged["pred_rpm"] = val_merged[PRED_COL] / val_merged["distance"]
    print("\n  Predicted rate & rate/mile by equipment (validation.csv):")
    print(
        val_merged.groupby("equipment")
        .agg(n=(PRED_COL, "count"), rate_mean=(PRED_COL, "mean"), rate_median=(PRED_COL, "median"), rpm_mean=("pred_rpm", "mean"), rpm_median=("pred_rpm", "median"))
        .round(3)
        .to_string()
    )

    train_cities = set(train_df["pickup"]) | set(train_df["delivery"])
    unseen_mask = ~val_merged["pickup"].isin(train_cities) | ~val_merged["delivery"].isin(train_cities)
    print(
        f"\n  Seen-city val rows (n={int((~unseen_mask).sum())}): mean_pred={val_merged.loc[~unseen_mask, PRED_COL].mean():.2f}, "
        f"mean_rpm={val_merged.loc[~unseen_mask, 'pred_rpm'].mean():.3f}"
    )
    print(
        f"  Unseen-city val rows (n={int(unseen_mask.sum())}): mean_pred={val_merged.loc[unseen_mask, PRED_COL].mean():.2f}, "
        f"mean_rpm={val_merged.loc[unseen_mask, 'pred_rpm'].mean():.3f}"
    )

    print("\n=== DECEMBER 31-DAY CURVE SANITY CHECK (LEXINGTON -> FORT WAYNE, 360 MI, DRY VAN, 32,000 LB) ===")
    dp = dec_out[PRED_COL]
    dec_rpm = dp / dec_out["distance"]
    print(
        f"  December predicted_rate: min={dp.min():.2f} | median={dp.median():.2f} | mean={dp.mean():.2f} | max={dp.max():.2f} | "
        f"spread=${dp.max() - dp.min():.2f} ({(dp.max() - dp.min()) / dp.mean() * 100:.2f}%)"
    )
    print(f"  December rate/mile:      min={dec_rpm.min():.4f} | mean={dec_rpm.mean():.4f} | max={dec_rpm.max():.4f}")

    lex_fw_dv = train_df[
        (train_df["pickup"] == "Lexington")
        & (train_df["delivery"] == "Fort Wayne")
        & (train_df["equipment"] == "Dry Van")
    ]
    sim_dv = train_df[
        (train_df["equipment"] == "Dry Van")
        & (train_df["distance"].between(300.0, 420.0))
    ]
    print(
        f"  Train Lexington->Fort Wayne Dry Van (n={len(lex_fw_dv)}): "
        f"mean=${lex_fw_dv[TARGET_COL].mean():.2f}, median=${lex_fw_dv[TARGET_COL].median():.2f}, "
        f"mean_rpm=${(lex_fw_dv[TARGET_COL] / lex_fw_dv['distance']).mean():.4f}"
    )
    print(
        f"  Train Dry Van 300-420 mi (n={len(sim_dv)}): "
        f"mean=${sim_dv[TARGET_COL].mean():.2f}, median=${sim_dv[TARGET_COL].median():.2f}, "
        f"mean_rpm=${(sim_dv[TARGET_COL] / sim_dv['distance']).mean():.4f}"
    )
    print("\n  First 5 and last 5 December predictions:")
    print(pd.concat([dec_out.head(5), dec_out.tail(5)])[["date", "predicted_rate"]].to_string(index=False))


def run_predict() -> None:
    """Refit champion on all train_test.csv, predict validation & December, and verify outputs."""
    train_df = load_train_test()
    val_df = load_validation()
    template_df = load_template()
    dec_df = load_december_inputs()

    model = fit_final_model(train_df)
    print(f"Refit final champion model on all {len(train_df):,} rows and saved to {FINAL_MODEL_PATH}")

    val_out = generate_validation_predictions(model, val_df, template_df)
    print(f"Saved {len(val_out):,} validation predictions to {OUTPUT_PREDICTIONS_PATH}")

    dec_out = generate_december_predictions(model, dec_df)
    print(f"Updated {len(dec_out)} December predictions in {DECEMBER_INPUTS_PATH}")

    print_prediction_summaries(train_df, val_df, val_out, dec_out)


if __name__ == "__main__":
    run_predict()
