"""Central configuration: paths, random seed, and dataset schema constants."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"
SCORER_RESULTS_DIR = PROJECT_ROOT / "scorer_results"

TRAIN_TEST_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_INPUTS_PATH = DATA_DIR / "december_chart_inputs.csv"
OUTPUT_PREDICTIONS_PATH = PROJECT_ROOT / "validation_predictions.csv"

RANDOM_SEED = 42

ID_COL = "load_id"
DATE_COL = "date"
TARGET_COL = "posted_rate"
PRED_COL = "predicted_rate"

TRAIN_COLUMNS = [
    "load_id",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
    "posted_rate",
]

VALIDATION_COLUMNS = [col for col in TRAIN_COLUMNS if col != TARGET_COL]
TEMPLATE_COLUMNS = [ID_COL, PRED_COL]
DECEMBER_COLUMNS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate",
]

EXPECTED_TRAIN_SHAPE = (48_000, 14)
EXPECTED_VALIDATION_SHAPE = (12_000, 13)
EXPECTED_TEMPLATE_ROWS = 12_000
EXPECTED_DECEMBER_ROWS = 31
