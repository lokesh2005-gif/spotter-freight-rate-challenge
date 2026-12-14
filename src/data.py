"""Dataset loading and schema verification utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import (
    DATE_COL,
    DECEMBER_COLUMNS,
    DECEMBER_INPUTS_PATH,
    EXPECTED_DECEMBER_ROWS,
    EXPECTED_TEMPLATE_ROWS,
    EXPECTED_TRAIN_SHAPE,
    EXPECTED_VALIDATION_SHAPE,
    ID_COL,
    TEMPLATE_COLUMNS,
    TEMPLATE_PATH,
    TRAIN_COLUMNS,
    TRAIN_TEST_PATH,
    VALIDATION_COLUMNS,
    VALIDATION_PATH,
)


def load_train_test(path: Path = TRAIN_TEST_PATH) -> pd.DataFrame:
    """Load labeled training/development dataset with parsed dates."""
    return pd.read_csv(path, parse_dates=[DATE_COL])


def load_validation(path: Path = VALIDATION_PATH) -> pd.DataFrame:
    """Load unlabeled validation dataset with parsed dates."""
    return pd.read_csv(path, parse_dates=[DATE_COL])


def load_template(path: Path = TEMPLATE_PATH) -> pd.DataFrame:
    """Load validation predictions template."""
    return pd.read_csv(path)


def load_december_inputs(path: Path = DECEMBER_INPUTS_PATH) -> pd.DataFrame:
    """Load fixed-lane December chart inputs with parsed dates."""
    return pd.read_csv(path, parse_dates=[DATE_COL])


def verify_datasets() -> dict[str, object]:
    """Load all provided CSVs, print summary stats, and check expected shapes/schemas."""
    train_df = load_train_test()
    val_df = load_validation()
    template_df = load_template()
    december_df = load_december_inputs()

    template_unique_ids = int(template_df[ID_COL].nunique(dropna=True))

    print(f"train_test shape: {train_df.shape} | columns_match={list(train_df.columns) == TRAIN_COLUMNS} | date_dtype={train_df[DATE_COL].dtype}")
    print(f"validation shape: {val_df.shape} | columns_match={list(val_df.columns) == VALIDATION_COLUMNS} | date_dtype={val_df[DATE_COL].dtype}")
    print(f"template shape:   {template_df.shape} | unique_ids={template_unique_ids} | columns_match={list(template_df.columns) == TEMPLATE_COLUMNS}")
    print(f"december shape:   {december_df.shape} | columns_match={list(december_df.columns) == DECEMBER_COLUMNS} | date_dtype={december_df[DATE_COL].dtype}")

    mismatches: list[str] = []
    if train_df.shape != EXPECTED_TRAIN_SHAPE:
        mismatches.append(f"train_test shape {train_df.shape} != expected {EXPECTED_TRAIN_SHAPE}")
    if val_df.shape != EXPECTED_VALIDATION_SHAPE:
        mismatches.append(f"validation shape {val_df.shape} != expected {EXPECTED_VALIDATION_SHAPE}")
    if len(template_df) != EXPECTED_TEMPLATE_ROWS or template_unique_ids != EXPECTED_TEMPLATE_ROWS:
        mismatches.append(
            f"template rows/unique_ids ({len(template_df)}, {template_unique_ids}) != expected {EXPECTED_TEMPLATE_ROWS}"
        )
    if len(december_df) != EXPECTED_DECEMBER_ROWS:
        mismatches.append(f"december rows {len(december_df)} != expected {EXPECTED_DECEMBER_ROWS}")

    if list(train_df.columns) != TRAIN_COLUMNS:
        mismatches.append(f"train_test columns mismatch: {list(train_df.columns)}")
    if list(val_df.columns) != VALIDATION_COLUMNS:
        mismatches.append(f"validation columns mismatch: {list(val_df.columns)}")
    if list(template_df.columns) != TEMPLATE_COLUMNS:
        mismatches.append(f"template columns mismatch: {list(template_df.columns)}")
    if list(december_df.columns) != DECEMBER_COLUMNS:
        mismatches.append(f"december columns mismatch: {list(december_df.columns)}")

    if mismatches:
        for issue in mismatches:
            print(f"MISMATCH: {issue}")
        raise ValueError("Dataset verification failed: " + "; ".join(mismatches))

    print("All dataset shapes, ID counts, date parsing, and column schemas verified.")
    return {
        "train_shape": train_df.shape,
        "validation_shape": val_df.shape,
        "template_shape": template_df.shape,
        "template_unique_ids": template_unique_ids,
        "december_shape": december_df.shape,
    }


if __name__ == "__main__":
    verify_datasets()
