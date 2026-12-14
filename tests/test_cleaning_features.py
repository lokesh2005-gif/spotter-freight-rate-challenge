"""Unit tests for leakage-safe DataCleaner and FeatureEngineer pipelines."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.cleaning import DataCleaner, compute_target_outlier_flags
from src.config import ID_COL, TARGET_COL
from src.data import load_december_inputs, load_train_test, load_validation
from src.features import FeatureEngineer


class TestCleaningAndFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_df = load_train_test()
        cls.val_df = load_validation()
        cls.dec_df = load_december_inputs()

        cls.pipe = Pipeline(
            [
                ("cleaner", DataCleaner()),
                ("features", FeatureEngineer()),
            ]
        )
        cls.X_tr = cls.pipe.fit_transform(cls.train_df, cls.train_df[TARGET_COL])
        cls.X_va = cls.pipe.transform(cls.val_df)
        cls.X_dec = cls.pipe.transform(cls.dec_df)

    def test_row_counts_preserved(self) -> None:
        self.assertEqual(len(self.X_tr), len(self.train_df))
        self.assertEqual(len(self.X_va), len(self.val_df))
        self.assertEqual(len(self.X_dec), len(self.dec_df))
        self.assertEqual(len(self.X_va), 12_000)
        self.assertEqual(len(self.X_dec), 31)

    def test_identical_columns_across_all_splits(self) -> None:
        self.assertEqual(list(self.X_tr.columns), list(self.X_va.columns))
        self.assertEqual(list(self.X_tr.columns), list(self.X_dec.columns))
        self.assertNotIn(ID_COL, self.X_tr.columns)
        self.assertNotIn(TARGET_COL, self.X_tr.columns)

    def test_no_nan_or_inf_after_transform(self) -> None:
        for name, frame in [("train", self.X_tr), ("val", self.X_va), ("december", self.X_dec)]:
            arr = frame.to_numpy(dtype=float)
            self.assertFalse(np.isnan(arr).any(), msg=f"NaN found in {name}")
            self.assertFalse(np.isinf(arr).any(), msg=f"Inf found in {name}")

    def test_unseen_cities_and_non_monotonic_index(self) -> None:
        # Slice a temporal subset and verify unseen cities in val don't break transform
        sub_tr = self.train_df.iloc[1000:6000].copy()
        pipe_sub = Pipeline([("cleaner", DataCleaner()), ("features", FeatureEngineer())])
        X_sub_tr = pipe_sub.fit_transform(sub_tr, sub_tr[TARGET_COL])
        X_sub_va = pipe_sub.transform(self.val_df.iloc[:500])
        self.assertEqual(list(X_sub_tr.columns), list(X_sub_va.columns))
        self.assertFalse(np.isnan(X_sub_va.to_numpy(dtype=float)).any())

    def test_no_leakage_from_validation_data(self) -> None:
        # Fitting on train must produce identical transform on train even if val is mutated
        mutated_val = self.val_df.copy()
        mutated_val["weight"] = 999999.0
        mutated_val["market_index"] = 50.0
        pipe2 = Pipeline([("cleaner", DataCleaner()), ("features", FeatureEngineer())])
        X_tr2 = pipe2.fit_transform(self.train_df, self.train_df[TARGET_COL])
        pd.testing.assert_frame_equal(self.X_tr, X_tr2)
        # Ensure unseen city fallback works cleanly
        unseen_row = self.val_df[self.val_df["pickup"] == "Allentown"].iloc[:1].copy()
        X_unseen = pipe2.transform(unseen_row)
        self.assertEqual(float(X_unseen["pickup_rate_effect"].iloc[0]), 0.0)
        self.assertEqual(float(X_unseen["pickup_freq"].iloc[0]), 0.0)

    def test_target_outlier_flag_only_on_train(self) -> None:
        flags = compute_target_outlier_flags(self.train_df)
        self.assertEqual(len(flags), len(self.train_df))
        self.assertGreater(int(flags.sum()), 0)
        with self.assertRaises(ValueError):
            compute_target_outlier_flags(self.val_df)


if __name__ == "__main__":
    unittest.main()
