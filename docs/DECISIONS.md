# Decisions & Assumptions Log — Spotter Freight Rate Prediction Challenge

This document records engineering decisions, modeling assumptions, data-handling choices, and trade-offs made across each phase of the Spotter Machine Learning Engineer assessment.

---

## Phase 1 — Repository & Environment Setup

- **CSV placement**: Moved the four provided hyphenated CSVs into `data/` using underscore filenames (`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`) without editing their contents, avoiding duplicate data files in the repository root.
- **Scorer integrity**: Created `score.py` as a byte-for-byte unmodified copy of `spotter_assessment_validator.py` (identical SHA256: `F73AF4F34ACF0C43CDD6E2CD6B2C0EC8B9DA4420FD6FDCD69BD86E14D4868634`). Kept the original assessment PDF, README, and validator file untouched in root for reference.
- **Git tracking**: Included `data/*.csv` in version control so the repo is immediately runnable upon clone, while ignoring `.venv/`, Python caches, and generated `scorer_results/` in `.gitignore`. Added `.gitkeep` files to preserve `models/` and `reports/figures/`.
- **Environment & Seed**: Initialized Python `3.12.0` virtual environment (`.venv`) with `requirements.txt` (`matplotlib==3.11.2`, `numpy==2.5.5`, `pandas==2.3.3`) and standardized `RANDOM_SEED = 42` in `src/config.py`.

## Phase 2 — Exploratory Data Analysis

- **Dependencies**: Added `scipy>=1.14,<2` (`1.18.1`) and `scikit-learn>=1.5,<2` (`1.10.0`) to `requirements.txt` for two-sample KS tests, correlation statistics, and adversarial validation (`HistGradientBoostingClassifier`, `LogisticRegression`).
- **Validation diagnostics scope**: Used `data/validation.csv` strictly for unlabeled feature distribution shift diagnostics (KS, PSI, unseen city counts, adversarial validation). No target labels exist in validation and no model hyperparameters were tuned against validation.
- **Weight interpretation**: Confirmed negative `weight` values (`292` train, `145` val) share the exact `|weight|` quantile distribution and identical matched `log_resid` (`0.0009` vs `0.0009`) as positive loads; decided to treat `abs(weight)` as the underlying physical load weight while tracking missingness/sign/cap indicators for testing in Phase 3+.
- **Distance anomaly interpretation**: Confirmed extreme `distance / haversine_miles` ratios (`9.635` for `New Orleans <-> Shreveport`; `78.501` for `New York <-> Allentown` in val) arise from a 70-mile minimum reported `distance` combined with closely placed synthetic city coordinates, and confirmed `posted_rate` scales with `distance` (`$3.16/mi` median) rather than `haversine_miles` (`$27.82/mi`). Decided not to replace `distance` with `haversine_miles` and not to alter provided coordinates using external geography.
- **`quote_signal` hypothesis**: Discovered `quote_signal` flips correlation with `distance` between `-0.72` and `+0.72` across training months while having near-zero correlation in `2025-08` (`0.015`), `2025-11` (`0.017`), and `2025-12` (`0.006`), and near-zero tight residual correlation (`~0.00`). Marked `quote_signal` as a candidate feature to ablate/drop in Phase 3–4.


