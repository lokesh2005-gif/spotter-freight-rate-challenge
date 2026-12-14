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

## Phase 3 — Cleaning & Feature Engineering

- **Modeling target choice (`log(posted_rate)`)**: Selected `log(posted_rate)` over raw `posted_rate` and `rate_per_mile`. Raw `posted_rate` exhibits severe heteroscedasticity across distances (`70–3,440` mi) and heavy right skew (`skew=1.902`, `kurt=13.283`); `rate_per_mile` remains heavily skewed (`skew=8.720`) and varies non-linearly with haul length (`$2.95/mi` short haul vs `$1.87/mi` long haul). Modeling `log(posted_rate)` reduces skew (`-0.491`) and kurtosis (`0.142`), makes multiplicative effects (equipment, market index, seasonality, weight) additive, and guarantees strictly positive predictions via `exp(y_hat)`.
- **Target-outlier policy**: Do not drop rows during cleaning/transform (validation rows are never dropped, and train rows retain all 48,000 records by default because ~1.7% extreme rate outliers `<0.5x` or `>2.0x` occur steadily every month). Provided `compute_target_outlier_flags` (training-only diagnostic relative to `(equipment, 20-quantile distance)` medians) and will evaluate robust loss (Huber/MAE on `log(rate)` vs L2) and optional residual-outlier weighting in Phase 4.
- **Weight cleaning**: Converted negative weights (`292` train, `145` val) to `abs(weight)` after preserving `weight_was_negative` (justified by Phase 2 matched `log_resid` equality `0.0009` vs `0.0009`). Added `weight_is_missing` and `weight_at_cap` (`>= 47,500` lb), and imputed missing weights using training-fit `|weight|` medians grouped by `equipment`.
- **Market index & December missing columns**: Added `market_index_missing` and imputed missing `market_index` (including complete absence in `december_chart_inputs.csv`) using the training-fit median. Filled missing coordinates in December from the training-fit city `(lat, lon)` lookup table (with training global median fallback for unseen cities).
- **Anomalous distance rule**: Preserved reported `distance` (`>= 1.0` mi) because Phase 2 proved `posted_rate` scales with `distance` (`$3.16/mi` median on extreme-ratio rows) rather than `haversine_miles` (`$27.82/mi`). Computed `haversine_miles` and winsorized `distance_ratio` to `[0.90, 2.50]` (preventing OOD spikes like `78.501` in validation) while preserving `distance_ratio_anomaly = (raw_ratio > 2.0)` identically across train, validation, and December.
- **Leakage-safe feature engineering (`57` numeric columns)**:
  - Excluded `load_id`, `posted_rate`, and `quote_signal` by default (`include_quote_signal=False` toggle retained for Phase 4 ablation; `include_time_trend=True` and `include_target_encoding=True` also toggleable for validation).
  - Derived 6 US freight regions via `KMeans` fit solely on unique training city coordinates, plus origin/dest coordinates, diffs, bearing `sin/cos`, and cyclical + linear calendar features.
  - Computed smoothed `log_rate` residual effects (`log(rate) ~ log(distance) + equipment` OLS residual) for pickup, delivery, lane, and coordinate region strictly on training data—using internal 5-fold out-of-fold estimation inside `fit_transform` to prevent self-leakage—and falling back safely to `0.0` (or mean of pickup/delivery effects for unseen lanes) when encountering the 8 validation-only cities.

## Phase 4 — Validation Design & Baselines

- **Primary validation scheme (Temporal Expanding-Window CV + Sealed Final Holdout)**:
  - Because `data/validation.csv` (`2025-11-01..2025-12-31`) is strictly future relative to `data/train_test.csv` (`2025-01-01..2025-10-31`), random K-fold is rejected as primary validation.
  - Reserved the final 2 months (`2025-09-01..2025-10-31`, `9,523` rows) as a **sealed lockbox holdout** mirroring the 2-month `Nov-Dec` horizon and lower `market_index` regime (`0.89–0.96`). It remains strictly untouched until Phase 5 final model selection.
  - Built 4 expanding-window forward-chaining CV folds on `2025-01-01..2025-08-31` predicting May, June, July, and August 2025 (`19,367` total non-overlapping OOF predictions) with a **3-day embargo gap** between training end and test start to prevent adjacent-day market/autocorrelation leakage.
- **Secondary robustness check (City-Group Holdout)**:
  - Partitioned 32 of the 64 development cities into 4 disjoint groups of 8 cities (`RANDOM_SEED = 42`), holding out all rows where either `pickup` or `delivery` belongs to the 8-city group (`37,204` total OOF test rows across 4 folds). This directly mirrors the 8 validation-only cities (`1,447` rows) with zero city overlap between training and test folds.
- **Selection metric justification**:
  - Spotter's official metric is undisclosed. Chose **MAPE** as the primary selection metric, with **MAE**, **WAPE**, **sMAPE**, **RMSE**, **R2**, and **RMSLE** tracked alongside it to verify cross-metric agreement.
  - Rationale: freight rates span `$57..$25,533` (`446x` range) with ~`1.7%` extreme multiplicative outliers (`0.2x..4.6x`). RMSE is disproportionately dominated by long-haul `$20k+` errors, whereas MAPE weights relative percentage accuracy uniformly across short and long hauls and aligns directly with modeling `log(posted_rate)`. WAPE and MAE additionally guard dollar-volume accuracy.
- **Baseline conclusions**:
  - All metrics agree monotonically across baselines: `baseline_ridge_log` (`11` core features on `log(posted_rate)`) cuts temporal OOF MAPE by more than half vs `baseline_equip_rpm` (`5.49%` vs `10.38%`), cuts MAE from `$237.76` to `$127.21`, cuts RMSE from `$675.08` to `$633.33`, and maintains strong generalization on unseen-city holdout (`5.07%` MAPE, `$107.88` MAE).

## Phase 5 — Modeling, Ablations, & Final Model Selection

- **Dependencies**: Added `lightgbm>=4.7,<5` (`4.7.0`) to `requirements.txt`.
- **Objective / Loss selection (`L1` on `log(posted_rate)`)**:
  - Controlled Stage 1 ablations on Temporal CV (`May–Aug 2025`) proved that L1 loss (`regression_l1` / `absolute_error`) on `log(posted_rate)` dominates L2 (`squared_error`) and Huber across **every** metric—including `RMSE` (`$628.46` vs `$638.38`), `R²` (`0.8290` vs `0.8235`), `MAPE` (`4.81%` vs `6.17%`), and `MAE` (`$111.86` vs `$146.09`)—because L1 estimates the conditional median and prevents ~`1.7%` extreme multiplicative outliers (`0.2x–4.6x`) from corrupting leaf means.
- **Feature ablations (Temporal CV)**:
  - **Dropped `quote_signal`**: Adding `quote_signal` degraded Temporal CV `MAPE` (`4.85% -> 4.93%`) and `MAE` (`$112.64 -> $118.05`), confirming Phase 2's finding that its month-flipping correlation is spurious noise.
  - **Dropped `time_trend` and city/lane target encoding**: Removing `time_trend` and target encoding improved Temporal CV `MAPE` (`4.82% -> 4.81%`) while making the model immune to linear temporal extrapolation and unseen-city target-encoding cold-start.
- **Why `blend_no_market_index` (50% `LGBMRegressor` L1 + 50% `HistGradientBoostingRegressor` L1, without `market_index`) was chosen as the final champion**:
  1. **Drift resilience on the Sealed Sep–Oct Lockbox Holdout**: Although `market_index` helped during `May–Aug` (`4.71%` vs `5.04%` MAPE), `market_index` drops sharply in `Sep–Oct` (`0.893–0.958`) just as it does in `Nov–Dec` validation (`0.919–0.935`, `PSI = 5.10`). On the `Sep–Oct` holdout (`9,523` rows), every `market_index`-dependent model degraded (`huber_glm_tuned`: `4.67% -> 6.52%`, `blend_top`: `4.71% -> 5.15%`, `lgbm_tuned`: `4.79% -> 5.03%`), whereas `blend_no_market_index` achieved the **best score on every metric** (`4.8162%` MAPE, `$110.28` MAE, `$634.55` RMSE, `4.6093%` WAPE, `0.8271` R²).
  2. **Unseen-city robustness**: Across 4 unseen-city holdout folds (8 held-out cities each, `37,204` OOF rows), `blend_no_market_index` achieved `4.0613%` MAPE, `$89.89` MAE, `3.7481%` WAPE, and `0.8523` R² using coordinate/region geometry with zero city-ID dependency.
  3. **December compatibility**: `data/december_chart_inputs.csv` lacks `market_index` and `quote_signal`; `blend_no_market_index` runs both `validation.csv` and `december_chart_inputs.csv` through the exact same feature pipeline without any imputed `market_index` mismatch.

## Phase 6 — Final Full-Data Training & Prediction Generation

- **Full-data refit**: Refit the selected `blend_no_market_index` champion (`50% LGBMRegressor` L1 + `50% HistGradientBoostingRegressor` L1 on `log(posted_rate)`) on all `48,000` rows of `data/train_test.csv` (`2025-01-01..2025-10-31`) and saved to `models/final_model.pkl`.
- **Validation prediction alignment**: Predicted all `12,000` rows of `data/validation.csv` without dropping any rows, aligned `predicted_rate` to `data/validation_predictions_template.csv` by `load_id`, and verified `12,000` unique IDs, exact column order (`load_id,predicted_rate`), finite values, and strictly positive rates (`min=$211.54`, `max=$6,583.68`).
- **December prediction path & limitations**:
  - `data/december_chart_inputs.csv` (`31` rows for `2025-12-01..2025-12-31`, `Lexington -> Fort Wayne`, `360` mi, `Dry Van`, `32,000` lb) lacks `lat/lon`, `market_index`, and `quote_signal`.
  - `DataCleaner` deterministically populates `Lexington` (`36.9915, -84.9988`) and `Fort Wayne` (`41.3156, -85.3621`) coordinates from the training city-coordinate map.
  - Because `blend_no_market_index` excludes both `market_index` and `quote_signal`, December predictions use the exact same model and feature pipeline as `validation.csv` without artificial training-median `market_index` imputation.
  - **Documented limitation**: Without `market_index`, December day-to-day variation (`$821.58–$838.64`, mean `$829.44`, `$2.304/mi`) reflects learned seasonal calendar curves (`month`, `day_of_week`, `day_of_year`) and lane/equipment/weight structure rather than any unobserved December-specific spot-market index shock. Furthermore, `train_test.csv` ends `2025-10-31`, so December calendar harmonics are extrapolated from Jan–Oct seasonality.

## Phase 7 — Scorer Validation & Clean-Checkout Reproducibility

- **Official scorer verification**: Ran `python -m pip install -r requirements.txt` and `python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv`, passing with `"Validated 12,000 final predictions."`, `"Validated 31 fixed December predictions."`, and generating `scorer_results/candidate_december.png`.
- **Clean-checkout reproducibility**: Extracted a clean `HEAD` checkout with a brand-new `.venv`, installed `requirements.txt`, ran `python -m src.run_all --predict-only` and `score.py`, and confirmed byte-for-byte identical SHA256 hashes for both `validation_predictions.csv` (`E2B21739567C9698B51129648A1F8E3195CD801D625440013983C20DC61E2502`) and `data/december_chart_inputs.csv` (`709BBE1B2938FF5141194DEB5C91C09284440C7A195E645264158D7990E39386`).
- **Tracked chart**: Unignored `scorer_results/candidate_december.png` in `.gitignore` so the official scorer chart is committed cleanly.

## Phase 8 — Technical Report

- **Report format & generator**: Added `reportlab>=4.0,<6` (`5.1.3`) to `requirements.txt` and created `src/build_report.py` to programmatically generate `reports/Freight_Rate_Report.pdf` (4 pages) directly from verified CSV outputs (`validation_folds.csv`, `model_metrics.csv`, `ablation_metrics.csv`) and saved figures (`07_validation_folds.png`, `08_model_comparison.png`, `09_error_analysis_and_importance.png`, and `scorer_results/candidate_december.png`).
- **Visual inspection**: Rendered all 4 pages of `reports/Freight_Rate_Report.pdf`, caught and fixed a single-line table-header wrap on Page 1, and re-verified clean layout across all 4 pages.

## Phase 9 — README & GitHub Preparation

- **Documentation**: Replaced initial `README.md` with full setup, reproduction (`src/run_all.py`, `src/build_report.py`, `score.py`), expected outputs, determinism notes, key decisions, and verified results summary.
- **Repository hygiene**: Verified all required submission artifacts (`data/*.csv`, `validation_predictions.csv`, `reports/Freight_Rate_Report.pdf`, `scorer_results/candidate_december.png`, `requirements.txt`, `score.py`, `src/`) are tracked while `.venv/`, `__pycache__/`, and scratch files are ignored.









