# Exploratory Data Analysis (EDA) Findings

Generated from [src/eda.py](file:///c:/Users/LOKESH/Downloads/spotter-freight-rate/src/eda.py) (random seed `42`). All validation diagnostics use **unlabeled validation features only** (`posted_rate` is absent in `data/validation.csv`); no targets or labels exist in validation.

## 1. Schema, Missingness, Duplicates, and Ranges

- **Shapes & Dates**:
  - `data/train_test.csv`: `48,000` rows × `14` columns, `date` strictly `2025-01-01` to `2025-10-31` (`304` unique dates).
  - `data/validation.csv`: `12,000` rows × `13` columns (same minus `posted_rate`), `date` strictly `2025-11-01` to `2025-12-31` (`61` unique dates). Validation is strictly future relative to train.
  - `data/december_chart_inputs.csv`: `31` rows × `7` columns (`pickup`, `delivery`, `distance`, `equipment`, `weight`, `date`, `predicted_rate`) for `2025-12-01` to `2025-12-31`. It lacks `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `market_index`, and `quote_signal`.
- **Missing Values**:
  - `weight`: `300` missing in train (`0.62%`), `165` missing in validation (`1.38%` — 2.2x higher rate).
  - `market_index`: `374` missing in train (`0.78%`), `249` missing in validation (`2.08%` — 2.7x higher rate).
  - All other columns have `0` missing values.
- **Duplicates**: `0` exact row duplicates, `0` duplicate `load_id` values, and `0` duplicate feature rows (excluding `load_id`) in both train and validation.

## 2. Confirmation of Phase 0 Facts

Every baseline fact was re-verified in code:
1. **Temporal split**: Train `2025-01-01..2025-10-31`, Validation `2025-11-01..2025-12-31` (`strictly_after=True`).
2. **Missing counts**: `weight` (`300` train / `165` val), `market_index` (`374` train / `249` val).
3. **Negative & capped weight**: `292` negative weights in train, `145` in validation; both train and validation span exactly `[-47,500.0, 47,500.0]`.
4. **Target & equipment**: `posted_rate` ranges from `57.22` to `25,533.00` (skew `1.902`), `corr(distance, posted_rate) = 0.9085`, and rate/mile follows `Reefer` (`$2.383/mi` mean, `$2.312/mi` median) > `Flatbed` (`$2.295/mi` mean, `$2.220/mi` median) > `Dry Van` (`$2.115/mi` mean, `$2.046/mi` median).
5. **Distance / great-circle ratio**: Median `1.1822` in both train and validation; train max `9.6350`, validation max `78.5007`.
6. **City coordinates**: `0` cities have varying coordinates across rows (`72` total cities across train+val, all constant `(lat, lon)`), with several geographically shifted coordinates (e.g., `San Francisco` at `35.197, -121.698`; `Boston` and `Providence` sharing `lon = -69.5000`; `Chicago` at `40.512, -86.867`; `Laredo` at `25.500, -97.227`).
7. **Validation-only cities**: Exactly `8` cities appear only in validation (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`), affecting `1,447` validation rows (`12.06%`).
8. **Drift & signal**: `market_index` mean shifts from `1.0834` (train) to `0.9269` (val); overall `quote_signal` Pearson correlation with `posted_rate` is `-0.03986` (and `+0.04934` with `rate_per_mile`).

## 3. Target (`posted_rate`) and Rate-per-Mile Analysis

- **Distribution**: `posted_rate` has mean `$2,373.98`, std `$1,486.49`, median `$2,030.76`, skewness `1.902`, kurtosis `13.283`. Taking `log(posted_rate)` reduces skewness to `-0.491` and kurtosis to `0.142` (mean `7.5725`, std `0.6670`).
- **Rate per mile (`posted_rate / distance`)**: Mean `$2.2153/mi`, median `$2.1453/mi`, std `$0.5839/mi`, skewness `8.720`.
  - **By distance bucket (economy of distance)**: Median drops monotonically from `$2.948/mi` (`<=100 mi`, `n=272`) and `$2.725/mi` (`100–250 mi`, `n=2,441`) down to `$2.195/mi` (`500–1,000 mi`) and `$1.869/mi` (`>2,500 mi`, `n=2,685`).
  - **By month (2025-01..2025-10)**: Seasonal rise from winter (`$2.029/mi` median in Jan, `$2.061/mi` in Feb) to a June peak (`$2.248/mi` median), easing in Aug (`$2.121/mi`), then `$2.160–$2.164/mi` in Sep–Oct.
  - **By day of week**: Mild mid-week premium — Wed/Thu medians (`$2.163–$2.171/mi`) and Fri (`$2.157/mi`) vs Sat–Tue (`$2.126–$2.139/mi`).
- **Outliers**:
  - Compared to `(equipment, 20-quantile distance)` cell medians, `98%` of rows lie roughly between `0.50x` and `1.26x` (p05=`0.885x`, p95=`1.121x`, p99=`1.262x`).
  - However, extreme multiplicative outliers exist on both tails: `485` rows (`1.01%`) fall below `0.50x` cell median (down to `0.198x` at p001; `103` rows `< $0.50/mi`, min `$0.334/mi`), and `337` rows (`0.70%`) exceed `2.0x` cell median (`p995 = 2.946x`, `p999 = 4.579x`; `49` rows `> $10/mi`, max `$14.125/mi`). These outliers occur steadily across every month (`25–38` high `> $5/mi` rows and `15–27` low `< $0.70/mi` rows per month).

## 4. Feature Relationships & Temporal Signal Stability

Controlling for `log(distance) + equipment` (`log_resid`) and tighter `(equipment, 20-quantile distance)` cell medians (`tight_log_resid`):
- **`distance` & `haversine_miles`**: Dominant drivers (`pearson_rate = 0.9085`, `spearman_rate = 0.9760`).
- **`abs(weight)` & `market_index`**: Both carry genuine, consistent signal once distance/equipment are controlled for:
  - `abs(weight)`: `pearson_log_resid = 0.1576`, **`spearman_log_resid = 0.4672`**.
  - `market_index`: `pearson_log_resid = 0.1359`, **`spearman_log_resid = 0.4134`**. Monthly `corr(market_index, tight_log_resid)` stays positive in all 10 train months (`+0.0185` to `+0.1079`). (Spearman substantially exceeds Pearson because the ~1.7% extreme target outliers inflate residual variance.)
- **`quote_signal` is an unstable, spurious distractor**:
  - Across train months, `corr(quote_signal, distance)` flips sign dramatically: `-0.70` to `-0.72` in Jan, Feb, Mar, Jun, Sep; `+0.71` to `+0.72` in Apr, May, Jul, Oct; and `0.015` in Aug.
  - Once controlling tightly for `(equipment, 20-quantile distance)`, `corr(quote_signal, tight_log_resid)` collapses near zero in every month (`-0.070` to `+0.056`, median ~`0.00`).
  - Crucially, in validation (`2025-11` and `2025-12`), `corr(quote_signal, distance)` is `0.0174` and `0.0055` respectively (and `std` drops from `0.2914` to `0.2198`). Depending on raw `quote_signal` risks overfitting month-specific correlations that vanish out-of-sample.

## 5. Weight Investigation (Negatives & `+/-47,500` Cap)

- **Counts**:
  - Train: `300` missing (`0.62%`), `292` negative (`0.61%`), `1,191` at exact `+47,500` (`2.50%` of non-missing), `13` at exact `-47,500`.
  - Validation: `165` missing (`1.38%`), `145` negative (`1.21%`), `297` at exact `+47,500` (`2.51%` of non-missing), `4` at exact `-47,500`.
- **Evidence that negatives are sign-flip errors**:
  1. `|weight|` quantiles for negative rows (`min=5,000`, `p25=25,928.5`, `p50=31,821.5`, `p75=37,284.2`, `max=47,500`) mirror positive rows (`min=5,000`, `p25=25,922.0`, `p50=31,493.5`, `p75=37,063.0`, `max=47,500`).
  2. Matching each negative-weight row (`n=292`) to positive-weight rows in the same `(equipment, distance_quintile, |weight|_bin)` yields **identical** mean `log_resid` (`0.0009` vs `0.0009`) and comparable mean `rate_per_mile` (`$2.2671` vs `$2.2213`).
  3. Within negative rows, `corr(|weight|, log_resid) = +0.1031` (same positive relationship as positive rows `corr(weight, log_resid) = +0.1582`), whereas keeping the negative sign degrades overall correlation from `0.1576` (`abs(weight)`) to `0.1323`.
- **Cap behavior**: Both `+47,500` (`log_resid = +0.0379`, `n=1,191`) and `-47,500` (`log_resid = +0.0400`, `n=13`) behave like upper-censored heavy loads (matching `45k..47.5k` loads at `log_resid = +0.0318`).

## 6. Distance Anomalies (`distance` vs. `haversine_miles`)

- `distance / haversine_miles` has median `1.1822` in both train and validation, and `0` rows have `ratio < 0.95`.
- Extreme high ratios occur when city pairs have abnormally close coordinates while `distance` is floored at **`70.0` miles**:
  - Train (`ratio > 2.0`: `22` rows, `ratio > 3.0`: `12` rows): all `12` top rows (`ratio = 9.635`) are `New Orleans <-> Shreveport` (`distance = 70.0`, `haversine = 7.265`).
  - Validation (`ratio > 2.0`: `16` rows, `ratio > 3.0`: `11` rows): top `3` rows (`ratio = 78.501`) are `New York <-> Allentown` (`distance = 70.0`, `haversine = 0.892`), followed by `8` `New Orleans <-> Shreveport` rows (`ratio = 9.635`).
- **Which variable drives `posted_rate`?** On train rows with `ratio > 2.0` (`n=22`), median `posted_rate / distance` is **`$3.160/mi`** (consistent with normal `<100 mi` loads at `$2.948/mi`), whereas median `posted_rate / haversine` is `$27.817/mi`. Thus **`posted_rate` follows reported `distance`**, and extreme `distance_ratio` is an artifact of city coordinate placement + the 70-mile floor.

## 7. Cities, Coordinates, Validation-Only Cities, and December Lane

- **Cities**: `64` cities in train, `72` in validation (`0` train-only cities; all `64` train cities appear in validation). Every city has a single constant `(lat, lon)` across all rows (`0` inconsistencies), though several coordinates are geographically shifted (e.g., `San Francisco` at `35.197, -121.698`, `Chicago` at `40.512, -86.867`, `Boston` & `Providence` sharing `lon = -69.500`).
- **Validation-only cities (`8` cities, `1,447` rows = `12.06%`)**: `Allentown` (90 pu / 81 de), `Charlotte` (88/88), `Chicago` (75/104), `Jackson` (118/75), `Knoxville` (93/77), `Laredo` (89/106), `Norfolk` (88/84), `San Diego` (84/107). Across lanes, `736` of `4,214` validation `(pickup, delivery)` pairs are unseen in train (`1,461` rows = `12.17%`).
- **December lane (`Lexington -> Fort Wayne`)**:
  - Train has `32` `Lexington -> Fort Wayne` rows (`21` Dry Van, `3` Flatbed, `8` Reefer) and `35` reverse (`Fort Wayne -> Lexington`) rows; validation has `12` rows.
  - Train `Lexington -> Fort Wayne` has `haversine = 299.40` mi and `distance` mean `363.67` mi (range `346.3–384.5`), closely matching December's fixed `distance = 360.0`.
  - Train Dry Van (`n=21`) averaged `$823.31` (median `$807.89`, `$2.262/mi`), noting train `market_index` averaged `1.083` vs `0.927` in Nov–Dec.

## 8. Train vs. Validation Shift (Unlabeled Feature Diagnostics)

- **Numeric Shift (KS & PSI)**:
  - `market_index`: Massive shift (`PSI = 5.1047`, `KS = 0.4832`, `p < 1e-16`, `SMD = -1.205`), dropping from train mean `1.0834` (range `0.676–1.468`) to validation mean `0.9269` (`2025-11` mean `0.9187`, `2025-12` mean `0.9347`, max `1.099`). Note `2025-09` (`0.8930`) and `2025-10` (`0.9575`) in train already resemble validation's `market_index` regime!
  - `quote_signal`: Small-to-moderate distributional shift (`KS = 0.0459`, `PSI = 0.0407`) driven by its narrower std (`0.291` -> `0.220`) and loss of distance correlation.
  - `distance`, `haversine_miles`, `distance_ratio`, `abs_weight`: Minimal shift (`PSI < 0.001`).
- **Categorical Shift**: `equipment` is virtually identical (`PSI = 0.00006`, `TVD = 0.0033`), while `pickup` (`PSI = 0.549`, `TVD = 0.068`) and `delivery` (`PSI = 0.547`, `TVD = 0.067`) shift due to the 8 validation-only cities (`~12%` of rows).
- **Adversarial Validation (5-fold StratifiedKFold ROC-AUC, excluding `date`/`load_id`)**:
  - `HistGradientBoostingClassifier` (all non-date features): **`AUC = 0.8471 +/- 0.0060`** (LogisticRegression: `0.8019 +/- 0.0056`). Top permutation importances: `market_index` (`0.2724`), `quote_signal` (`0.0488`), `distance` (`0.0174`), `pickup` (`0.0134`), `delivery` (`0.0125`).
  - Excluding `market_index`: `HGB AUC = 0.6945 +/- 0.0059` (primarily driven by `quote_signal` and the 8 new cities).

## Implications for Modeling (Next Phases)
1. **Validation Split**: Must respect temporal ordering (`2025-09`/`2025-10` holdout or rolling forward CV) **and** explicitly evaluate cold-start city generalization (e.g., Group/city-holdout checks mimicking the 8 unseen cities) because naive random K-fold would leak both time regimes (`market_index`, seasonal curves) and city identities.
2. **Target & Loss**: Model `log(posted_rate)` or use a robust/relative loss (Huber / MAE on log-rate, plus evaluating RMSE/MAE/MAPE/RMSLE) to prevent the ~1.7% extreme multiplicative outliers (`0.2x–4.6x`) from distorting predictions.
3. **Cleaning & Features**:
   - Convert negative `weight` to `abs(weight)` (preserving an optional `weight_was_negative` / `weight_is_missing` / `weight_at_cap` flag if helpful).
   - Treat `distance` as primary mileage driver (since `posted_rate` tracks `distance`, not `haversine_miles`); avoid dividing by `haversine` or letting `distance_ratio` distort rate estimates.
   - Test **dropping `quote_signal`** vs keeping it via strict temporal CV — EDA strongly suggests it is a spurious month-flipping distractor.
   - Explicit fallback path for December predictions (`data/december_chart_inputs.csv`), which lacks `lat/lon`, `market_index`, and `quote_signal`.

## Generated Figures
- [01_target_and_log_target.png](file:///c:/Users/LOKESH/Downloads/spotter-freight-rate/reports/figures/01_target_and_log_target.png)
- [02_temporal_patterns.png](file:///c:/Users/LOKESH/Downloads/spotter-freight-rate/reports/figures/02_temporal_patterns.png)
- [03_feature_relationships.png](file:///c:/Users/LOKESH/Downloads/spotter-freight-rate/reports/figures/03_feature_relationships.png)
- [04_weight_analysis.png](file:///c:/Users/LOKESH/Downloads/spotter-freight-rate/reports/figures/04_weight_analysis.png)
- [05_distance_anomalies.png](file:///c:/Users/LOKESH/Downloads/spotter-freight-rate/reports/figures/05_distance_anomalies.png)
- [06_shift_and_cities.png](file:///c:/Users/LOKESH/Downloads/spotter-freight-rate/reports/figures/06_shift_and_cities.png)
