# Decisions & Assumptions Log — Spotter Freight Rate Prediction Challenge

This document records engineering decisions, modeling assumptions, data-handling choices, and trade-offs made across each phase of the Spotter Machine Learning Engineer assessment.

---

## Phase 1 — Repository & Environment Setup

- **CSV placement**: Moved the four provided hyphenated CSVs into `data/` using underscore filenames (`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`) without editing their contents, avoiding duplicate data files in the repository root.
- **Scorer integrity**: Created `score.py` as a byte-for-byte unmodified copy of `spotter_assessment_validator.py` (identical SHA256: `F73AF4F34ACF0C43CDD6E2CD6B2C0EC8B9DA4420FD6FDCD69BD86E14D4868634`). Kept the original assessment PDF, README, and validator file untouched in root for reference.
- **Git tracking**: Included `data/*.csv` in version control so the repo is immediately runnable upon clone, while ignoring `.venv/`, Python caches, and generated `scorer_results/` in `.gitignore`. Added `.gitkeep` files to preserve `models/` and `reports/figures/`.
- **Environment & Seed**: Initialized Python `3.12.0` virtual environment (`.venv`) with `requirements.txt` (`matplotlib==3.11.2`, `numpy==2.5.5`, `pandas==2.3.3`) and standardized `RANDOM_SEED = 42` in `src/config.py`.

