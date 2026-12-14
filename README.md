# Spotter Freight Rate Prediction Challenge

Machine Learning Engineer assessment repository for predicting truckload freight rates (`posted_rate`) on unseen validation loads and a 31-day December 2025 benchmark series.

## Project Structure

```text
.
├── data/
│   ├── train_test.csv                      # 48,000 labeled development rows
│   ├── validation.csv                      # 12,000 unlabeled validation rows
│   ├── validation_predictions_template.csv # Output ID template (TE-000001..TE-012000)
│   └── december_chart_inputs.csv           # 31 fixed-lane rows for 2025-12-01..2025-12-31
├── docs/
│   └── DECISIONS.md                        # Engineering decisions & assumptions log
├── models/                                 # Saved model artifacts
├── reports/
│   └── figures/                            # Exploratory & diagnostic plots
├── src/
│   ├── config.py                           # Paths, random seed, and schema constants
│   └── data.py                             # Dataset loaders with date parsing
├── requirements.txt
└── score.py                                # Unmodified copy of spotter_assessment_validator.py
```

## Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Verify Data Loading & Shapes

```bash
python -m src.data
```

## Scorer Validation

Once `validation_predictions.csv` and `data/december_chart_inputs.csv` are populated:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
