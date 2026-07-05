# iPhone Resale Price Prediction

Predicting the resale value of used iPhones from device attributes (model, storage,
condition, battery health, age, etc.), and classifying listings into price brackets.

> **Note on data:** This repo uses a synthetic (mock) dataset (`data/generate_data.py`)
> generated to mirror realistic resale-market patterns, since the original project's
> dataset was not publicly shareable. All modeling code and methodology are unchanged.

## Problem

Given a used iPhone's specs and condition, predict:
1. **Regression** — the expected resale price (USD)
2. **Classification** — which price bracket it falls into (`Budget`, `Mid-range`,
   `Premium`, `Flagship`)

## Dataset

1,200 synthetic listings across iPhone 11–15, with:

| Feature | Description |
|---|---|
| `model` | iPhone model |
| `storage_gb` | 64 / 128 / 256 / 512 GB |
| `age_months` | Months since original purchase |
| `battery_health_pct` | Battery health (%) |
| `condition` | Poor / Fair / Good / Excellent / Like New |
| `has_original_box` | Included original packaging |
| `screen_cracked` | Visible screen damage |
| `unlocked` | Carrier-unlocked vs. locked |
| `num_previous_owners` | Number of prior owners |
| `price_usd` | Target (regression) |
| `price_bracket` | Target (classification), intentionally imbalanced |

Regenerate the dataset any time with:

```bash
python data/generate_data.py
```

## Methodology

- **Random Forest Regressor** for price prediction, evaluated with **5-fold cross-validation**
  (MAE, R²).
- **Random Forest Classifier** for price-bracket prediction, with **SMOTE** to correct
  class imbalance (the `Budget` bracket is naturally rare), evaluated with **stratified
  5-fold CV** (macro F1) plus a held-out test report.

## Results (on synthetic data)

| Task | Metric | Score |
|---|---|---|
| Regression | MAE | ~$67 |
| Regression | R² | ~0.89 |
| Classification | Macro F1 (5-fold CV) | ~0.62 |
| Classification | Hold-out accuracy | ~0.72 |

`model_enc` (device model) and `storage_gb` are the strongest price drivers, followed by
condition and screen damage — consistent with intuition about the resale market.

## Project structure

```
├── data/
│   ├── generate_data.py       # synthetic data generator
│   └── iphone_resale_data.csv # generated dataset
├── src/
│   ├── preprocessing.py       # shared feature encoding
│   ├── train_regression.py    # RF regressor + 5-fold CV
│   └── train_classification.py# RF classifier + SMOTE + stratified CV
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
python data/generate_data.py
PYTHONPATH=src python src/train_regression.py
PYTHONPATH=src python src/train_classification.py
```

## Background

Originally developed as a team project analyzing real-world iPhone resale listings,
applying regression and classification models to a class-imbalanced dataset.
This public version reproduces the pipeline on synthetic data.

## License

MIT
