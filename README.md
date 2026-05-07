# Retail Turnover Forecast

This folder contains a modular CatBoost forecasting pipeline for the competition task:
predict November retail turnover and write a submission file with columns `new_id,rto`.

## Run

```powershell
python train_forecast.py --output-path test.csv --threads 12
```

Faster iteration:

```powershell
python train_forecast.py --iterations 250 --learning-rate 0.07 --threads 12 --output-path test.csv
```

GPU, if CatBoost can see a CUDA device:

```powershell
python train_forecast.py --task-type GPU --devices 0 --iterations 2500 --output-path test.csv
```

## Current Validation

The script validates by training on months before `10` and predicting month `10`.
The current generated `test.csv` used this configuration:

- CatBoost log-target model with lag, rolling, momentum, store, and categorical features.
- Latest-month baseline calibrated on month 10.
- Region-specific uplift calibration.
- Validation-selected blend of regional baseline and CatBoost.

Latest local holdout:

- Model-only MAPE: `7.47728`, score `92.52272`.
- Global calibrated baseline MAPE: `5.20483`.
- Segment blend MAPE: `4.72694`, score `95.27306`.

The final submission is written to `test.csv`; diagnostics and saved CatBoost models are in `models/`.
