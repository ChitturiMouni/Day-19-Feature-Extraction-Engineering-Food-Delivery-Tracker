# Day 19 – Feature Extraction Engineering: Food Delivery Tracker

A Python/scikit-learn project that engineers date/time components, ratios, cyclical variables, and operational interactions for 35,000 synthetic delivery orders. It compares a raw-feature baseline model with an engineered-feature model using a fixed holdout set and reports R-squared, MAE, RMSE, and runtime.

## Features
- 35,000 reproducible synthetic records by default.
- Date/time components: hour, weekday, weekend, peak-period flags.
- Cyclical encodings for hour and weekday.
- Ratios: order amount per item and delivery distance per item.
- Interactions: traffic × distance, rain × distance, preparation time × item count.
- Courier experience proxy.
- Baseline vs engineered Random Forest comparison using the same train/test split.
- Input validation, JSON settings, tests, GitHub Actions, error handling, runtime report, design notes, and trade-offs.

## Windows PowerShell – one-command pipeline
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py -m src.main --config config.json
py -m pytest -v
```
If activation is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate again.

## Outputs
- `data/food_delivery_35000.csv`
- `outputs/food_delivery_engineered_features.csv`
- `outputs/feature_engineering_report.json`

The report records actual R-squared scores and runtime on your machine. Results are not hard-coded; they depend on the generated data and software/hardware environment.

## Model evaluation and leakage prevention
The target is `delivery_minutes`. It is excluded from all feature columns. Both models use the same train/test indices, target, and Random Forest settings. The engineered model receives only features derived from available input columns. This synthetic demonstration does not establish that the engineered features will improve R-squared on real operational data.

## Security and validation
Uses synthetic data and local files only; no credentials, network endpoints, or dynamic code execution. Validates required columns, unique order IDs, finite numeric values, positive distance/item counts, configuration ranges, and valid timestamps.

## Trade-offs
Ratios can become unstable when denominators are zero, so positive distance and item counts are enforced. Cyclical encodings preserve time wrap-around but may be redundant with raw time components. Interaction features improve expressiveness but can add noise. Use domain review and cross-validation before production deployment.
