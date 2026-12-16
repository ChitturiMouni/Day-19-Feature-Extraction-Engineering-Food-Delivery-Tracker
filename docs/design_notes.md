# Design Notes

- Generate deterministic synthetic records using a fixed seed.
- Validate schema, unique order IDs, finite numeric values, positive denominators, and timestamps.
- Engineer time components, cyclical encodings, ratios, and operational interactions.
- Exclude the target from all feature sets to prevent target leakage.
- Compare baseline and engineered Random Forest models on identical train/test indices.
- Record R-squared, MAE, RMSE, feature counts, and elapsed runtime in JSON.
