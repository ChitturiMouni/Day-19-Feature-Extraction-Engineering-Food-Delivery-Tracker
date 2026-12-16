
"""Day 19 feature engineering for Food Delivery Tracker."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {
    "order_id", "order_time", "distance_km", "order_amount", "item_count",
    "restaurant_prep_minutes", "courier_experience_years", "traffic_index",
    "rain_mm", "delivery_minutes"
}

class DataValidationError(ValueError):
    """Invalid configuration or dataset."""

def load_config(path: Path) -> dict:
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuration file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DataValidationError(f"Invalid JSON configuration: {exc}") from exc
    if not isinstance(cfg.get("record_count"), int) or cfg["record_count"] < 100:
        raise DataValidationError("record_count must be an integer of at least 100.")
    if not 0.1 <= float(cfg.get("test_size", 0)) <= 0.5:
        raise DataValidationError("test_size must be between 0.1 and 0.5.")
    return cfg

def generate_dataset(cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["random_seed"])
    n = cfg["record_count"]
    timestamps = pd.date_range("2026-01-01", periods=n, freq="8min")
    distance = rng.gamma(2.2, 2.0, n).clip(0.3, 30)
    amount = rng.lognormal(5.7, 0.45, n).clip(40, 2500)
    items = rng.integers(1, 9, n)
    prep = rng.normal(14, 4, n).clip(3, 35)
    experience = rng.uniform(0, 12, n)
    traffic = rng.uniform(0.1, 1.0, n)
    rain = rng.exponential(1.2, n).clip(0, 12)
    hour = timestamps.hour.to_numpy()
    weekday = timestamps.dayofweek.to_numpy()
    # Delivery time is generated from interpretable operational effects.
    peak = np.where(((hour >= 11) & (hour <= 14)) | ((hour >= 18) & (hour <= 21)), 1.0, 0.0)
    minutes = (
        8.0 + 2.15 * distance + 0.72 * prep + 2.8 * traffic
        + 0.55 * rain + 2.2 * peak
        + 1.4 * (distance * traffic / 5.0)
        + 0.35 * (prep * items / 5.0)
        - 0.22 * experience
        + rng.normal(0, 3.0, n)
    ).clip(8, 150)
    return pd.DataFrame({
        "order_id": np.arange(1, n + 1),
        "order_time": timestamps,
        "distance_km": distance.round(3),
        "order_amount": amount.round(2),
        "item_count": items,
        "restaurant_prep_minutes": prep.round(2),
        "courier_experience_years": experience.round(2),
        "traffic_index": traffic.round(3),
        "rain_mm": rain.round(2),
        "delivery_minutes": minutes.round(2)
    })

def validate_data(df: pd.DataFrame) -> None:
    missing = REQUIRED - set(df.columns)
    if missing:
        raise DataValidationError(f"Missing required columns: {sorted(missing)}")
    if df.empty:
        raise DataValidationError("Dataset is empty.")
    if df["order_id"].isna().any() or df["order_id"].duplicated().any():
        raise DataValidationError("order_id must be non-null and unique.")
    numeric = sorted(REQUIRED - {"order_id", "order_time"})
    if not all(pd.api.types.is_numeric_dtype(df[c]) for c in numeric):
        raise DataValidationError("All measurement and target columns must be numeric.")
    if not np.isfinite(df[numeric].to_numpy(dtype=float)).all():
        raise DataValidationError("Numeric columns contain missing or non-finite values.")
    if (df["distance_km"] <= 0).any() or (df["item_count"] <= 0).any():
        raise DataValidationError("distance_km and item_count must be positive.")

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create ratios, date components, cyclical time and interaction features."""
    validate_data(df)
    out = df.copy()
    dt = pd.to_datetime(out["order_time"], errors="coerce")
    if dt.isna().any():
        raise DataValidationError("order_time contains invalid timestamps.")
    hour = dt.dt.hour + dt.dt.minute / 60.0
    weekday = dt.dt.dayofweek
    out["order_hour"] = hour
    out["order_weekday"] = weekday
    out["is_weekend"] = (weekday >= 5).astype(int)
    out["is_peak_period"] = (((hour >= 11) & (hour <= 14)) | ((hour >= 18) & (hour <= 21))).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    out["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    out["amount_per_item"] = out["order_amount"] / out["item_count"]
    out["distance_per_item"] = out["distance_km"] / out["item_count"]
    out["traffic_distance_interaction"] = out["traffic_index"] * out["distance_km"]
    out["rain_distance_interaction"] = out["rain_mm"] * out["distance_km"]
    out["prep_item_interaction"] = out["restaurant_prep_minutes"] * out["item_count"]
    out["courier_speed_proxy"] = 1.0 / (out["courier_experience_years"] + 1.0)
    return out

def evaluate_models(df: pd.DataFrame, test_size: float, seed: int) -> dict:
    """Compare a raw-feature baseline with engineered features on one fixed holdout."""
    engineered = engineer_features(df)
    target = df["delivery_minutes"]
    baseline_cols = [
        "distance_km", "order_amount", "item_count", "restaurant_prep_minutes",
        "courier_experience_years", "traffic_index", "rain_mm"
    ]
    engineered_cols = baseline_cols + [
        "order_hour", "order_weekday", "is_weekend", "is_peak_period",
        "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
        "amount_per_item", "distance_per_item", "traffic_distance_interaction",
        "rain_distance_interaction", "prep_item_interaction", "courier_speed_proxy"
    ]
    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=seed)
    results = {}
    for label, cols in [("baseline", baseline_cols), ("engineered", engineered_cols)]:
        model = RandomForestRegressor(
            n_estimators=120, min_samples_leaf=2, max_features=0.9,
            random_state=seed, n_jobs=-1
        )
        model.fit(engineered.iloc[train_idx][cols], target.iloc[train_idx])
        pred = model.predict(engineered.iloc[test_idx][cols])
        results[label] = {
            "r2": float(r2_score(target.iloc[test_idx], pred)),
            "mae_minutes": float(mean_absolute_error(target.iloc[test_idx], pred)),
            "rmse_minutes": float(np.sqrt(mean_squared_error(target.iloc[test_idx], pred))),
            "feature_count": len(cols)
        }
    results["r2_change"] = results["engineered"]["r2"] - results["baseline"]["r2"]
    results["interpretation"] = (
        "Engineered features improved holdout R-squared."
        if results["r2_change"] > 0 else
        "Engineered features did not improve holdout R-squared in this run; inspect features and validation design."
    )
    return results

def run(config_path: Path) -> dict:
    cfg = load_config(config_path)
    started = time.perf_counter()
    df = generate_dataset(cfg)
    validate_data(df)
    model_results = evaluate_models(df, float(cfg["test_size"]), int(cfg["random_seed"]))
    engineered = engineer_features(df)
    elapsed = time.perf_counter() - started

    data_path = ROOT / cfg["data_dir"] / "food_delivery_35000.csv"
    output_dir = ROOT / cfg["output_dir"]
    data_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(data_path, index=False)
    engineered.to_csv(output_dir / "food_delivery_engineered_features.csv", index=False)
    report = {
        "records_processed": int(len(df)),
        "target": cfg["target_column"],
        "holdout_test_size": float(cfg["test_size"]),
        "model_comparison": model_results,
        "engineered_features": [
            "date/time components", "weekend and peak-period flags", "cyclical hour and weekday",
            "amount per item", "distance per item", "traffic-distance interaction",
            "rain-distance interaction", "prep-time-item interaction", "courier speed proxy"
        ],
        "elapsed_seconds": round(elapsed, 4),
        "dataset_file": str(data_path.relative_to(ROOT)),
        "engineered_dataset_file": str((output_dir / "food_delivery_engineered_features.csv").relative_to(ROOT))
    }
    report_path = output_dir / "feature_engineering_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Processed {len(df):,} records in {elapsed:.4f} seconds")
    print(f"Baseline R-squared: {model_results['baseline']['r2']:.4f}")
    print(f"Engineered R-squared: {model_results['engineered']['r2']:.4f}")
    print(model_results["interpretation"])
    print(f"Report: {report_path}")
    return report

def main():
    parser = argparse.ArgumentParser(description="Food Delivery Tracker feature engineering")
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()
    path = Path(args.config)
    run(path if path.is_absolute() else ROOT / path)

if __name__ == "__main__":
    main()
