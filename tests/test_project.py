
import json
import pandas as pd
import pytest
from src.main import DataValidationError, generate_dataset, engineer_features, evaluate_models, load_config, validate_data

def cfg(n=500):
    return {"record_count": n, "random_seed": 42, "test_size": 0.2,
            "output_dir": "outputs", "data_dir": "data", "target_column": "delivery_minutes"}

def test_generates_35000_records():
    df = generate_dataset(cfg(35000))
    assert len(df) == 35000
    validate_data(df)

def test_feature_engineering_adds_expected_columns():
    df = generate_dataset(cfg())
    result = engineer_features(df)
    for col in ["hour_sin", "hour_cos", "amount_per_item",
                "distance_per_item", "traffic_distance_interaction", "is_peak_period"]:
        assert col in result.columns
    assert result["amount_per_item"].notna().all()

def test_duplicate_ids_are_rejected():
    df = generate_dataset(cfg())
    df.loc[1, "order_id"] = df.loc[0, "order_id"]
    with pytest.raises(DataValidationError):
        validate_data(df)

def test_zero_distance_is_rejected():
    df = generate_dataset(cfg())
    df.loc[0, "distance_km"] = 0
    with pytest.raises(DataValidationError):
        validate_data(df)

def test_model_comparison_returns_r2():
    df = generate_dataset(cfg(600))
    result = evaluate_models(df, 0.2, 42)
    assert -1 <= result["baseline"]["r2"] <= 1
    assert -1 <= result["engineered"]["r2"] <= 1
    assert "r2_change" in result

def test_invalid_config_rejected(tmp_path):
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg(50)))
    with pytest.raises(DataValidationError):
        load_config(p)
