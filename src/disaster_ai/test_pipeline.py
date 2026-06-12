from disaster_ai.data import generate_demo_dataset
from disaster_ai.features import build_model_frame
from disaster_ai.forecasting import metrics


def test_demo_dataset_has_expected_grain(tmp_path):
    df = generate_demo_dataset(tmp_path / "demo.csv", seed=7)
    assert {"date", "district", "resource", "demand_units"}.issubset(df.columns)
    assert df["district"].nunique() >= 4
    assert df["resource"].nunique() == 5


def test_feature_frame_adds_lags(tmp_path):
    df = generate_demo_dataset(tmp_path / "demo.csv", seed=8)
    frame, numeric, categorical = build_model_frame(df)
    assert "demand_lag_7" in numeric
    assert "district" in categorical
    assert not frame["demand_lag_7"].isna().any()


def test_metrics_are_reasonable():
    report = metrics([100, 200, 300], [90, 210, 330])
    assert round(report["mae"], 2) == 16.67
    assert report["rmse"] > report["mae"]
    assert report["mape"] > 0

