from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from disaster_ai.config import DATA_DIR, MODEL_DIR
from disaster_ai.data import generate_demo_dataset, load_dataset
from disaster_ai.forecasting import forecast_next_days, load_model, make_allocation_recommendations, train_and_evaluate
from disaster_ai.impact import estimate_portfolio_impact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train disaster resource demand forecasting models.")
    parser.add_argument("--data", default=str(DATA_DIR / "demo_daily_demand.csv"), help="Input CSV path.")
    parser.add_argument("--horizon", type=int, default=14, choices=range(7, 31), metavar="[7-30]", help="Forecast horizon in days.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        print("Demo data missing; generating it first.")
        generate_demo_dataset(output_path=data_path)

    df = load_dataset(data_path)
    result = train_and_evaluate(df, MODEL_DIR)
    model_bundle = load_model(result.model_path)
    forecast = forecast_next_days(df, model_bundle, horizon=args.horizon)
    allocation = make_allocation_recommendations(forecast)
    impact = estimate_portfolio_impact(allocation)

    forecast.to_csv(DATA_DIR / "latest_forecast.csv", index=False)
    allocation.to_csv(DATA_DIR / "latest_allocation.csv", index=False)
    (DATA_DIR / "impact_report.json").write_text(json.dumps(impact, indent=2), encoding="utf-8")

    print(f"Model: {result.model_name}")
    print(json.dumps(result.metrics, indent=2))
    print(f"Saved model: {result.model_path}")
    print(f"Saved forecast: {DATA_DIR / 'latest_forecast.csv'}")
    print(f"Saved allocation plan: {DATA_DIR / 'latest_allocation.csv'}")
    print(f"Projected impact: {json.dumps(impact, indent=2)}")


if __name__ == "__main__":
    main()

