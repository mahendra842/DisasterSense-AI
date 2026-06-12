from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from disaster_ai.config import DATA_DIR
from disaster_ai.data import generate_demo_dataset


def main() -> None:
    output_path = DATA_DIR / "demo_daily_demand.csv"
    df = generate_demo_dataset(output_path=output_path)
    print(f"Generated {len(df):,} rows at {output_path}")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Districts: {df['district'].nunique()}, resources: {df['resource'].nunique()}")


if __name__ == "__main__":
    main()

