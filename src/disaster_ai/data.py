from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, DISTRICTS, RESOURCES


def generate_demo_dataset(output_path: Path | None = None, seed: int = 42) -> pd.DataFrame:
    """Generate realistic daily demand data for flood and cyclone relief operations."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", "2025-12-31", freq="D")
    rows: list[dict] = []

    resource_multipliers = {
        "medical_kits": 0.22,
        "dry_rations": 0.48,
        "drinking_water": 1.20,
        "tarpaulins": 0.18,
        "ors": 0.75,
    }

    for district_meta in DISTRICTS:
        pop_scale = district_meta["population"] / 1_000_000
        access_penalty = 1.0 + (1.0 - district_meta["road_access"]) * 0.35
        district_noise = rng.normal(0, 0.04)

        for date in dates:
            doy = date.dayofyear
            monsoon = max(0.0, math.sin((doy - 150) / 365 * 2 * math.pi))
            cyclone_season = 1.0 if date.month in [5, 10, 11] else 0.0
            heatwave = 1.0 if date.month in [4, 5, 6] else 0.0

            rainfall = max(0, rng.gamma(2.0, 6.0) + monsoon * rng.gamma(5.0, 10.0) + cyclone_season * rng.gamma(1.5, 16.0))
            rainfall_3d = rainfall + max(0, rng.normal(monsoon * 55, 15))
            rainfall_7d = rainfall_3d + max(0, rng.normal(monsoon * 100, 35))
            river_anomaly = max(0, (rainfall_7d - 120) / 100) + rng.normal(0, 0.08)
            flood_alert = int(rainfall_3d > 110 or rainfall_7d > 210 or river_anomaly > 1.2)
            cyclone_alert = int(cyclone_season and rng.random() < 0.12 + 0.25 * min(rainfall / 120, 1))
            incident_count = rng.poisson(0.12 + flood_alert * 2.2 + cyclone_alert * 1.5 + monsoon * 0.45)
            severity_index = min(1.0, 0.12 * incident_count + 0.35 * flood_alert + 0.25 * cyclone_alert + max(0, river_anomaly) * 0.18)

            for resource in RESOURCES:
                resource_factor = resource_multipliers[resource]
                if resource == "drinking_water":
                    resource_weather = 1.0 + heatwave * 0.35 + flood_alert * 0.25
                elif resource == "ors":
                    resource_weather = 1.0 + heatwave * 0.45 + rainfall_7d / 500
                elif resource == "tarpaulins":
                    resource_weather = 1.0 + flood_alert * 0.80 + cyclone_alert * 0.95
                else:
                    resource_weather = 1.0 + severity_index * 0.75

                baseline = 32 * pop_scale * resource_factor
                disaster_lift = (1100 * severity_index + 180 * flood_alert + 220 * cyclone_alert) * pop_scale * resource_factor
                vulnerable_lift = 1.0 + district_meta["vulnerable_share"] * 0.75
                demand = (baseline + disaster_lift) * vulnerable_lift * access_penalty * resource_weather
                demand *= 1 + district_noise + rng.normal(0, 0.06)
                demand = max(0, int(round(demand)))

                rows.append(
                    {
                        "date": date,
                        "district": district_meta["district"],
                        "state": district_meta["state"],
                        "lat": district_meta["lat"],
                        "lon": district_meta["lon"],
                        "population": district_meta["population"],
                        "vulnerable_share": district_meta["vulnerable_share"],
                        "road_access": district_meta["road_access"],
                        "resource": resource,
                        "rainfall_mm": round(rainfall, 2),
                        "rainfall_3d_mm": round(rainfall_3d, 2),
                        "rainfall_7d_mm": round(rainfall_7d, 2),
                        "river_anomaly": round(river_anomaly, 3),
                        "temperature_c": round(26 + heatwave * 8 + rng.normal(0, 3), 1),
                        "flood_alert": flood_alert,
                        "cyclone_alert": cyclone_alert,
                        "incident_count": int(incident_count),
                        "severity_index": round(severity_index, 3),
                        "warehouse_distance_km": round(25 + (1 - district_meta["road_access"]) * 120 + rng.normal(0, 8), 1),
                        "lead_time_days": round(1.2 + (1 - district_meta["road_access"]) * 3.0 + severity_index * 1.5, 2),
                        "demand_units": demand,
                    }
                )

    df = pd.DataFrame(rows)
    if output_path is None:
        output_path = DATA_DIR / "demo_daily_demand.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def load_dataset(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values(["district", "resource", "date"]).reset_index(drop=True)
