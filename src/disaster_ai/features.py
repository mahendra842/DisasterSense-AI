from __future__ import annotations

import numpy as np
import pandas as pd


TARGET = "demand_units"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["dayofyear"] = out["date"].dt.dayofyear
    out["month"] = out["date"].dt.month
    out["weekofyear"] = out["date"].dt.isocalendar().week.astype(int)
    out["is_monsoon"] = out["month"].isin([6, 7, 8, 9]).astype(int)
    out["is_cyclone_season"] = out["month"].isin([5, 10, 11]).astype(int)
    out["sin_doy"] = np.sin(2 * np.pi * out["dayofyear"] / 365.25)
    out["cos_doy"] = np.cos(2 * np.pi * out["dayofyear"] / 365.25)
    return out


def add_lag_features(df: pd.DataFrame, lags: tuple[int, ...] = (1, 3, 7, 14, 30)) -> pd.DataFrame:
    out = df.sort_values(["district", "resource", "date"]).copy()
    group = out.groupby(["district", "resource"], observed=True)[TARGET]
    for lag in lags:
        out[f"demand_lag_{lag}"] = group.shift(lag)
    out["demand_roll_7_mean"] = group.transform(lambda s: s.shift(1).rolling(7).mean())
    out["demand_roll_14_mean"] = group.transform(lambda s: s.shift(1).rolling(14).mean())
    out["demand_roll_30_mean"] = group.transform(lambda s: s.shift(1).rolling(30).mean())
    return out


def build_model_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    out = add_lag_features(add_time_features(df))
    out["affected_population"] = out["population"] * out["vulnerable_share"]
    out["access_penalty"] = 1.0 - out["road_access"]
    out["weather_risk_index"] = (
        out["rainfall_3d_mm"] * 0.004
        + out["rainfall_7d_mm"] * 0.002
        + out["river_anomaly"].clip(lower=0) * 0.7
        + out["flood_alert"] * 1.4
        + out["cyclone_alert"] * 1.2
        + out["incident_count"] * 0.25
        + out["severity_index"] * 2.0
    )
    out["severity_population"] = out["severity_index"] * out["population"] / 1_000_000
    out["weather_population"] = out["weather_risk_index"] * out["population"] / 1_000_000
    out["access_weather"] = out["access_penalty"] * out["weather_risk_index"]
    out["lead_time_risk"] = out["lead_time_days"] * out["weather_risk_index"]
    out = out.dropna().reset_index(drop=True)
    numeric_features = [
        "population",
        "vulnerable_share",
        "road_access",
        "affected_population",
        "access_penalty",
        "rainfall_mm",
        "rainfall_3d_mm",
        "rainfall_7d_mm",
        "river_anomaly",
        "temperature_c",
        "flood_alert",
        "cyclone_alert",
        "incident_count",
        "severity_index",
        "warehouse_distance_km",
        "lead_time_days",
        "weather_risk_index",
        "severity_population",
        "weather_population",
        "access_weather",
        "lead_time_risk",
        "dayofyear",
        "month",
        "weekofyear",
        "is_monsoon",
        "is_cyclone_season",
        "sin_doy",
        "cos_doy",
        "demand_lag_1",
        "demand_lag_3",
        "demand_lag_7",
        "demand_lag_14",
        "demand_lag_30",
        "demand_roll_7_mean",
        "demand_roll_14_mean",
        "demand_roll_30_mean",
    ]
    categorical_features = ["district", "state", "resource"]
    return out, numeric_features, categorical_features


def encode_features(df: pd.DataFrame, numeric_features: list[str], categorical_features: list[str], columns: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    encoded = pd.get_dummies(df[numeric_features + categorical_features], columns=categorical_features, drop_first=False)
    if columns is not None:
        encoded = encoded.reindex(columns=columns, fill_value=0)
    return encoded.astype(float), list(encoded.columns)
