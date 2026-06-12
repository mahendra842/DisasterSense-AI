from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import MODEL_DIR, RESOURCE_POLICIES
from .features import TARGET, build_model_frame, encode_features


class RidgeFallbackRegressor:
    """Small deterministic regressor used when optional ML libraries are unavailable."""

    def __init__(self, alpha: float = 12.0):
        self.alpha = alpha
        self.coef_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "RidgeFallbackRegressor":
        values = x.to_numpy(dtype=float)
        self.mean_ = values.mean(axis=0)
        self.scale_ = values.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        z = (values - self.mean_) / self.scale_
        z = np.c_[np.ones(len(z)), z]
        penalty = np.eye(z.shape[1]) * self.alpha
        penalty[0, 0] = 0
        target = np.log1p(y.to_numpy(dtype=float))
        self.coef_ = np.linalg.pinv(z.T @ z + penalty) @ z.T @ target
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Model must be fitted before prediction.")
        values = x.to_numpy(dtype=float)
        z = (values - self.mean_) / self.scale_
        z = np.c_[np.ones(len(z)), z]
        return np.maximum(0, np.expm1(z @ self.coef_))


def _make_regressor() -> tuple[Any, str]:
    try:
        from lightgbm import LGBMRegressor

        return LGBMRegressor(n_estimators=500, learning_rate=0.035, num_leaves=48, subsample=0.9, colsample_bytree=0.9, random_state=42), "lightgbm"
    except Exception:
        pass
    try:
        from xgboost import XGBRegressor

        return XGBRegressor(n_estimators=450, learning_rate=0.04, max_depth=5, subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror", random_state=42), "xgboost"
    except Exception:
        pass
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(max_iter=350, learning_rate=0.04, l2_regularization=0.08, random_state=42), "sklearn_hist_gradient_boosting"
    except Exception:
        return RidgeFallbackRegressor(), "ridge_fallback"


def metrics(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict[str, float]:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    err = true - pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(true), 1)) * 100)
    return {"mae": mae, "rmse": rmse, "mape": mape}


def permutation_importance(model: Any, x: pd.DataFrame, y: pd.Series, max_features: int = 12, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_pred = model.predict(x)
    base_mae = np.mean(np.abs(y.to_numpy() - base_pred))
    rows = []
    for col in x.columns:
        shuffled = x.copy()
        shuffled[col] = rng.permutation(shuffled[col].to_numpy())
        pred = model.predict(shuffled)
        score = np.mean(np.abs(y.to_numpy() - pred)) - base_mae
        rows.append({"feature": col, "importance": float(max(0, score))})
    return pd.DataFrame(rows).sort_values("importance", ascending=False).head(max_features)


@dataclass
class TrainingResult:
    model_name: str
    metrics: dict[str, float]
    feature_importance: pd.DataFrame
    residual_quantiles: dict[str, float]
    model_path: Path


def train_and_evaluate(df: pd.DataFrame, output_dir: Path | None = None) -> TrainingResult:
    if output_dir is None:
        output_dir = MODEL_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    frame, numeric_features, categorical_features = build_model_frame(df)
    cutoff = frame["date"].max() - pd.Timedelta(days=120)
    train = frame[frame["date"] <= cutoff]
    test = frame[frame["date"] > cutoff]

    x_train, columns = encode_features(train, numeric_features, categorical_features)
    x_test, _ = encode_features(test, numeric_features, categorical_features, columns=columns)
    y_train = train[TARGET]
    y_test = test[TARGET]

    model, model_name = _make_regressor()
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    report_metrics = metrics(y_test, pred)
    residual = y_test.to_numpy(dtype=float) - pred
    residual_quantiles = {
        "p10": float(np.quantile(residual, 0.10)),
        "p50": float(np.quantile(residual, 0.50)),
        "p90": float(np.quantile(residual, 0.90)),
    }
    sample_index = x_test.sample(min(750, len(x_test)), random_state=42).index
    importance = permutation_importance(model, x_test.loc[sample_index], y_test.loc[sample_index])

    bundle = {
        "model": model,
        "model_name": model_name,
        "columns": columns,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "metrics": report_metrics,
        "residual_quantiles": residual_quantiles,
        "trained_at": pd.Timestamp.utcnow().isoformat(),
    }
    model_path = output_dir / "resource_demand_model.pkl"
    with model_path.open("wb") as f:
        pickle.dump(bundle, f)

    (output_dir / "metrics.json").write_text(json.dumps(report_metrics, indent=2), encoding="utf-8")
    (output_dir / "residual_quantiles.json").write_text(json.dumps(residual_quantiles, indent=2), encoding="utf-8")
    importance.to_csv(output_dir / "feature_importance.csv", index=False)
    return TrainingResult(model_name, report_metrics, importance, residual_quantiles, model_path)


def load_model(model_path: Path | str) -> dict[str, Any]:
    with Path(model_path).open("rb") as f:
        return pickle.load(f)


def make_allocation_recommendations(forecast: pd.DataFrame, inventory: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    inventory_lookup = {}
    if inventory is not None and not inventory.empty:
        inventory_lookup = {(r.district, r.resource): r.inventory_units for r in inventory.itertuples()}

    grouped = forecast.groupby(["district", "state", "resource", "lat", "lon"], observed=True)
    for keys, group in grouped:
        district, state, resource, lat, lon = keys
        policy = RESOURCE_POLICIES[resource]
        demand = float(group["predicted_demand"].sum())
        upper = float(group["upper_bound"].sum())
        recommended = int(np.ceil(upper * (1 + policy.buffer_ratio)))
        on_hand = int(inventory_lookup.get((district, resource), recommended * 0.35))
        gap = max(0, recommended - on_hand)
        beneficiaries = int(gap * policy.people_per_unit)
        cost = int(gap * policy.unit_cost_inr)
        risk_score = min(100, int(35 + group["severity_index"].mean() * 55 + group["flood_alert"].max() * 10 + group["cyclone_alert"].max() * 10))
        rows.append(
            {
                "district": district,
                "state": state,
                "resource": resource,
                "lat": lat,
                "lon": lon,
                "forecast_units": int(round(demand)),
                "recommended_units": recommended,
                "inventory_units": on_hand,
                "allocation_gap_units": gap,
                "beneficiaries_served": beneficiaries,
                "estimated_cost_inr": cost,
                "risk_score": risk_score,
                "priority": "High" if risk_score >= 75 or gap > recommended * 0.55 else "Medium" if risk_score >= 55 else "Watch",
            }
        )
    return pd.DataFrame(rows).sort_values(["priority", "risk_score", "allocation_gap_units"], ascending=[True, False, False])


def forecast_next_days(df: pd.DataFrame, model_bundle: dict[str, Any], horizon: int = 14) -> pd.DataFrame:
    """Create scenario forecasts using recent patterns and the trained tabular model."""
    history = df.sort_values(["district", "resource", "date"]).copy()
    last_date = history["date"].max()
    future_rows = []
    recent_weather = history.groupby(["district", "resource"], observed=True).tail(30)

    for (district, resource), group in recent_weather.groupby(["district", "resource"], observed=True):
        meta = group.iloc[-1].to_dict()
        for step in range(1, horizon + 1):
            weather = group.sample(1, random_state=100 + step).iloc[0].to_dict()
            row = dict(meta)
            row.update({k: weather[k] for k in ["rainfall_mm", "rainfall_3d_mm", "rainfall_7d_mm", "river_anomaly", "temperature_c", "flood_alert", "cyclone_alert", "incident_count", "severity_index"]})
            row["date"] = last_date + pd.Timedelta(days=step)
            row["demand_units"] = group["demand_units"].tail(7).mean()
            future_rows.append(row)

    extended = pd.concat([history, pd.DataFrame(future_rows)], ignore_index=True)
    frame, numeric_features, categorical_features = build_model_frame(extended)
    future = frame[frame["date"] > last_date].copy()
    x_future, _ = encode_features(future, numeric_features, categorical_features, columns=model_bundle["columns"])
    pred = model_bundle["model"].predict(x_future)
    q = model_bundle["residual_quantiles"]
    future["predicted_demand"] = np.maximum(0, pred)
    future["lower_bound"] = np.maximum(0, pred + q["p10"])
    future["upper_bound"] = np.maximum(0, pred + q["p90"])
    return future
