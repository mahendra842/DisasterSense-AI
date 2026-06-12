# System Design

## 1. Mission

Forecast district-wise demand for critical relief supplies 7 to 30 days ahead and recommend pre-positioned allocations that help NGOs and disaster authorities reduce response time, avoid stockouts, and reduce emergency procurement cost.

## 2. Focused Use Case

The initial implementation targets flood and cyclone relief resource demand across high-risk Indian districts in Odisha, Assam, Bihar, and Kerala. The model forecasts:

- Medical kits
- Dry rations
- Drinking water
- Tarpaulins
- ORS

The same architecture can be extended to maternal-health supplies, PHC emergency stock, shelter kits, rescue boats, or volunteer teams.

## 3. Architecture

```text
Open data and operations feeds
  |-- NDMA incident logs
  |-- IMD rainfall and forecasts
  |-- River gauge / flood alerts
  |-- Census / SEDAC population layers
  |-- Bhuvan / ISRO / OSM geospatial layers
  |-- NGO inventory, deliveries, stockouts
        |
        v
Dataset engineering
  |-- schema normalization
  |-- missing-value checks
  |-- lagged demand features
  |-- rolling weather features
  |-- district/resource panel table
        |
        v
Model training
  |-- LightGBM / XGBoost tabular forecaster
  |-- Prophet or ARIMA benchmark per district/resource
  |-- ridge fallback baseline
  |-- rolling-origin validation
        |
        v
Decision intelligence
  |-- MAE, RMSE, MAPE
  |-- permutation and SHAP explanations
  |-- p10/p90 residual uncertainty bands
  |-- allocation gap and buffer policy
        |
        v
Streamlit dashboard
  |-- demand forecast
  |-- district risk map
  |-- allocation priorities
  |-- beneficiaries, time, and cost impact
```

## 4. Dataset Engineering

The training table is a daily district-resource panel:

| Column group | Examples | Purpose |
| --- | --- | --- |
| Identity | date, district, state, resource | Grain and filtering |
| Demand | demand_units | Supervised target |
| Weather | rainfall, 3-day rainfall, 7-day rainfall, temperature | Leading disaster signals |
| Alerts | flood alert, cyclone alert, river anomaly | Operational triggers |
| Incidents | count, severity index | Ground truth stress signal |
| Demographics | population, vulnerable share, population density | Expected affected population |
| Access | road access, warehouse distance, lead time | Last-mile difficulty |
| Lag features | lag 1/3/7/14/30, rolling mean 7/14/30 | Demand momentum |

Missing data policy:

- Short weather gaps: time interpolation within district.
- Incident gaps: zero only when the source confirms no incident; otherwise mark unknown.
- Demographic gaps: district/state median with a missingness indicator.
- Operations gaps: impute cautiously and flag as low confidence.

## 5. ML Pipeline

Primary model:

- LightGBM or XGBoost with lagged demand, rainfall aggregates, alert flags, district/resource dummies, access features, and seasonality terms.

Benchmarks:

- Prophet for interpretable trend and seasonality.
- ARIMA/SARIMAX for low-volume district-resource series.
- Naive seasonal baseline for sanity checks.

Evaluation:

- Hold out the most recent 120 days.
- Report MAE, RMSE, and MAPE.
- Track performance by resource, district, and disaster regime.
- Target MAPE under 20 percent before operational deployment.

## 6. Explainability

The implementation writes permutation importance to `models/feature_importance.csv`. In production, add SHAP for tree models:

- Global SHAP summary for model governance.
- Local SHAP waterfall for "why this district is high risk today".
- Feature groups for rainfall, alerts, access, demographics, and demand history.

## 7. Uncertainty

The system estimates residual p10 and p90 bands from hold-out validation and applies those bands to forward forecasts. Allocation recommendations use the upper bound plus a resource-specific buffer ratio. This is intentionally conservative for life-critical resources.

## 8. Allocation Logic

For each district and resource:

```text
recommended_units = ceil(sum(p90_forecast) * (1 + buffer_ratio))
allocation_gap = max(0, recommended_units - inventory_on_hand)
beneficiaries_served = allocation_gap * people_per_unit
estimated_cost = allocation_gap * unit_cost
```

Priority is based on risk score, allocation gap, flood/cyclone alert, and severity index.

## 9. Deployment

Recommended deployment:

- Batch job runs data ingestion and model scoring every morning before district coordination calls.
- Dashboard served through Streamlit Community Cloud, Docker, or an internal VM.
- CSV/API export sent to district warehouses and NGO logistics teams.
- Weekly retraining during monsoon season; monthly retraining off-season.

Security and governance:

- Keep beneficiary-level personal data out of the model unless strictly required.
- Use district/block aggregates for public dashboards.
- Log model version, training window, data freshness, and forecast confidence.

