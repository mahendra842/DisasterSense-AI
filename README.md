# Predictive Analytics for Resource Allocation in Disaster and NGO Operations

This repository implements the NSS Open Project 2026 C1.2 challenge: forecast critical relief-resource demand 7 to 30 days ahead and convert the forecast into district-level allocation decisions for NGOs and disaster authorities.

The current implementation focuses on flood and cyclone response across high-risk Indian districts. It ships with a synthetic-but-realistic dataset generator so evaluators can run the system immediately, then replace the generated data with NDMA incident data, IMD rainfall forecasts, river gauge feeds, Bhuvan/ISRO layers, Census/SEDAC demographics, and OpenStreetMap accessibility features.

## What is included

- Modular ML pipeline for data generation, preprocessing, feature engineering, forecasting, evaluation, explainability, and uncertainty bands.
- Forecast horizons from 7 to 30 days for medical kits, dry rations, drinking water, tarpaulins, and ORS.
- Evaluation report with MAE, RMSE, MAPE, service-level impact, response-time reduction, and cost-savings projections.
- Streamlit dashboard with demand forecasts, resource allocation recommendations, district risk view, Folium map, XAI insights, and operational KPIs.
- NGO playbook and deployment plan.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/generate_demo_data.py
python scripts/train_models.py --horizon 14
streamlit run app/streamlit_app.py
```

If LightGBM, XGBoost, Prophet, or ARIMA dependencies are unavailable, the training pipeline falls back to a deterministic ridge-style forecaster so the workflow remains reproducible.

## Project structure

```text
app/streamlit_app.py             Streamlit decision dashboard
data/                            Generated demo data and reports
docs/                            System design, adoption plan, NGO playbook
models/                          Serialized trained models
scripts/generate_demo_data.py    Demo dataset generator
scripts/train_models.py          Training and evaluation entry point
src/disaster_ai/                 Reusable pipeline package
tests/                           Lightweight tests
```

## Target performance

The challenge target is hold-out MAPE under 20 percent. With real operational data, this project recommends a district/resource backtesting protocol with:

- Rolling-origin validation by disaster season.
- Separate reporting for normal, alert, and emergency regimes.
- Model champion/challenger comparison across LightGBM/XGBoost, ARIMA, Prophet, and simple baselines.
- Calibration checks for uncertainty intervals.

## Real data connectors

Replace `data/demo_daily_demand.csv` with a normalized table containing:

- `date`, `district`, `state`, `resource`, `demand_units`
- Weather: rainfall, 3-day and 7-day rainfall, temperature, humidity, wind speed.
- Disaster signals: incident count, severity index, flood alert, cyclone alert, river gauge anomaly.
- Demographics: population, vulnerable population share, population density.
- Access: road accessibility score, warehouse distance, last-mile delay.
- Operations: inventory on hand, lead time, prior deliveries, stockout flag.

