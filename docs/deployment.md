# Deployment Guide

## Local

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/generate_demo_data.py
python scripts/train_models.py --horizon 14
streamlit run app/streamlit_app.py
```

## Docker

```powershell
docker build -t disaster-resource-ai .
docker run -p 8501:8501 disaster-resource-ai
```

## Production Checklist

- Configure live data extract jobs for IMD, incident, river gauge, and inventory sources.
- Store raw data in immutable dated partitions.
- Validate schema and data freshness before training or scoring.
- Persist model artifacts and metrics with version tags.
- Add role-based access if dashboard includes sensitive inventory data.
- Export allocation recommendations as CSV and API payloads for NGO logistics systems.
- Monitor MAPE, forecast bias, stockout rate, dashboard latency, and dispatch adoption.

