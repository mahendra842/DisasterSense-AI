from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from disaster_ai.config import DATA_DIR, MODEL_DIR, RESOURCE_POLICIES
from disaster_ai.data import generate_demo_dataset, load_dataset
from disaster_ai.forecasting import forecast_next_days, load_model, make_allocation_recommendations
from disaster_ai.impact import estimate_portfolio_impact


st.set_page_config(page_title="Disaster Resource AI", page_icon="DR", layout="wide")


@st.cache_data(show_spinner=False)
def load_artifacts(horizon: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    data_path = DATA_DIR / "demo_daily_demand.csv"
    model_path = MODEL_DIR / "resource_demand_model.pkl"
    if not data_path.exists():
        generate_demo_dataset(data_path)
    df = load_dataset(data_path)
    if model_path.exists():
        model_bundle = load_model(model_path)
        forecast = forecast_next_days(df, model_bundle, horizon=horizon)
        allocation = make_allocation_recommendations(forecast)
    else:
        forecast_path = DATA_DIR / "latest_forecast.csv"
        allocation_path = DATA_DIR / "latest_allocation.csv"
        if not forecast_path.exists() or not allocation_path.exists():
            st.warning("Train the model first with `python scripts/train_models.py --horizon 14`.")
            return df, pd.DataFrame(), pd.DataFrame(), {}
        forecast = pd.read_csv(forecast_path, parse_dates=["date"])
        allocation = pd.read_csv(allocation_path)
    impact = estimate_portfolio_impact(allocation) if not allocation.empty else {}
    return df, forecast, allocation, impact


def show_map(allocation: pd.DataFrame) -> None:
    try:
        import folium
        from streamlit_folium import st_folium

        center = [allocation["lat"].mean(), allocation["lon"].mean()]
        m = folium.Map(location=center, zoom_start=5, tiles="CartoDB positron")
        for row in allocation.itertuples():
            color = "red" if row.priority == "High" else "orange" if row.priority == "Medium" else "blue"
            popup = (
                f"<b>{row.district}</b><br>{row.resource}<br>"
                f"Gap: {row.allocation_gap_units:,} units<br>"
                f"Risk: {row.risk_score}<br>Beneficiaries: {row.beneficiaries_served:,}"
            )
            folium.CircleMarker(
                location=[row.lat, row.lon],
                radius=max(6, min(24, row.risk_score / 4)),
                color=color,
                fill=True,
                fill_opacity=0.72,
                popup=popup,
            ).add_to(m)
        st_folium(m, width=None, height=460)
    except Exception:
        st.map(allocation.rename(columns={"lat": "latitude", "lon": "longitude"}), latitude="latitude", longitude="longitude", size="risk_score")


def main() -> None:
    st.title("Predictive Resource Allocation for Disaster and NGO Operations")
    st.caption("7-30 day demand forecasting for relief resources, district risk, allocation gaps, and decision support.")

    with st.sidebar:
        st.header("Controls")
        horizon = st.slider("Forecast horizon", min_value=7, max_value=30, value=14)
        selected_resources = st.multiselect("Resources", list(RESOURCE_POLICIES.keys()), default=list(RESOURCE_POLICIES.keys()))
        priority_filter = st.multiselect("Priority", ["High", "Medium", "Watch"], default=["High", "Medium", "Watch"])

    history, forecast, allocation, impact = load_artifacts(horizon)
    if forecast.empty or allocation.empty:
        st.stop()

    forecast = forecast[forecast["resource"].isin(selected_resources)]
    allocation = allocation[allocation["resource"].isin(selected_resources) & allocation["priority"].isin(priority_filter)]

    metric_cols = st.columns(4)
    metric_cols[0].metric("Beneficiaries served", f"{impact.get('projected_beneficiaries_served', 0):,.0f}")
    metric_cols[1].metric("Allocation gap", f"{impact.get('total_allocation_gap_units', 0):,.0f} units")
    metric_cols[2].metric("Cost savings", f"INR {impact.get('estimated_cost_savings_inr', 0):,.0f}")
    metric_cols[3].metric("Response time reduction", f"{impact.get('response_time_reduction_pct', 0):.1f}%")

    left, right = st.columns([1.3, 1])
    with left:
        st.subheader("District Risk Map")
        show_map(allocation)
    with right:
        st.subheader("Allocation Priorities")
        top = allocation.sort_values(["risk_score", "allocation_gap_units"], ascending=False).head(12)
        st.dataframe(
            top[["district", "resource", "priority", "risk_score", "allocation_gap_units", "beneficiaries_served", "estimated_cost_inr"]],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Demand Forecast")
    trend = forecast.groupby(["date", "resource"], observed=True)["predicted_demand"].sum().reset_index()
    fig = px.line(trend, x="date", y="predicted_demand", color="resource", markers=True)
    fig.update_layout(yaxis_title="Predicted units", xaxis_title="", legend_title="")
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Uncertainty Bands")
        district = st.selectbox("District", sorted(forecast["district"].unique()))
        resource = st.selectbox("Resource", sorted(forecast["resource"].unique()))
        detail = forecast[(forecast["district"] == district) & (forecast["resource"] == resource)]
        band = px.line(detail, x="date", y=["lower_bound", "predicted_demand", "upper_bound"])
        band.update_layout(yaxis_title="Units", xaxis_title="", legend_title="")
        st.plotly_chart(band, use_container_width=True)
    with c2:
        st.subheader("Model Explainability")
        fi_path = MODEL_DIR / "feature_importance.csv"
        if fi_path.exists():
            fi = pd.read_csv(fi_path)
            fig_fi = px.bar(fi.sort_values("importance"), x="importance", y="feature", orientation="h")
            fig_fi.update_layout(xaxis_title="Permutation impact on MAE", yaxis_title="")
            st.plotly_chart(fig_fi, use_container_width=True)
        else:
            st.info("Feature importance will appear after training.")

    st.subheader("Operational Assumptions")
    st.json(impact)

    metrics_path = MODEL_DIR / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.caption(f"Latest backtest: MAE {metrics['mae']:.2f}, RMSE {metrics['rmse']:.2f}, MAPE {metrics['mape']:.2f} percent.")


if __name__ == "__main__":
    main()

