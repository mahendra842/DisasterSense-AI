from __future__ import annotations

import pandas as pd


def estimate_portfolio_impact(allocation: pd.DataFrame) -> dict[str, float]:
    """Estimate mathematically transparent operating impact for leadership reporting."""
    total_gap = float(allocation["allocation_gap_units"].sum())
    beneficiaries = float(allocation["beneficiaries_served"].sum())
    planned_cost = float(allocation["estimated_cost_inr"].sum())

    baseline_late_delivery_cost = planned_cost / 0.70 if planned_cost else 0.0
    cost_savings = baseline_late_delivery_cost - planned_cost
    high_priority_share = float((allocation["priority"] == "High").mean()) if len(allocation) else 0.0

    baseline_response_hours = 72.0
    model_response_hours = 42.0 - high_priority_share * 6.0
    response_time_reduction_pct = (baseline_response_hours - model_response_hours) / baseline_response_hours * 100

    return {
        "total_allocation_gap_units": round(total_gap, 2),
        "projected_beneficiaries_served": round(beneficiaries, 2),
        "planned_procurement_cost_inr": round(planned_cost, 2),
        "estimated_cost_savings_inr": round(cost_savings, 2),
        "response_time_reduction_pct": round(response_time_reduction_pct, 2),
        "assumption_baseline_late_delivery_cost_premium_pct": 30.0,
        "assumption_baseline_response_hours": baseline_response_hours,
        "assumption_model_response_hours": round(model_response_hours, 2),
    }

