# One-Page NGO Resource Allocation Playbook

## Daily Operating Rhythm

1. Run the forecast pipeline by 07:00.
2. Review high-priority districts in the dashboard.
3. Confirm inventory and transport constraints with warehouse leads.
4. Pre-position supplies for the top allocation gaps using p90 demand plus buffer.
5. Share the district plan with local administration, NGO partners, and field coordinators.
6. Record actual demand, deliveries, stockouts, and delays at day end.

## Decision Rules

- High risk: dispatch or pre-position within 24 hours.
- Medium risk: reserve stock and verify transport availability.
- Watch: monitor alerts and keep suppliers on standby.
- If p90 demand exceeds inventory by more than 40 percent, escalate procurement immediately.
- For drinking water and ORS, prefer conservative buffers because delay has direct health consequences.

## What The Dashboard Tells You

- Forecast units: expected demand over the selected 7 to 30 day horizon.
- Upper bound: conservative demand estimate for planning.
- Allocation gap: units that must be procured or moved from nearby warehouses.
- Beneficiaries served: people covered by filling the gap.
- Risk score: combined disaster severity, alert, and access signal.

## Impact Projection Formula

```text
beneficiaries_served = allocation_gap_units * people_per_unit
cost_savings = baseline_late_delivery_cost - planned_prepositioning_cost
baseline_late_delivery_cost = planned_prepositioning_cost / 0.70
response_time_reduction = (baseline_hours - model_hours) / baseline_hours
```

The 30 percent cost assumption comes from the project brief's statement that pre-positioning 48 hours before flood events can reduce relief-delivery cost by about 30 percent.

## Adoption Plan

- Week 1: Connect historical district data and validate schema.
- Week 2: Backtest the model with NGO logistics managers.
- Week 3: Pilot dashboard for two districts and one warehouse.
- Week 4: Add operational feedback loop for deliveries, stockouts, and actual beneficiary counts.
- Month 2: Scale to state-level NGO network with weekly model governance review.

## Human Oversight

The model should support, not replace, field judgment. Final dispatch decisions should consider blocked roads, local supplier status, political boundaries, warehouse staff capacity, and verified field reports.

