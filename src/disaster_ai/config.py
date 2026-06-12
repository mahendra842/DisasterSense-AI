from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"


RESOURCES = [
    "medical_kits",
    "dry_rations",
    "drinking_water",
    "tarpaulins",
    "ors",
]


@dataclass(frozen=True)
class ResourcePolicy:
    people_per_unit: float
    unit_cost_inr: float
    buffer_ratio: float
    min_service_level: float


RESOURCE_POLICIES = {
    "medical_kits": ResourcePolicy(people_per_unit=5, unit_cost_inr=850, buffer_ratio=0.18, min_service_level=0.90),
    "dry_rations": ResourcePolicy(people_per_unit=4, unit_cost_inr=620, buffer_ratio=0.15, min_service_level=0.92),
    "drinking_water": ResourcePolicy(people_per_unit=1, unit_cost_inr=55, buffer_ratio=0.25, min_service_level=0.95),
    "tarpaulins": ResourcePolicy(people_per_unit=6, unit_cost_inr=1100, buffer_ratio=0.20, min_service_level=0.90),
    "ors": ResourcePolicy(people_per_unit=2, unit_cost_inr=18, buffer_ratio=0.30, min_service_level=0.95),
}


DISTRICTS = [
    {"district": "Puri", "state": "Odisha", "lat": 19.8135, "lon": 85.8312, "population": 1698730, "vulnerable_share": 0.31, "road_access": 0.68},
    {"district": "Kendrapara", "state": "Odisha", "lat": 20.5000, "lon": 86.4200, "population": 1440361, "vulnerable_share": 0.34, "road_access": 0.57},
    {"district": "Bhadrak", "state": "Odisha", "lat": 21.0600, "lon": 86.5000, "population": 1506522, "vulnerable_share": 0.29, "road_access": 0.62},
    {"district": "Nagaon", "state": "Assam", "lat": 26.3500, "lon": 92.6800, "population": 2826006, "vulnerable_share": 0.36, "road_access": 0.53},
    {"district": "Dhubri", "state": "Assam", "lat": 26.0200, "lon": 89.9700, "population": 1949258, "vulnerable_share": 0.39, "road_access": 0.48},
    {"district": "Sitamarhi", "state": "Bihar", "lat": 26.6000, "lon": 85.4800, "population": 3423574, "vulnerable_share": 0.41, "road_access": 0.50},
    {"district": "Darbhanga", "state": "Bihar", "lat": 26.1500, "lon": 85.9000, "population": 3937385, "vulnerable_share": 0.40, "road_access": 0.52},
    {"district": "Alappuzha", "state": "Kerala", "lat": 9.4900, "lon": 76.3300, "population": 2127789, "vulnerable_share": 0.25, "road_access": 0.74},
]

