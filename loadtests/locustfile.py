"""Locust load test simulating Shaastra 2027 peak festival traffic.

Target SLA: p95 < 50ms, 0% 5xx/error rate.

Headless CLI usage (PowerShell):
    .venv\Scripts\python.exe -m locust -f loadtests/locustfile.py --headless `
        --host http://127.0.0.1:8000 -u 50 -r 10 -t 30s

Headless CLI usage (Linux/macOS):
    locust -f loadtests/locustfile.py --headless \
        --host http://127.0.0.1:8000 -u 50 -r 10 -t 30s
"""

from __future__ import annotations

import random
from datetime import datetime, timezone

from locust import HttpUser, between, task

SAMPLE_ITEM_IDS = [
    "b0823786-56e6-4281-8130-1dad01abd688",  # AI VOICE AGENTS
    "832a7733-4747-4dd1-b473-e4d1687f2b4c",  # PCB DESIGN - 1
    "b84b7de5-9a86-44f6-8958-942fbd4f4f3b",  # AI IN MARKETING (Online)
    "315b8a87-0e86-4ae2-9d50-1d2dd54981c9",  # Robowars
]

INTEREST_COMBOS = [
    ["AI", "Robotics"],
    ["Quantum", "Cybersecurity"],
    ["Biotech", "Healthcare"],
    ["Aerospace", "Design"],
    ["Finance", "Marketing"],
]

SPECIALIZATIONS = ["AIML", "BIOTECHNOLOGY", "ECE", "MECHANICAL", "AEROSPACE"]


class ShaastraFestivalUser(HttpUser):
    wait_time = between(0.05, 0.25)

    @task(4)
    def home_anonymous_cold_start(self) -> None:
        self.client.post(
            "/api/v1/recommend/home",
            json={
                "user_id": f"anon_{random.randint(1, 500)}",
                "role": random.choice(["college_student", "school_student", "general_public"]),
                "interests": [],
                "top_k_per_rail": 5,
            },
            name="/api/v1/recommend/home [anon]",
        )

    @task(3)
    def home_specialization_cold_start(self) -> None:
        self.client.post(
            "/api/v1/recommend/home",
            json={
                "user_id": f"spec_{random.randint(1, 500)}",
                "role": "college_student",
                "specialization": random.choice(SPECIALIZATIONS),
                "course": "B.Tech",
                "interests": random.choice(INTEREST_COMBOS),
                "top_k_per_rail": 5,
            },
            name="/api/v1/recommend/home [onboarding]",
        )

    @task(2)
    def home_returning_registered(self) -> None:
        reg_id = random.choice(SAMPLE_ITEM_IDS[:3])
        self.client.post(
            "/api/v1/recommend/home",
            json={
                "user_id": f"ret_{random.randint(1, 300)}",
                "role": "college_student",
                "registered_item_ids": [reg_id],
                "passport_tier_rank": random.choice([0, 1, 2]),
                "attending_days": random.choice([["2027-01-03", "2027-01-04"], []]),
                "top_k_per_rail": 5,
            },
            name="/api/v1/recommend/home [returning]",
        )

    @task(3)
    def similar_item(self) -> None:
        item_id = random.choice(SAMPLE_ITEM_IDS)
        self.client.get(
            f"/api/v1/recommend/similar/{item_id}?role=college_student&passport_tier_rank=0",
            name="/api/v1/recommend/similar/{item_id}",
        )

    @task(2)
    def itinerary(self) -> None:
        self.client.post(
            "/api/v1/recommend/itinerary",
            json={
                "user_id": f"itin_{random.randint(1, 300)}",
                "role": "college_student",
                "interests": random.choice(INTEREST_COMBOS),
                "active_day": random.choice(["2027-01-02", "2027-01-03", "2027-01-04", "2027-01-05"]),
                "ioh_selected_slot": random.choice(["2jan_forenoon", "3jan_afternoon", None]),
            },
            name="/api/v1/recommend/itinerary",
        )

    @task(2)
    def log_telemetry(self) -> None:
        self.client.post(
            "/api/v1/events/log",
            json={
                "user_id": f"evt_{random.randint(1, 500)}",
                "item_id": random.choice(SAMPLE_ITEM_IDS),
                "event_type": random.choice(["page_view", "bookmark", "add_to_cart"]),
                "timestamp_iso": datetime.now(timezone.utc).isoformat(),
            },
            name="/api/v1/events/log",
        )
