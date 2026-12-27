"""Phase-2 API contract tests, persona tests, is_online regression & FAISS smoke test."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import IST
from src.etl.normalize_dates import VenueNormalizer, parse_venue_with_rounds
from src.models.build_index import load_catalog
from src.models.embedder import l2_normalize
from src.models.retriever import InteractionSignal, SemanticRetriever
from src.ranking.pipeline import Phase2RecommendationService
from src.schemas import (
    Audience,
    CatalogItem,
    IOHMetadata,
    PassportMetadata,
    PassportType,
    RegistrationStatus,
    Session,
    SessionMode,
    ShowCategory,
    Vertical,
    WorkshopDomain,
)
from src.services.telemetry import TelemetryLogger


class KeywordFakeEmbedder:
    """Fast deterministic 4-dim embedder for CI unit tests: [ai, bio, aero, quantum]."""

    dimension = 4

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 4), dtype=np.float32)
        for idx, text in enumerate(texts):
            t = text.lower()
            if any(k in t for k in ("ai", "agent", "llm", "voice", "marketing", "robotics")):
                out[idx, 0] += 1.0
            if any(k in t for k in ("bio", "biotech", "biogen", "microfluid")):
                out[idx, 1] += 1.0
            if any(k in t for k in ("aero", "drone", "wind", "flight", "uav")):
                out[idx, 2] += 1.0
            if any(k in t for k in ("quantum", "qubit", "optics")):
                out[idx, 3] += 1.0
            if float(np.linalg.norm(out[idx])) == 0.0:
                out[idx] = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        return l2_normalize(out)


def _mini_catalog() -> list[CatalogItem]:
    return [
        CatalogItem(
            item_id="ws-ai",
            vertical=Vertical.WORKSHOP,
            title="AI VOICE AGENTS",
            category=WorkshopDomain.ARTIFICIAL_INTELLIGENCE.value,
            domain=WorkshopDomain.ARTIFICIAL_INTELLIGENCE,
            tags=["ai", "voice"],
            passport_required=True,
            combo_eligible=True,
            price_discounted_inr=649,
            session_mode=SessionMode.CHOOSE_ONE,
            sessions=[
                Session(label="Morning", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30"),
                Session(label="Afternoon", start_iso="2027-01-03T14:00:00+05:30", end_iso="2027-01-03T17:00:00+05:30"),
            ],
        ),
        CatalogItem(
            item_id="ws-online",
            vertical=Vertical.WORKSHOP,
            title="AI IN MARKETING",
            category=WorkshopDomain.ARTIFICIAL_INTELLIGENCE.value,
            domain=WorkshopDomain.ARTIFICIAL_INTELLIGENCE,
            tags=["ai", "marketing"],
            is_online=True,
            passport_required=True,
            combo_eligible=True,
            price_discounted_inr=599,
            sessions=[Session(label="Live", start_iso="2027-01-05T10:00:00+05:30", end_iso="2027-01-05T13:00:00+05:30")],
        ),
        CatalogItem(
            item_id="ws-kids",
            vertical=Vertical.WORKSHOP,
            title="Kids AI Robotics",
            category=WorkshopDomain.KIDS_SECTION.value,
            domain=WorkshopDomain.KIDS_SECTION,
            audience=Audience.SCHOOL,
            price_discounted_inr=0,
            passport_required=False,
            combo_eligible=False,
            sessions=[Session(label="S1", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
        ),
        CatalogItem(
            item_id="ev-biogen",
            vertical=Vertical.EVENT,
            title="BioHack Challenge",
            category=ShowCategory.BIOGEN.value,
            show_category=ShowCategory.BIOGEN,
            tags=["bio", "biotech"],
            sessions=[Session(label="Day 1", start_iso="2027-01-03T10:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
        ),
        CatalogItem(
            item_id="ev-aero",
            vertical=Vertical.EVENT,
            title="Aero Showcase",
            category=ShowCategory.AEROFEST.value,
            show_category=ShowCategory.AEROFEST,
            tags=["aero", "flight"],
            sessions=[Session(label="Day 1", start_iso="2027-01-03T15:00:00+05:30", end_iso="2027-01-03T17:00:00+05:30")],
        ),
        CatalogItem(
            item_id="ioh-bio",
            vertical=Vertical.IOH,
            title="Microfluidics Lab",
            category="Biotechnology",
            tags=["bio", "microfluidics"],
            sessions=[Session(label="Jan 3", start_iso="2027-01-03T09:30:00+05:30", end_iso="2027-01-03T12:30:00+05:30")],
            ioh_metadata=IOHMetadata(department="Biotechnology", is_hands_on=True, capacity=20),
        ),
        CatalogItem(
            item_id="ioh-uav",
            vertical=Vertical.IOH,
            title="UAV Drone Lab",
            category="Aerospace",
            tags=["aero", "drone"],
            sessions=[Session(label="Jan 3", start_iso="2027-01-03T14:00:00+05:30", end_iso="2027-01-03T17:00:00+05:30")],
            ioh_metadata=IOHMetadata(department="Aerospace", is_hands_on=True, capacity=40),
        ),
        CatalogItem(
            item_id="passport-silver",
            vertical=Vertical.PASSPORT,
            title="Shaastra Silver Passport",
            category="PASSPORT",
            price_discounted_inr=599,
            passport_metadata=PassportMetadata(passport_type=PassportType.SILVER, tier_rank=2),
        ),
    ]


def test_multi_round_venue_is_online_regression() -> None:
    vn = VenueNormalizer(Path("data/campus_zones.json"))

    z1, _c1, online1, r1_1, active1 = vn.normalize_with_round_info(
        "Round 1: Online, Round 2: New i.e lab, IITM"
    )
    assert online1 is False
    assert r1_1 is True
    assert active1 == "New i.e lab, IITM"
    assert z1 == "unknown"

    _z2, _c2, online2, r1_2, active2 = vn.normalize_with_round_info(
        "Round 1: Online; Round 2: New i.e lab"
    )
    assert online2 is False
    assert r1_2 is True
    assert active2 == "New i.e lab"

    z3, c3, online3, r1_3, active3 = vn.normalize_with_round_info("Online Workshop")
    assert online3 is True
    assert r1_3 is False
    assert z3 == "online"
    assert c3 is None
    assert active3 == "Online Workshop"

    z4, _c4, online4 = vn.normalize("IIITD kancheepuram")
    assert z4 == "off_campus"
    assert online4 is False

    assert parse_venue_with_rounds("IIT Madras") == ("IIT Madras", False, False)


def test_passport_excluded_from_faiss_and_user_vector() -> None:
    catalog = _mini_catalog()
    embedder = KeywordFakeEmbedder()
    retriever = SemanticRetriever.from_catalog(catalog, embedder)

    assert "passport-silver" not in retriever.item_id_to_pos
    assert retriever.index.ntotal == 7  # 8 total - 1 passport

    vec, mode = retriever.build_user_vector(
        embedder=None,
        interactions=[
            InteractionSignal(item_id="passport-silver", weight=10.0, source_table="Passport")
        ],
    )
    assert vec is None
    assert mode == "fallback_trending"


def test_persona3_zero_click_and_persona7_fallback_and_api_contracts() -> None:
    catalog = _mini_catalog()
    embedder = KeywordFakeEmbedder()
    retriever = SemanticRetriever.from_catalog(catalog, embedder)
    telemetry = TelemetryLogger()
    service = Phase2RecommendationService(
        catalog=catalog,
        retriever=retriever,
        embedder=embedder,
        fallback_trending={
            "workshops": [{"item_id": "ws-ai", "score": 0.9}],
            "events": [{"item_id": "ev-aero", "score": 0.9}],
            "ioh_labs": [{"item_id": "ioh-uav", "score": 0.9}],
        },
    )
    app = create_app(service=service, telemetry=telemetry)

    with TestClient(app) as client:
        # Health
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["catalog_count"] == 8
        assert h.json()["faiss_indexed"] is True
        assert h.json()["cf_loaded"] is False
        assert h.json()["cache_backend"] == "memory"

        # Persona 3: Zero-click BIOTECHNOLOGY user ranks BIOGEN first & hides KIDS SECTION
        r_home = client.post(
            "/api/v1/recommend/home",
            json={
                "user_id": "hash_bio_user",
                "role": "college_student",
                "interests": [],
                "specialization": "BIOTECHNOLOGY",
                "course": "B.Tech",
            },
        )
        assert r_home.status_code == 200
        data = r_home.json()
        assert data["strategy"] == "semantic_v1"
        assert data["rails"]["events"][0]["item_id"] == "ev-biogen"
        assert all(w["item_id"] != "ws-kids" for w in data["rails"]["workshops"])

        # Persona 7: Pure cold-start anonymous falls back cleanly
        r_anon = client.post(
            "/api/v1/recommend/home",
            json={"user_id": "anon_999", "role": "general_public", "interests": []},
        )
        assert r_anon.status_code == 200
        assert r_anon.json()["strategy"] == "fallback_trending"
        assert len(r_anon.json()["rails"]["workshops"]) >= 1

        # Similar endpoint: 200 + 404
        r_sim = client.get("/api/v1/recommend/similar/ws-ai?role=college_student&passport_tier_rank=0")
        assert r_sim.status_code == 200
        sim_items = r_sim.json()
        assert len(sim_items) <= 4
        assert any(i["vertical"] == "passport" for i in sim_items)
        assert client.get("/api/v1/recommend/similar/does-not-exist").status_code == 404

        # Itinerary: Jan 3 returns conflict-free items; Jan 5 returns zero IOH labs
        r_it3 = client.post(
            "/api/v1/recommend/itinerary",
            json={
                "user_id": "hash_bio_user",
                "role": "college_student",
                "interests": ["Bio"],
                "active_day": "2027-01-03",
            },
        )
        assert r_it3.status_code == 200
        it3 = r_it3.json()
        for a, b in zip(it3, it3[1:]):
            assert a["available_sessions"][0]["end_iso"] <= b["available_sessions"][0]["start_iso"]

        r_it5 = client.post(
            "/api/v1/recommend/itinerary",
            json={
                "user_id": "hash_bio_user",
                "role": "college_student",
                "interests": ["AI"],
                "active_day": "2027-01-05",
            },
        )
        assert r_it5.status_code == 200
        assert all(i["vertical"] != "ioh" for i in r_it5.json())

        # Telemetry: 202 Accepted & recorded via BackgroundTasks
        r_log = client.post(
            "/api/v1/events/log",
            json={
                "user_id": "hash_bio_user",
                "item_id": "ws-ai",
                "event_type": "bookmark",
                "timestamp_iso": datetime(2026, 12, 20, 14, 32, tzinfo=IST).isoformat(),
            },
        )
        assert r_log.status_code == 202
        assert r_log.json() == {"status": "queued"}
        assert len(telemetry.buffer) == 1


def test_real_faiss_artifacts_integration_smoke() -> None:
    artifacts_dir = Path("data/artifacts")
    catalog_path = Path("data/processed/unified_catalog.json")
    if not (artifacts_dir / "faiss_index.bin").exists() or not catalog_path.exists():
        pytest.skip("FAISS artifacts not built yet")

    catalog = load_catalog(catalog_path)
    retriever = SemanticRetriever.load(catalog, artifacts_dir)

    expected_non_passport = sum(1 for item in catalog if item.vertical != Vertical.PASSPORT)
    assert retriever.index.ntotal == expected_non_passport
    assert all(item.vertical != Vertical.PASSPORT for item in retriever.items)
    norms = np.linalg.norm(retriever.embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # Query using an existing item vector returns itself as top-1 neighbor
    q = retriever.embeddings[0]
    hits = retriever.search(q, top_k=3)
    assert len(hits) == 3
    assert hits[0][0].item_id == retriever.items[0].item_id
    assert hits[0][1] == pytest.approx(1.0, abs=1e-4)

    fallback = json.loads((artifacts_dir / "fallback_trending.json").read_text(encoding="utf-8"))
    assert set(fallback.keys()) == {"workshops", "events", "ioh_labs"}
    expected_open_workshops = sum(
        1
        for item in catalog
        if item.vertical == Vertical.WORKSHOP
        and item.is_active
        and item.registration_status != RegistrationStatus.CLOSED
        and item.seats_remaining != 0
    )
    assert len(fallback["workshops"]) == expected_open_workshops
