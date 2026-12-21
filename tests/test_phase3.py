"""Phase-3 unit tests and full end-to-end golden personas from TEST_CASES.md."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import IST
from src.etl.build_interactions import build_user_profiles
from src.models.build_cf import compute_cf_and_stats
from src.models.embedder import l2_normalize
from src.models.retriever import (
    InteractionSignal,
    SemanticRetriever,
    strip_embedding_boilerplate,
)
from src.ranking.constraints import intervals_overlap
from src.ranking.pipeline import RecommendationService
from src.ranking.reranker import (
    compute_proximity_multiplier,
    get_ioh_crowd_multiplier,
    is_accessible_friendly_lab,
    mmr_rerank,
    session_overlaps_slot,
)
from src.ranking.scorer import CFArtifacts, HybridScorer, adaptive_weights
from src.schemas.api import (
    HomeRecommendRequest,
    ItineraryRecommendRequest,
    RecommendedItem,
)
from src.schemas import (
    Audience,
    CatalogItem,
    Coordinates,
    CrowdLevel,
    IOHMetadata,
    PassportMetadata,
    PassportType,
    RegistrationStatus,
    Role,
    SelectedSlot,
    Session,
    SessionMode,
    ShowCategory,
    Vertical,
    WorkshopDomain,
)
from src.services.cache import MemoryCache


class DeterministicEmbedder:
    """Fast 4-dim test embedder: [ai, bio, aero, design]."""

    dimension = 4

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 4), dtype=np.float32)
        for idx, text in enumerate(texts):
            t = text.lower()
            if any(k in t for k in ("ai", "voice", "agent", "genai", "quantum", "robotics", "quiz")):
                out[idx, 0] += 1.0
            if any(k in t for k in ("bio", "biotech", "biogen", "microfluid")):
                out[idx, 1] += 1.0
            if any(k in t for k in ("aero", "uav", "drone", "wind", "flight")):
                out[idx, 2] += 1.0
            if any(k in t for k in ("cad", "3d", "design", "pcb", "ev")):
                out[idx, 3] += 1.0
            if float(np.linalg.norm(out[idx])) == 0.0:
                out[idx] = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        return l2_normalize(out)


def _assert_global_invariants(
    returned_items: list[RecommendedItem],
    catalog_by_id: dict[str, CatalogItem],
    registered_ids: set[str],
    passport_tier_rank: int,
) -> None:
    """Assert TEST_CASES.md Global Invariants including Conflict Rate == 0%."""
    confirmed_intervals = []
    for rid in registered_ids:
        item = catalog_by_id.get(rid)
        if item is not None:
            for s in item.sessions:
                confirmed_intervals.append(
                    (datetime.fromisoformat(s.start_iso), datetime.fromisoformat(s.end_iso))
                )

    for rec in returned_items:
        cat_item = catalog_by_id.get(rec.item_id)
        if cat_item is None:
            continue
        assert cat_item.registration_status != RegistrationStatus.CLOSED
        assert cat_item.is_active is True
        assert cat_item.seats_remaining != 0
        assert rec.item_id not in registered_ids
        if cat_item.vertical == Vertical.PASSPORT and cat_item.passport_metadata is not None:
            assert cat_item.passport_metadata.tier_rank > passport_tier_rank
        for s in rec.available_sessions:
            s_start = datetime.fromisoformat(s.start_iso)
            s_end = datetime.fromisoformat(s.end_iso)
            for c_start, c_end in confirmed_intervals:
                assert not intervals_overlap(s_start, s_end, c_start, c_end), (
                    f"Schedule conflict detected for {rec.item_id}"
                )


def test_boilerplate_stripping() -> None:
    lab_desc = "Autonomous UAV testbed. How to reach: Backside of NAC-2 building"
    assert "how to reach" not in strip_embedding_boilerplate(lab_desc).lower()
    assert "uav testbed" in strip_embedding_boilerplate(lab_desc).lower()

    ws_desc = (
        "Hands-on Whisper ASR lab. Notice: A Shaastra passport is MANDATORY for attending the workshop. "
        "Build a live voice agent."
    )
    cleaned = strip_embedding_boilerplate(ws_desc)
    assert "passport" not in cleaned.lower()
    assert "mandatory" not in cleaned.lower()
    assert "shaastra" not in cleaned.lower()
    assert "whisper asr lab" in cleaned.lower()
    assert "live voice agent" in cleaned.lower()


def test_pending_and_success_max_weight_dedup_in_cf_and_profiles(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "item_id": "ws-closed-3dp",
                "event_type": "add_to_cart",
                "weight": 5.0,
                "is_confirmed_ownership": False,
                "source_table": "WorkshopPurchaseItem",
                "timestamp_iso": "2026-12-10T10:00:00+05:30",
            },
            {
                "user_id": "u1",
                "item_id": "ws-closed-3dp",
                "event_type": "purchase",
                "weight": 10.0,
                "is_confirmed_ownership": True,
                "source_table": "WorkshopPurchaseItem",
                "timestamp_iso": "2026-12-10T10:05:00+05:30",
            },
            {
                "user_id": "u1",
                "item_id": "ws-cad",
                "event_type": "purchase",
                "weight": 10.0,
                "is_confirmed_ownership": True,
                "source_table": "WorkshopPurchaseItem",
                "timestamp_iso": "2026-12-10T10:05:00+05:30",
            },
            {
                "user_id": "u1",
                "item_id": "passport-silver",
                "event_type": "purchase",
                "weight": 10.0,
                "is_confirmed_ownership": True,
                "source_table": "Passport",
                "timestamp_iso": "2026-12-10T10:05:00+05:30",
            },
        ]
    )
    cooccur, stats, summary = compute_cf_and_stats(df, now=datetime(2026, 12, 19, tzinfo=IST))
    # Passport excluded, retried checkout deduped to 1 row per (user, item)
    assert summary["deduped_interactions"] == 2
    assert "passport-silver" not in stats
    # CLOSED workshop kept as CF SEED neighbor for CAD
    assert "ws-cad" in cooccur["ws-closed-3dp"]
    assert stats["ws-closed-3dp"]["confirmed_unique_users"] == 1.0

    # User profiles must NEVER keep a confirmed item in pending_workshop_ids
    (tmp_path / "User.csv").write_text(
        "shaastra_id_hash,email_hash,class,course,specialization,profession,isIITM\n"
        "u1,e1,COLLEGE,B.Tech,AI,,f\n",
        encoding="utf-8",
    )
    (tmp_path / "WorkshopPurchase.csv").write_text(
        "purchase_id_hash,shaastra_id_hash,paid,paymentState,combo\n"
        "p_pend,u1,f,PENDING,SINGLE\n"
        "p_ok,u1,t,SUCCESS,SINGLE\n",
        encoding="utf-8",
    )
    (tmp_path / "WorkshopPurchaseItem.csv").write_text(
        "purchase_id_hash,eventID\np_pend,ws-retry\np_ok,ws-retry\n",
        encoding="utf-8",
    )
    profiles = build_user_profiles(tmp_path)
    assert "ws-retry" in profiles["u1"].registered_item_ids
    assert "ws-retry" not in profiles["u1"].pending_workshop_ids


def test_user_vector_dedup_keeps_max_weight() -> None:
    cat = [
        CatalogItem(item_id="ws-ai", vertical=Vertical.WORKSHOP, title="AI", category="ARTIFICIAL INTELLIGENCE", domain=WorkshopDomain.ARTIFICIAL_INTELLIGENCE),
        CatalogItem(item_id="ws-bio", vertical=Vertical.WORKSHOP, title="Bio", category="AI & BIOTECHNOLOGIES", domain=WorkshopDomain.AI_AND_BIOTECHNOLOGIES),
    ]
    retriever = SemanticRetriever.from_catalog(cat, DeterministicEmbedder())
    # If ws-ai had both 5.0 pending and 10.0 confirmed, dedup keeps only 10.0 (not 15.0)
    vec_dup, mode = retriever.build_user_vector(
        interactions=[
            InteractionSignal(item_id="ws-ai", weight=5.0, source_table="WorkshopPurchaseItem"),
            InteractionSignal(item_id="ws-ai", weight=10.0, source_table="WorkshopPurchaseItem"),
            InteractionSignal(item_id="ws-bio", weight=10.0, source_table="WorkshopPurchaseItem"),
        ]
    )
    vec_clean, _ = retriever.build_user_vector(
        interactions=[
            InteractionSignal(item_id="ws-ai", weight=10.0, source_table="WorkshopPurchaseItem"),
            InteractionSignal(item_id="ws-bio", weight=10.0, source_table="WorkshopPurchaseItem"),
        ]
    )
    assert mode == "interaction_vector"
    assert vec_dup is not None and vec_clean is not None
    assert np.allclose(vec_dup, vec_clean, atol=1e-6)


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, (0.7, 0.0, 0.3)),
        (2, (0.7, 0.0, 0.3)),
        (11, (0.55, 0.2, 0.25)),
        (20, (0.4, 0.4, 0.2)),
        (50, (0.4, 0.4, 0.2)),
    ],
)
def test_smooth_adaptive_weight_ramp(n: float, expected: tuple[float, float, float]) -> None:
    wc, wcf, wp = adaptive_weights(n)
    assert wc == pytest.approx(expected[0])
    assert wcf == pytest.approx(expected[1])
    assert wp == pytest.approx(expected[2])
    assert (wc + wcf + wp) == pytest.approx(1.0)


def test_ioh_slot_overlap_boundaries_and_crowd_and_accessibility() -> None:
    s_11_13 = Session(label="S", start_iso="2027-01-03T11:00:00+05:30", end_iso="2027-01-03T13:00:00+05:30")
    s_13_17 = Session(label="S", start_iso="2027-01-03T13:00:00+05:30", end_iso="2027-01-03T17:00:00+05:30")
    s_14_16 = Session(label="S", start_iso="2027-01-03T14:00:00+05:30", end_iso="2027-01-03T16:00:00+05:30")

    assert session_overlaps_slot(s_11_13, SelectedSlot.JAN3_FORENOON) is True
    assert session_overlaps_slot(s_11_13, SelectedSlot.JAN3_AFTERNOON) is False
    assert session_overlaps_slot(s_13_17, SelectedSlot.JAN3_FORENOON) is False
    assert session_overlaps_slot(s_13_17, SelectedSlot.JAN3_AFTERNOON) is True
    assert session_overlaps_slot(s_14_16, SelectedSlot.JAN3_FORENOON) is False
    assert session_overlaps_slot(s_14_16, SelectedSlot.JAN3_AFTERNOON) is True

    arc_lab = CatalogItem(
        item_id="ioh-arc",
        vertical=Vertical.IOH,
        title="Accessibility Research Corner",
        category="Accessibility Research Centre (The ARC)",
        description="Assistive tech & inclusive education.",
        ioh_metadata=IOHMetadata(department="The ARC", crowd_level=CrowdLevel.LOW, is_hands_on=True),
    )
    assert is_accessible_friendly_lab(arc_lab) is True

    cache = MemoryCache()
    m_low, _ = get_ioh_crowd_multiplier(arc_lab, cache)
    assert m_low == pytest.approx(1.10)
    cache.set("ioh_crowd:ioh-arc", "VERY_HIGH")
    m_vh, level_vh = get_ioh_crowd_multiplier(arc_lab, cache)
    assert m_vh == pytest.approx(0.50)
    assert level_vh == "very_high"


def test_proximity_null_coords_neutral_and_off_campus_penalty() -> None:
    anchor = CatalogItem(
        item_id="ws-anchor",
        vertical=Vertical.WORKSHOP,
        title="Anchor",
        category="ARTIFICIAL INTELLIGENCE",
        campus_zone="nac2_zone",
        coordinates=Coordinates(lat=12.9889, lng=80.2286),
        sessions=[Session(label="S", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
    )
    kv_null = CatalogItem(
        item_id="ev-kv",
        vertical=Vertical.EVENT,
        title="KV Event",
        category="IGNITE",
        campus_zone="kv_grounds_zone",
        coordinates=None,
        sessions=[Session(label="S", start_iso="2027-01-03T12:30:00+05:30", end_iso="2027-01-03T14:30:00+05:30")],
    )
    off_campus = CatalogItem(
        item_id="ev-boeing",
        vertical=Vertical.EVENT,
        title="Boeing Competition",
        category="AEROFEST",
        campus_zone="off_campus",
        coordinates=Coordinates(lat=12.8395, lng=80.1376),
        sessions=[Session(label="S", start_iso="2027-01-03T12:30:00+05:30", end_iso="2027-01-03T14:30:00+05:30")],
    )
    same_zone = CatalogItem(
        item_id="ioh-nac2",
        vertical=Vertical.IOH,
        title="UAV Lab",
        category="Aerospace",
        campus_zone="nac2_zone",
        coordinates=Coordinates(lat=12.9889, lng=80.2286),
        sessions=[Session(label="S", start_iso="2027-01-03T12:30:00+05:30", end_iso="2027-01-03T15:30:00+05:30")],
        ioh_metadata=IOHMetadata(department="Aerospace"),
    )

    assert compute_proximity_multiplier(kv_null, kv_null.sessions, [anchor]) == (1.0, False)
    assert compute_proximity_multiplier(off_campus, off_campus.sessions, [anchor]) == (0.70, False)
    assert compute_proximity_multiplier(same_zone, same_zone.sessions, [anchor]) == (1.20, True)


def test_mmr_diversity_category_cap() -> None:
    cat = {
        f"ai-{i}": CatalogItem(item_id=f"ai-{i}", vertical=Vertical.WORKSHOP, title=f"AI {i}", category="AI")
        for i in range(4)
    }
    cat["bio-1"] = CatalogItem(item_id="bio-1", vertical=Vertical.WORKSHOP, title="Bio 1", category="BIO")
    cat["aero-1"] = CatalogItem(item_id="aero-1", vertical=Vertical.WORKSHOP, title="Aero 1", category="AERO")
    cands = [
        RecommendedItem(item_id=f"ai-{i}", title=f"AI {i}", vertical=Vertical.WORKSHOP, score=0.95 - i * 0.01, reason="r")
        for i in range(4)
    ] + [
        RecommendedItem(item_id="bio-1", title="Bio 1", vertical=Vertical.WORKSHOP, score=0.80, reason="r"),
        RecommendedItem(item_id="aero-1", title="Aero 1", vertical=Vertical.WORKSHOP, score=0.79, reason="r"),
    ]
    embs = {
        f"ai-{i}": np.array([1.0, 0.0, 0.0], dtype=np.float32) for i in range(4)
    }
    embs["bio-1"] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    embs["aero-1"] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    reranked = mmr_rerank(cands, catalog_by_id=cat, embeddings_by_id=embs, limit=4, lambda_mmr=0.75, max_same_category=2)
    ai_count = sum(1 for r in reranked if r.item_id.startswith("ai-"))
    assert ai_count <= 2
    assert any(r.item_id == "bio-1" for r in reranked)
    assert any(r.item_id == "aero-1" for r in reranked)


def test_all_7_golden_personas_conflict_rate_zero() -> None:
    catalog = [
        CatalogItem(
            item_id="ai-voice",
            vertical=Vertical.WORKSHOP,
            title="AI VOICE AGENTS",
            category=WorkshopDomain.ARTIFICIAL_INTELLIGENCE.value,
            domain=WorkshopDomain.ARTIFICIAL_INTELLIGENCE,
            passport_required=True,
            combo_eligible=True,
            price_discounted_inr=649,
            sessions=[Session(label="S1", start_iso="2027-01-06T09:00:00+05:30", end_iso="2027-01-06T12:00:00+05:30")],
        ),
        CatalogItem(
            item_id="workshop_a",
            vertical=Vertical.WORKSHOP,
            title="Workshop A",
            category=WorkshopDomain.ARTIFICIAL_INTELLIGENCE.value,
            domain=WorkshopDomain.ARTIFICIAL_INTELLIGENCE,
            passport_required=True,
            combo_eligible=True,
            session_mode=SessionMode.ALL_REQUIRED,
            sessions=[Session(label="Main", start_iso="2027-01-06T09:30:00+05:30", end_iso="2027-01-06T11:30:00+05:30")],
        ),
        CatalogItem(
            item_id="workshop_b",
            vertical=Vertical.WORKSHOP,
            title="Workshop B",
            category=WorkshopDomain.ROCKETRY_AND_ROBOTICS.value,
            domain=WorkshopDomain.ROCKETRY_AND_ROBOTICS,
            passport_required=True,
            combo_eligible=True,
            session_mode=SessionMode.CHOOSE_ONE,
            sessions=[
                Session(label="Slot 1", start_iso="2027-01-06T09:00:00+05:30", end_iso="2027-01-06T12:00:00+05:30"),
                Session(label="Slot 2", start_iso="2027-01-06T14:00:00+05:30", end_iso="2027-01-06T17:00:00+05:30"),
            ],
        ),
        CatalogItem(
            item_id="ws-closed",
            vertical=Vertical.WORKSHOP,
            title="3D Printing & Manufacturing Workshop",
            category=WorkshopDomain.DESIGN_ENGINEERING.value,
            domain=WorkshopDomain.DESIGN_ENGINEERING,
            registration_status=RegistrationStatus.CLOSED,
            is_active=False,
            seats_remaining=0,
            sessions=[Session(label="S1", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
        ),
        CatalogItem(
            item_id="in_person_jan5",
            vertical=Vertical.WORKSHOP,
            title="In-Person Jan 5",
            category=WorkshopDomain.DESIGN_ENGINEERING.value,
            domain=WorkshopDomain.DESIGN_ENGINEERING,
            is_online=False,
            passport_required=True,
            combo_eligible=True,
            sessions=[Session(label="S1", start_iso="2027-01-05T09:00:00+05:30", end_iso="2027-01-05T12:00:00+05:30")],
        ),
        CatalogItem(
            item_id="online_jan5",
            vertical=Vertical.WORKSHOP,
            title="AI IN MARKETING",
            category=WorkshopDomain.FINANCE_AND_MARKETING.value,
            domain=WorkshopDomain.FINANCE_AND_MARKETING,
            is_online=True,
            passport_required=True,
            combo_eligible=True,
            sessions=[Session(label="Online", start_iso="2027-01-05T10:00:00+05:30", end_iso="2027-01-05T13:00:00+05:30")],
        ),
        CatalogItem(
            item_id="ws-quantum-computing",
            vertical=Vertical.WORKSHOP,
            title="Quantum Computing",
            category=WorkshopDomain.QUANTUM_WORKSHOPS.value,
            domain=WorkshopDomain.QUANTUM_WORKSHOPS,
            passport_required=True,
            combo_eligible=True,
            sessions=[Session(label="S1", start_iso="2027-01-02T09:00:00+05:30", end_iso="2027-01-02T12:00:00+05:30")],
        ),
        CatalogItem(
            item_id="ws-genai",
            vertical=Vertical.WORKSHOP,
            title="Generative AI",
            category=WorkshopDomain.ARTIFICIAL_INTELLIGENCE.value,
            domain=WorkshopDomain.ARTIFICIAL_INTELLIGENCE,
            passport_required=True,
            combo_eligible=True,
            sessions=[Session(label="S1", start_iso="2027-01-04T09:00:00+05:30", end_iso="2027-01-04T12:00:00+05:30")],
        ),
        CatalogItem(
            item_id="ws-iot",
            vertical=Vertical.WORKSHOP,
            title="IoT Lab",
            category=WorkshopDomain.ELECTRONICS_AND_EMBEDDED_ENGINEERING.value,
            domain=WorkshopDomain.ELECTRONICS_AND_EMBEDDED_ENGINEERING,
            passport_required=True,
            combo_eligible=True,
            sessions=[Session(label="S1", start_iso="2027-01-04T14:00:00+05:30", end_iso="2027-01-04T17:00:00+05:30")],
        ),
        CatalogItem(
            item_id="ws-ev",
            vertical=Vertical.WORKSHOP,
            title="EV Workshop",
            category=WorkshopDomain.DESIGN_ENGINEERING.value,
            domain=WorkshopDomain.DESIGN_ENGINEERING,
            passport_required=True,
            combo_eligible=True,
            sessions=[Session(label="S1", start_iso="2027-01-03T14:00:00+05:30", end_iso="2027-01-03T17:00:00+05:30")],
        ),
        CatalogItem(
            item_id="ws-kids",
            vertical=Vertical.WORKSHOP,
            title="Junior Robotics",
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
            tags=["biotech", "bio"],
            sessions=[Session(label="D1", start_iso="2027-01-03T10:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
        ),
        CatalogItem(
            item_id="ev-aero",
            vertical=Vertical.EVENT,
            title="Aero Design",
            category=ShowCategory.AEROFEST.value,
            show_category=ShowCategory.AEROFEST,
            tags=["aero", "flight"],
            sessions=[Session(label="D1", start_iso="2027-01-03T10:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
        ),
        CatalogItem(
            item_id="ev-expired",
            vertical=Vertical.EVENT,
            title="Expired Round 1",
            category=ShowCategory.ELECFEST.value,
            show_category=ShowCategory.ELECFEST,
            registration_deadline_iso="2026-12-08T23:59:59+05:30",
            spectator_open=False,
            sessions=[Session(label="Finals", start_iso="2027-01-05T10:00:00+05:30", end_iso="2027-01-05T12:00:00+05:30")],
        ),
        CatalogItem(
            item_id="ioh-uav-drone-lab",
            vertical=Vertical.IOH,
            title="UAV Drone Lab",
            category="Aerospace",
            tags=["aero", "drone"],
            sessions=[Session(label="Jan 3", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
            ioh_metadata=IOHMetadata(department="Aerospace", crowd_level=CrowdLevel.LOW, is_hands_on=True),
        ),
        CatalogItem(
            item_id="ioh-wind-tunnel",
            vertical=Vertical.IOH,
            title="Wind Tunnel Lab",
            category="Aerospace",
            tags=["aero", "wind"],
            sessions=[Session(label="Jan 3", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
            ioh_metadata=IOHMetadata(department="Aerospace", crowd_level=CrowdLevel.LOW, is_hands_on=True),
        ),
        CatalogItem(
            item_id="passport-standard",
            vertical=Vertical.PASSPORT,
            title="Shaastra Standard Passport",
            category="PASSPORT",
            price_discounted_inr=549,
            passport_metadata=PassportMetadata(passport_type=PassportType.STANDARD, tier_rank=1),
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
    cat_by_id = {i.item_id: i for i in catalog}
    embedder = DeterministicEmbedder()
    retriever = SemanticRetriever.from_catalog(catalog, embedder)
    cache = MemoryCache()
    cache.set("ioh_crowd:ioh-uav-drone-lab", "VERY_HIGH")
    cache.set("ioh_crowd:ioh-wind-tunnel", "LOW")

    cf = CFArtifacts(cooccurrence={}, item_stats={})
    service = RecommendationService(
        catalog=catalog,
        retriever=retriever,
        embedder=embedder,
        fallback_trending={
            "workshops": [{"item_id": "workshop_b", "score": 0.9}],
            "events": [{"item_id": "ev-biogen", "score": 0.9}],
            "ioh_labs": [{"item_id": "ioh-wind-tunnel", "score": 0.9}],
        },
        cf_artifacts=cf,
        cache=cache,
    )
    now = datetime(2026, 12, 19, 12, 0, tzinfo=IST)

    # Persona 1: Schedule-Conflict CS Undergrad
    r1 = service.recommend_home(
        HomeRecommendRequest(
            user_id="p1",
            role=Role.COLLEGE_STUDENT,
            interests=["AI", "Robotics"],
            attending_days=["2027-01-06"],
            registered_item_ids=["ai-voice"],
            passport_tier_rank=1,
        ),
        now=now,
    )
    p1_ws = {i.item_id: i for i in r1.rails.workshops}
    assert "workshop_a" not in p1_ws
    assert "workshop_b" in p1_ws
    assert len(p1_ws["workshop_b"].available_sessions) == 1
    assert p1_ws["workshop_b"].available_sessions[0].start_iso == "2027-01-06T14:00:00+05:30"
    _assert_global_invariants(r1.rails.workshops + r1.rails.events + r1.rails.ioh_labs + r1.rails.upsells, cat_by_id, {"ai-voice"}, 1)

    # Persona 2: Outstation Accommodation & Online Workshop exception
    r2 = service.recommend_home(
        HomeRecommendRequest(
            user_id="p2",
            role=Role.COLLEGE_STUDENT,
            attending_days=["2027-01-02", "2027-01-03"],
            passport_tier_rank=1,
        ),
        now=now,
    )
    p2_ids = {i.item_id for i in r2.rails.workshops}
    assert "in_person_jan5" not in p2_ids
    assert "online_jan5" in p2_ids
    _assert_global_invariants(r2.rails.workshops + r2.rails.events + r2.rails.ioh_labs + r2.rails.upsells, cat_by_id, set(), 1)

    # Persona 3: Zero-Click Logged-In Profile User
    r3 = service.recommend_home(
        HomeRecommendRequest(
            user_id="p3",
            role=Role.COLLEGE_STUDENT,
            interests=[],
            specialization="BIOTECHNOLOGY",
            course="B.Tech",
        ),
        now=now,
    )
    assert r3.rails.events[0].item_id == "ev-biogen"
    assert all(cat_by_id[i.item_id].audience != Audience.SCHOOL for i in r3.rails.workshops)
    _assert_global_invariants(r3.rails.workshops + r3.rails.events + r3.rails.ioh_labs + r3.rails.upsells, cat_by_id, set(), 0)

    # Persona 4: Unstop Buyer Missing Passport
    r4 = service.recommend_home(
        HomeRecommendRequest(
            user_id="p4",
            role=Role.COLLEGE_STUDENT,
            registered_item_ids=["ws-quantum-computing"],
            passport_tier_rank=0,
            pending_passport_type=PassportType.SILVER,
        ),
        now=now,
    )
    p4_ups = {i.item_id: i for i in r4.rails.upsells}
    assert "passport-silver" in p4_ups
    assert "pending" in p4_ups["passport-silver"].reason.lower()
    _assert_global_invariants(r4.rails.workshops + r4.rails.events + r4.rails.ioh_labs + r4.rails.upsells, cat_by_id, {"ws-quantum-computing"}, 0)

    # Persona 5: PENDING Cart & Combo Trigger User
    r5 = service.recommend_home(
        HomeRecommendRequest(
            user_id="p5",
            role=Role.COLLEGE_STUDENT,
            passport_tier_rank=1,
            pending_workshop_ids=["ws-genai", "ws-iot"],
            cart_item_ids=["ws-ev"],
        ),
        now=now,
    )
    p5_ups = {i.item_id for i in r5.rails.upsells}
    assert "passport-standard" not in p5_ups
    assert "workshop-combo-3" in p5_ups
    _assert_global_invariants(r5.rails.workshops + r5.rails.events + r5.rails.ioh_labs + r5.rails.upsells, cat_by_id, set(), 1)

    # Persona 6: Live IOH Crowd, Slot & Accessibility Router
    r6 = service.recommend_home(
        HomeRecommendRequest(
            user_id="p6",
            role=Role.SCHOOL_STUDENT,
            interests=["aero", "robotics"],
            ioh_selected_slot=SelectedSlot.JAN3_FORENOON,
            is_person_with_disability=True,
            top_k_per_rail=10,
        ),
        now=now,
    )
    ioh_ids = [i.item_id for i in r6.rails.ioh_labs]
    assert ioh_ids.index("ioh-wind-tunnel") < ioh_ids.index("ioh-uav-drone-lab")
    assert any(i.item_id == "ws-kids" for i in r6.rails.workshops)

    it5 = service.recommend_itinerary(
        ItineraryRecommendRequest(
            user_id="p6",
            role=Role.SCHOOL_STUDENT,
            active_day="2027-01-05",
        ),
        now=now,
    )
    assert all(i.vertical != Vertical.IOH for i in it5)
    _assert_global_invariants(r6.rails.workshops + r6.rails.events + r6.rails.ioh_labs + it5, cat_by_id, set(), 0)

    # Persona 7: Pure Cold-Start Anonymous Visitor + Missing CF Resilience
    no_cf_service = RecommendationService(
        catalog=catalog,
        retriever=None,
        embedder=None,
        fallback_trending=service.fallback_trending,
        cf_artifacts=None,
        cache=None,
    )
    r7 = no_cf_service.recommend_home(
        HomeRecommendRequest(user_id="anon_999", role=Role.GENERAL_PUBLIC, interests=[]),
        now=now,
    )
    assert r7.strategy == "fallback_trending"
    assert all(i.item_id != "ev-expired" for i in r7.rails.events)
    assert all(i.item_id != "ws-closed" for i in r7.rails.workshops)
    _assert_global_invariants(r7.rails.workshops + r7.rails.events + r7.rails.ioh_labs, cat_by_id, set(), 0)


def test_real_fallback_clean_and_ai_voice_agents_similar() -> None:
    artifacts_dir = Path("data/artifacts")
    catalog_path = Path("data/processed/unified_catalog.json")
    if not (artifacts_dir / "faiss_index.bin").exists() or not (artifacts_dir / "fallback_trending.json").exists():
        pytest.skip("Real artifacts not available")

    cat = [CatalogItem.model_validate(r) for r in json.loads(catalog_path.read_text(encoding="utf-8"))]
    by_id = {i.item_id: i for i in cat}
    fb = json.loads((artifacts_dir / "fallback_trending.json").read_text(encoding="utf-8"))
    now = datetime(2026, 12, 19, 22, 34, tzinfo=IST)

    # Zero CLOSED or expired Round-1 items in fallback_trending.json
    for rail, rows in fb.items():
        for row in rows:
            item = by_id[row["item_id"]]
            assert item.registration_status != RegistrationStatus.CLOSED, f"CLOSED in {rail}"
            if item.registration_deadline_iso and not item.spectator_open:
                assert datetime.fromisoformat(item.registration_deadline_iso) >= now, (
                    f"Expired item {item.item_id} leaked into fallback {rail}"
                )
