"""Unit & integration tests for Part A audit fixes and Phase 4 features."""

from __future__ import annotations

import sys
import time
import types
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import CONFIRMED_DECAY_FLOOR, IST, PASSPORT_TIERS, resolve_device
from src.models.build_cf import compute_cf_and_stats
from src.models.embedder import l2_normalize
from src.models.retriever import InteractionSignal, SemanticRetriever
from src.ranking.constraints import evaluate_item
from src.ranking.pipeline import RecommendationService
from src.ranking.scorer import CFArtifacts, HybridScorer
from src.ranking.upsell import evaluate_combo_upsell, evaluate_passport_upsell
from src.schemas import (
    Audience,
    CatalogItem,
    PassportType,
    Role,
    Session,
    SessionMode,
    Vertical,
    WorkshopDomain,
)
from src.schemas.api import HomeRecommendRequest, ItineraryRecommendRequest
from src.services.cache import MemoryCache, assign_ab_variant, build_cache_backend


class _SimpleEmbedder:
    dimension = 2

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 2), dtype=np.float32)
        for idx, text in enumerate(texts):
            t = text.lower()
            if "ai" in t:
                out[idx, 0] += 1.0
            if "bio" in t:
                out[idx, 1] += 1.0
            if float(np.linalg.norm(out[idx])) == 0.0:
                out[idx] = np.array([1.0, 0.0], dtype=np.float32)
        return l2_normalize(out)


def test_resolve_device_auto_and_platinum_perks(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_on = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake_on)
    assert resolve_device("auto") == "cuda"

    fake_off = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_off)
    assert resolve_device("auto") == "cpu"

    assert "Non-cloth merch" not in PASSPORT_TIERS["PLATINUM"]["perks"]
    assert "1 Clothing Merchandise item" in PASSPORT_TIERS["PLATINUM"]["perks"]


def test_weighted_cosine_cf_and_timestamp_tie_breaker() -> None:
    now = datetime(2026, 12, 20, 12, 0, tzinfo=IST)
    df_success = pd.DataFrame(
        [
            {"user_id": "u1", "item_id": "a", "weight": 10.0, "is_confirmed_ownership": True, "source_table": "WorkshopPurchaseItem", "timestamp_iso": "2026-12-10T10:00:00+05:30"},
            {"user_id": "u1", "item_id": "b", "weight": 10.0, "is_confirmed_ownership": True, "source_table": "WorkshopPurchaseItem", "timestamp_iso": "2026-12-10T10:00:00+05:30"},
        ]
    )
    df_pending = df_success.copy()
    df_pending["weight"] = 5.0
    df_pending["is_confirmed_ownership"] = False

    co_s, st_s, _ = compute_cf_and_stats(df_success, now=now)
    co_p, st_p, _ = compute_cf_and_stats(df_pending, now=now)

    # With smoothing=1.0: SUCCESS -> 1.0 / 2.0 = 0.5; PENDING -> 0.25 / 1.25 = 0.2
    assert co_s["a"]["b"]["sim"] > co_p["a"]["b"]["sim"]
    assert co_s["a"]["b"]["count"] == 1
    assert co_p["a"]["b"]["count"] == 1
    assert st_s["a"]["confirmed_unique_users"] == 1.0
    assert st_p["a"]["confirmed_unique_users"] == 0.0

    # Timestamp tie-breaker: newer timestamp kept for identical weight
    df_tie = pd.DataFrame(
        [
            {"user_id": "u1", "item_id": "a", "weight": 10.0, "is_confirmed_ownership": True, "source_table": "WorkshopPurchaseItem", "timestamp_iso": "2026-12-01T10:00:00+05:30"},
            {"user_id": "u1", "item_id": "a", "weight": 10.0, "is_confirmed_ownership": True, "source_table": "WorkshopPurchaseItem", "timestamp_iso": "2026-12-19T10:00:00+05:30"},
        ]
    )
    _co, st_tie, _ = compute_cf_and_stats(df_tie, now=now)
    assert st_tie["a"]["trending_score"] == 1.0


def test_scorer_empty_seeds_no_penalty_and_5of5_beats_1of5() -> None:
    cf = CFArtifacts(
        cooccurrence={
            "cand_1of5": {"s1": {"sim": 0.8, "count": 5}},
            "cand_5of5": {f"s{i}": {"sim": 0.8, "count": 5} for i in range(1, 6)},
        },
        item_stats={
            "pop_ws": {"confirmed_unique_users": 30.0, "trending_score": 0.5},
        },
    )
    scorer = HybridScorer(cf)

    # Empty seeds: must use (0.7, 0.0, 0.3) -> 0.7*0.8 + 0.3*0.5 = 0.71 (NOT 0.4*0.8 + 0.2*0.5 = 0.42!)
    assert scorer.score_item("pop_ws", semantic_score=0.8, seed_item_weights={}) == pytest.approx(0.71)

    # 5-of-5 matched seeds strictly beats 1-of-5 matched seeds
    seeds = {f"s{i}": 10.0 for i in range(1, 6)}
    assert cf.cf_score_for_user("cand_5of5", seeds) == pytest.approx(0.8)
    assert cf.cf_score_for_user("cand_1of5", seeds) == pytest.approx(0.16)


def test_confirmed_interaction_decay_floor() -> None:
    cat = [
        CatalogItem(item_id="ws-ai", vertical=Vertical.WORKSHOP, title="AI Workshop", category="ARTIFICIAL INTELLIGENCE"),
        CatalogItem(item_id="ws-bio", vertical=Vertical.WORKSHOP, title="Bio Workshop", category="AI & BIOTECHNOLOGIES"),
    ]
    retriever = SemanticRetriever.from_catalog(cat, _SimpleEmbedder())
    # Week-old confirmed purchase (168h ago): decay floored at 0.25 -> effective weight 2.5
    # Brand-new page_view (0h ago): effective weight 1.0
    vec, mode = retriever.build_user_vector(
        interactions=[
            InteractionSignal(item_id="ws-ai", weight=10.0, hours_ago=168.0),
            InteractionSignal(item_id="ws-bio", weight=1.0, hours_ago=0.0),
        ]
    )
    assert mode == "interaction_vector"
    assert vec is not None
    expected_ai = 10.0 * CONFIRMED_DECAY_FLOOR
    assert expected_ai > 1.0
    assert vec[0] > vec[1]


def test_attending_days_rejects_partial_all_required_and_exact_deadline() -> None:
    two_day_ws = CatalogItem(
        item_id="agentic-2day",
        vertical=Vertical.WORKSHOP,
        title="Agentic AI",
        category="ARTIFICIAL INTELLIGENCE",
        session_mode=SessionMode.ALL_REQUIRED,
        sessions=[
            Session(label="Day 1", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30"),
            Session(label="Day 2", start_iso="2027-01-04T09:00:00+05:30", end_iso="2027-01-04T12:00:00+05:30"),
        ],
    )
    exact_dl_ev = CatalogItem(
        item_id="ev-exact-dl",
        vertical=Vertical.EVENT,
        title="Exact Deadline",
        category="IGNITE",
        registration_deadline_iso="2026-12-19T12:00:00+05:30",
        spectator_open=False,
        sessions=[Session(label="S", start_iso="2027-01-03T10:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
    )
    cat_by_id = {two_day_ws.item_id: two_day_ws, exact_dl_ev.item_id: exact_dl_ev}
    now = datetime(2026, 12, 19, 12, 0, tzinfo=IST)

    # 1-day visitor must NOT get a 2-day ALL_REQUIRED workshop
    r_1day = evaluate_item(
        two_day_ws, role=Role.COLLEGE_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=cat_by_id,
        attending_days={"2027-01-03"}, now=now,
    )
    assert r_1day.allowed is False

    # 2-day visitor gets it
    r_2day = evaluate_item(
        two_day_ws, role=Role.COLLEGE_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=cat_by_id,
        attending_days={"2027-01-03", "2027-01-04"}, now=now,
    )
    assert r_2day.allowed is True

    # deadline == now is expired
    r_dl = evaluate_item(
        exact_dl_ev, role=Role.COLLEGE_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=cat_by_id, now=now,
    )
    assert r_dl.allowed is False


def test_upsell_platinum_delta_non_cloth_and_distinct_combo_ids() -> None:
    cat = {
        "merch-noncloth": CatalogItem(item_id="merch-noncloth", vertical=Vertical.EVENT, title="Non-cloth merch pack", category="IGNITE"),
        "merch-tee": CatalogItem(item_id="merch-tee", vertical=Vertical.MERCH, title="Shaastra T-Shirt", category="MERCH"),
        "ws-1": CatalogItem(item_id="ws-1", vertical=Vertical.WORKSHOP, title="W1", category="ARTIFICIAL INTELLIGENCE", combo_eligible=True, price_discounted_inr=649),
        "ws-2": CatalogItem(item_id="ws-2", vertical=Vertical.WORKSHOP, title="W2", category="DESIGN ENGINEERING", combo_eligible=True, price_discounted_inr=649),
    }

    # "Non-cloth merch" must NOT trigger clothing Platinum upgrade
    assert evaluate_passport_upsell(
        passport_tier_rank=1,
        pending_passport_type=None,
        registered_item_ids=[],
        cart_item_ids=[],
        pending_workshop_ids=[],
        viewed_item_ids=["merch-noncloth"],
        catalog_by_id=cat,
    ) is None

    # Rank 1 (STANDARD ₹549) viewing clothing merch -> delta ₹350 (NOT "₹100 more")
    up_std = evaluate_passport_upsell(
        passport_tier_rank=1,
        pending_passport_type=None,
        registered_item_ids=[],
        cart_item_ids=["merch-tee"],
        pending_workshop_ids=[],
        catalog_by_id=cat,
    )
    assert up_std is not None and up_std.item_id == "passport-platinum"
    assert "₹350" in up_std.reason

    # Rank 3 (GOLD ₹799) -> "₹100 more"
    up_gold = evaluate_passport_upsell(
        passport_tier_rank=3,
        pending_passport_type=None,
        registered_item_ids=[],
        cart_item_ids=[],
        pending_workshop_ids=[],
        catalog_by_id=cat,
    )
    assert up_gold is not None and "₹100" in up_gold.reason

    # Distinct combo item_ids for n=1 vs n=2
    c1 = evaluate_combo_upsell(cart_item_ids=["ws-1"], pending_workshop_ids=[], catalog_by_id=cat)
    c2 = evaluate_combo_upsell(cart_item_ids=["ws-1", "ws-2"], pending_workshop_ids=[], catalog_by_id=cat)
    assert c1 is not None and c1.item_id == "workshop-combo-2-nudge"
    assert c2 is not None and c2.item_id == "workshop-combo-2"


def test_itinerary_all_required_books_all_sessions_and_returning_user_vector() -> None:
    dual_req = CatalogItem(
        item_id="ws-dual-req",
        vertical=Vertical.WORKSHOP,
        title="AI Dual Session Required",
        category=WorkshopDomain.ARTIFICIAL_INTELLIGENCE.value,
        domain=WorkshopDomain.ARTIFICIAL_INTELLIGENCE,
        combo_eligible=True,
        passport_required=True,
        session_mode=SessionMode.ALL_REQUIRED,
        sessions=[
            Session(label="AM", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T11:00:00+05:30"),
            Session(label="PM", start_iso="2027-01-03T14:00:00+05:30", end_iso="2027-01-03T16:00:00+05:30"),
        ],
    )
    conflicting_pm = CatalogItem(
        item_id="ev-pm",
        vertical=Vertical.EVENT,
        title="AI PM Event",
        category="IGNITE",
        sessions=[Session(label="PM", start_iso="2027-01-03T14:30:00+05:30", end_iso="2027-01-03T15:30:00+05:30")],
    )
    ws_owned = CatalogItem(
        item_id="ws-owned",
        vertical=Vertical.WORKSHOP,
        title="AI Owned",
        category=WorkshopDomain.ARTIFICIAL_INTELLIGENCE.value,
        domain=WorkshopDomain.ARTIFICIAL_INTELLIGENCE,
        combo_eligible=True,
        passport_required=True,
        sessions=[Session(label="S", start_iso="2027-01-04T09:00:00+05:30", end_iso="2027-01-04T11:00:00+05:30")],
    )
    catalog = [dual_req, conflicting_pm, ws_owned]
    retriever = SemanticRetriever.from_catalog(catalog, _SimpleEmbedder())
    cf = CFArtifacts(cooccurrence={}, item_stats={})
    service = RecommendationService(catalog=catalog, retriever=retriever, embedder=_SimpleEmbedder(), cf_artifacts=cf)
    now = datetime(2026, 12, 19, 12, 0, tzinfo=IST)

    # Itinerary must return BOTH sessions of dual_req and NOT double-book conflicting_pm
    it = service.recommend_itinerary(
        ItineraryRecommendRequest(
            user_id="u1",
            role=Role.COLLEGE_STUDENT,
            interests=["AI"],
            active_day="2027-01-03",
        ),
        now=now,
    )
    ids = [r.item_id for r in it]
    assert "ws-dual-req" in ids
    assert "ev-pm" not in ids
    dual_card = next(r for r in it if r.item_id == "ws-dual-req")
    assert len(dual_card.available_sessions) == 2

    # Returning user with NO chips triggers interaction_vector -> hybrid_v1
    # And ws-owned duplicated in cart_item_ids must NOT trigger combo upsell!
    home = service.recommend_home(
        HomeRecommendRequest(
            user_id="ret_u",
            role=Role.COLLEGE_STUDENT,
            interests=[],
            registered_item_ids=["ws-owned"],
            cart_item_ids=["ws-owned"],
            passport_tier_rank=1,
        ),
        now=now,
    )
    assert home.strategy == "hybrid_v1"
    assert not any("combo" in u.item_id for u in home.rails.upsells)


def test_api_health_cf_loaded_timeout_fallback_ab_and_redis_fallback() -> None:
    cat = [
        CatalogItem(
            item_id="ws-ai",
            vertical=Vertical.WORKSHOP,
            title="AI Voice",
            category=WorkshopDomain.ARTIFICIAL_INTELLIGENCE.value,
            sessions=[Session(label="S", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
        )
    ]
    cf = CFArtifacts(cooccurrence={}, item_stats={})
    retriever = SemanticRetriever.from_catalog(cat, _SimpleEmbedder())

    class _SlowService(RecommendationService):
        def recommend_home(self, req, **kwargs):
            time.sleep(0.5)
            return super().recommend_home(req, **kwargs)

    slow_svc = _SlowService(
        catalog=cat,
        retriever=retriever,
        embedder=_SimpleEmbedder(),
        fallback_trending={"workshops": [{"item_id": "ws-ai", "score": 0.9}], "events": [], "ioh_labs": []},
        cf_artifacts=cf,
    )
    app = create_app(service=slow_svc)
    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["cf_loaded"] is True

        # Timeout returns HTTP 200 fallback_timeout (never 500!)
        r = client.post(
            "/api/v1/recommend/home",
            json={"user_id": "slow_u", "role": "college_student", "registered_item_ids": ["nonexistent"]},
        )
        assert r.status_code == 200
        assert r.json()["strategy"] == "fallback_timeout"

    # Sticky deterministic A/B routing
    assert assign_ab_variant("user_42", enabled=False, salt="s") == "hybrid"
    v1 = assign_ab_variant("user_42", enabled=True, salt="s")
    v2 = assign_ab_variant("user_42", enabled=True, salt="s")
    assert v1 == v2
    assert v1 in {"hybrid", "baseline_trending"}
    variants = {assign_ab_variant(f"u_{i}", enabled=True, salt="shaastra") for i in range(100)}
    assert variants == {"hybrid", "baseline_trending"}

    # Redis unreachable falls back cleanly to MemoryCache
    cache = build_cache_backend("redis", "redis://127.0.0.1:1/0")
    assert cache.backend_name == "memory"


def test_post_phase4_multiday_active_day_school_guardrail_and_scorer_no_fake_bias() -> None:
    agentic = CatalogItem(
        item_id="ws-agentic-jan45",
        vertical=Vertical.WORKSHOP,
        title="Agentic AI",
        category="ARTIFICIAL INTELLIGENCE",
        session_mode=SessionMode.ALL_REQUIRED,
        sessions=[
            Session(label="Day 1", start_iso="2027-01-04T09:00:00+05:30", end_iso="2027-01-04T12:00:00+05:30"),
            Session(label="Day 2", start_iso="2027-01-05T09:00:00+05:30", end_iso="2027-01-05T12:00:00+05:30"),
        ],
    )
    jan5_blocker = CatalogItem(
        item_id="ws-jan5-conflict",
        vertical=Vertical.WORKSHOP,
        title="Jan 5 Conflict",
        category="DESIGN ENGINEERING",
        sessions=[
            Session(label="S", start_iso="2027-01-05T10:00:00+05:30", end_iso="2027-01-05T11:30:00+05:30"),
        ],
    )
    juniors = CatalogItem(
        item_id="44e85017-b227-4c12-b13c-ff8479dd8a5d",
        vertical=Vertical.EVENT,
        title="MINDMAZE-SHAASTRA JUNIORS",
        category="IGNITE",
        audience=Audience.SCHOOL,
        price_discounted_inr=100.0,  # non-zero price must STILL be blocked for college/industry!
        sessions=[Session(label="S", start_iso="2027-01-04T14:00:00+05:30", end_iso="2027-01-04T16:00:00+05:30")],
    )
    cat_by_id = {i.item_id: i for i in (agentic, jan5_blocker, juniors)}
    now = datetime(2026, 12, 19, 12, 0, tzinfo=IST)

    # Allowed on active_day=Jan 4 when attending BOTH Jan 4 & Jan 5
    r_ok = evaluate_item(
        agentic, role=Role.COLLEGE_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=cat_by_id,
        attending_days={"2027-01-04", "2027-01-05"}, active_day="2027-01-04", now=now,
    )
    assert r_ok.allowed is True
    assert len(r_ok.available_sessions) == 1
    assert r_ok.available_sessions[0].label == "Day 1"

    # Rejected when attending ONLY Jan 4
    r_1day = evaluate_item(
        agentic, role=Role.COLLEGE_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=cat_by_id,
        attending_days={"2027-01-04"}, active_day="2027-01-04", now=now,
    )
    assert r_1day.allowed is False

    # Rejected on active_day=Jan 4 when Jan 5 conflicts with a confirmed booking!
    jan5_intervals = [
        (datetime.fromisoformat(s.start_iso), datetime.fromisoformat(s.end_iso))
        for s in jan5_blocker.sessions
    ]
    r_conflict = evaluate_item(
        agentic, role=Role.COLLEGE_STUDENT, registered_item_ids={"ws-jan5-conflict"},
        cart_or_pending_ids=set(), confirmed_intervals=jan5_intervals, catalog_by_id=cat_by_id,
        attending_days={"2027-01-04", "2027-01-05"}, active_day="2027-01-04", now=now,
    )
    assert r_conflict.allowed is False

    # MINDMAZE-SHAASTRA JUNIORS blocked for college & industry, allowed for school
    assert evaluate_item(
        juniors, role=Role.COLLEGE_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=cat_by_id, now=now,
    ).allowed is False
    assert evaluate_item(
        juniors, role=Role.INDUSTRY, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=cat_by_id, now=now,
    ).allowed is False
    assert evaluate_item(
        juniors, role=Role.SCHOOL_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=cat_by_id, now=now,
    ).allowed is True

    # Scorer must NOT pull fake alphabetical fallback_trending_score when CF is loaded & s_trend==0.0
    cf = CFArtifacts(cooccurrence={}, item_stats={})
    scorer = HybridScorer(cf)
    assert scorer.score_item(
        "unranked-event",
        semantic_score=0.8,
        seed_item_weights={},
        fallback_trending_score=0.95,
    ) == pytest.approx(0.56)  # 0.7 * 0.8 + 0.3 * 0.0 (NOT 0.7*0.8 + 0.3*0.95!)


def test_memory_cache_lru_and_fallback_trending_response_cached() -> None:
    lru = MemoryCache(maxsize=2)
    lru.set("a", 1)
    lru.set("b", 2)
    assert lru.get("a") == 1  # touch 'a' so 'b' is least-recently-used
    lru.set("c", 3)
    assert lru.get("b") is None
    assert lru.get("a") == 1
    assert lru.get("c") == 3

    cat = [
        CatalogItem(
            item_id="ws-1",
            vertical=Vertical.WORKSHOP,
            title="AI Voice",
            category=WorkshopDomain.ARTIFICIAL_INTELLIGENCE.value,
            sessions=[Session(label="S", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
        )
    ]

    class _CountingFallbackService(RecommendationService):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def recommend_home(self, req, **kwargs):
            self.calls += 1
            return self.build_fallback_home_response(req, strategy="fallback_trending")

    svc = _CountingFallbackService(
        catalog=cat,
        retriever=None,
        embedder=None,
        fallback_trending={"workshops": [{"item_id": "ws-1", "score": 0.9}], "events": [], "ioh_labs": []},
    )
    app = create_app(service=svc)
    with TestClient(app) as client:
        r1 = client.post("/api/v1/recommend/home", json={"user_id": "anon_1", "role": "general_public"})
        r2 = client.post("/api/v1/recommend/home", json={"user_id": "anon_2", "role": "general_public"})
        assert r1.status_code == 200 and r1.json()["strategy"] == "fallback_trending"
        assert r2.status_code == 200 and r2.json()["strategy"] == "fallback_trending"
        assert r2.json()["user_id"] == "anon_2"
        assert svc.calls == 1  # second call served directly from cache!


def test_fallback_single_interaction_tiebreaker_and_load_shedding(tmp_path) -> None:
    import asyncio
    from src.models.build_index import build_fallback_trending

    # 1. Single interaction on "Zzz Obscure Event" must keep curated "Robowars" ahead of "Alpha Event"
    events_cat = [
        CatalogItem(item_id="ev-alpha", vertical=Vertical.EVENT, title="Alpha Event", category="IGNITE"),
        CatalogItem(item_id="ev-robowars", vertical=Vertical.EVENT, title="Robowars", category="AEROFEST"),
        CatalogItem(item_id="ev-zzz", vertical=Vertical.EVENT, title="Zzz Obscure Event", category="IGNITE"),
    ]
    inter_path = tmp_path / "interactions.parquet"
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "ev-zzz", "weight": 10.0, "source_table": "UnstopRegistration"}]
    ).to_parquet(inter_path, index=False)

    fb = build_fallback_trending(events_cat, inter_path)
    ordered_titles = [row["title"] for row in fb["events"]]
    assert ordered_titles == ["Zzz Obscure Event", "Robowars", "Alpha Event"]

    # 2. Saturated compute semaphore sheds load immediately to static fallback_timeout
    ws_cat = [
        CatalogItem(
            item_id="ws-1",
            vertical=Vertical.WORKSHOP,
            title="AI Voice",
            category=WorkshopDomain.ARTIFICIAL_INTELLIGENCE.value,
            sessions=[Session(label="S", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
        )
    ]

    class _NeverCalledService(RecommendationService):
        def recommend_home(self, req, **kwargs):
            raise AssertionError("Should have shed load before calling recommend_home")

    svc = _NeverCalledService(
        catalog=ws_cat,
        retriever=None,
        embedder=None,
        fallback_trending={"workshops": [{"item_id": "ws-1", "score": 0.9}], "events": [], "ioh_labs": []},
    )
    app = create_app(service=svc)
    with TestClient(app) as client:
        # Force semaphore to zero available permits to simulate saturation
        app.state.compute_semaphore = asyncio.Semaphore(0)
        r = client.post(
            "/api/v1/recommend/home",
            json={"user_id": "u_shed", "role": "college_student", "registered_item_ids": ["nonexistent"]},
        )
        assert r.status_code == 200
        assert r.json()["strategy"] == "fallback_timeout"
        assert r.json()["rails"]["workshops"][0]["item_id"] == "ws-1"
