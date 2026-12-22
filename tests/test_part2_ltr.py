"""Unit tests for Phase 2.6 LTR, user-grouped CV, JSON persistence & Phase 2.5 audit fixes."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from src.config import IST
from src.etl.taxonomy import CanonicalBranch, DifficultyLevel, EnrichedCatalogEntry
from src.models.embedder import l2_normalize
from src.models.reranker_ce import build_item_card, build_user_card
from src.models.retriever import SemanticRetriever
from src.models.train_ranker import (
    LTRBundle,
    LinearLTRModel,
    group_kfold_splits,
    train_and_cv_ranker,
)
from src.ranking.pipeline import RecommendationService
from src.schemas.api import HomeRecommendRequest
from src.schemas.catalog import CatalogItem, IOHMetadata, Session
from src.schemas.common import Role, SessionMode, Vertical


class _TinyEmbedder:
    dimension = 3

    def encode(self, texts: list[str]) -> np.ndarray:
        return l2_normalize(np.ones((len(texts), 3), dtype=np.float32))

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts)


def test_user_grouped_cv_zero_overlap_and_json_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    # 10 users, 4 items each -> 40 rows
    users = np.repeat([f"u{i}" for i in range(10)], 4)
    qids = np.repeat([f"q{i}" for i in range(10)], 4)
    X = rng.normal(size=(40, 3))
    y = np.tile([1, 0, 0, 0], 10)
    # Make feature 0 strongly predictive of positive label
    X[y == 1, 0] += 3.0

    splits = group_kfold_splits(users, n_splits=5)
    assert len(splits) == 5
    for tr, va in splits:
        assert len(set(users[tr].tolist()) & set(users[va].tolist())) == 0

    model, cv = train_and_cv_ranker(
        X, y, users, qids, ["f_sig", "f_noise1", "f_noise2"], n_splits=5, c_grid=(0.1, 1.0)
    )
    assert cv["cv_ndcg5"] > 0.85
    assert model.coef[0] > 0.0

    # Pure JSON round-trip (NO pickle!)
    bundle = LTRBundle(
        warm=model,
        zeroclick=None,
        cross_vertical={"w_ce_ws": 0.2, "w_ce_ev": 0.2, "w_ce_ioh": 0.0},
        mmr_lambda=0.8,
        meta={"test": True},
    )
    path = tmp_path / "ltr_weights.json"
    bundle.save(path)
    loaded = LTRBundle.load(path)
    assert loaded is not None and loaded.warm is not None
    assert loaded.mmr_lambda == 0.8
    assert np.allclose(loaded.warm.score_matrix(X), model.score_matrix(X), atol=1e-4)

    # Graceful None return when missing
    assert LTRBundle.load(tmp_path / "does_not_exist.json") is None


def test_build_item_card_ioh_and_deterministic_seed_order() -> None:
    ioh_item = CatalogItem(
        item_id="ioh-mpcem",
        vertical=Vertical.IOH,
        title="Mechanical Performance of Civil Engineering Materials (MPCEM) Lab",
        category="Civil Engineering",
        description="Concrete testing.",
        ioh_metadata=IOHMetadata(department="Civil Engineering", is_hands_on=True),
    )
    en = EnrichedCatalogEntry(
        item_id="ioh-mpcem",
        clean_title="Civil Engineering Materials Testing Lab",
        technical_summary="Testing concrete beams and structural samples.",
        skills_taught=["concrete testing", "beam analysis", "load measurement"],
        topics=["civil engineering", "materials"],
        target_branches=[CanonicalBranch.CIVIL_ENV],
        difficulty=DifficultyLevel.INTERMEDIATE,
        ideal_attendee="Civil engineering students.",
        enrichment_source="mock",
    )
    card = build_item_card(ioh_item, en)
    assert "Institute Open House research lab" in card
    assert "Department: Civil Engineering." in card
    assert "Format: hands-on." in card
    assert "MPCEM" in card

    ws_a = CatalogItem(item_id="ws-a", vertical=Vertical.WORKSHOP, title="Alpha", category="AI")
    ws_b = CatalogItem(item_id="ws-b", vertical=Vertical.WORKSHOP, title="Beta", category="Bio")
    c_ab = build_user_card(seed_items=[ws_a, ws_b], is_person_with_disability=True)
    c_ba = build_user_card(seed_items=[ws_b, ws_a], is_person_with_disability=True)
    assert c_ab == c_ba
    assert "wheelchair-accessible" in c_ab


def test_allow_unknown_batch_soft_warning_tags_check_batch_conflict() -> None:
    s_am = Session(label="Morning", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")
    s_pm = Session(label="Afternoon", start_iso="2027-01-03T14:00:00+05:30", end_iso="2027-01-03T17:00:00+05:30")
    reg_ws = CatalogItem(
        item_id="ws-choose",
        vertical=Vertical.WORKSHOP,
        title="Choose One WS",
        category="AI",
        session_mode=SessionMode.CHOOSE_ONE,
        sessions=[s_am, s_pm],
    )
    cand_ws = CatalogItem(
        item_id="ws-am-only",
        vertical=Vertical.WORKSHOP,
        title="Morning Only WS",
        category="AI",
        session_mode=SessionMode.ALL_REQUIRED,
        sessions=[s_am],
    )
    items = [reg_ws, cand_ws]
    emb = _TinyEmbedder()
    ret = SemanticRetriever.from_catalog(items, emb)
    svc = RecommendationService(catalog=items, retriever=ret, embedder=emb, accuracy_profile="max")
    now = datetime(2026, 12, 19, 22, 0, tzinfo=IST)

    # Default False -> strictly blocked (0% conflict guarantee)
    req_strict = HomeRecommendRequest(
        user_id="u1", role=Role.COLLEGE_STUDENT, registered_item_ids=["ws-choose"]
    )
    assert req_strict.allow_unknown_batch_soft_warning is False
    r_strict = svc.recommend_home(req_strict, now=now)
    assert r_strict.rails.workshops == []

    # True -> allowed with "Check batch conflict" tag!
    req_soft = HomeRecommendRequest(
        user_id="u1",
        role=Role.COLLEGE_STUDENT,
        registered_item_ids=["ws-choose"],
        allow_unknown_batch_soft_warning=True,
    )
    r_soft = svc.recommend_home(req_soft, now=now)
    assert len(r_soft.rails.workshops) == 1
    assert "Check batch conflict" in r_soft.rails.workshops[0].tags
