"""Unit tests for Phase 2.5 Cross-Encoder reranker, gating & allow_pickle=False CF loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.etl.taxonomy import CanonicalBranch, DifficultyLevel, EnrichedCatalogEntry
from src.models.build_cf import fit_ease, fit_ppmi, fit_rp3beta, fit_weighted_cosine, save_max_cf_models
from src.models.embedder import l2_normalize
from src.models.priors import DemographicPriors
from src.models.reranker_ce import (
    CrossEncoderReranker,
    build_item_card,
    build_user_card,
    make_ce_cache_key,
)
from src.models.retriever import SemanticRetriever
from src.ranking.pipeline import RecommendationService
from src.ranking.scorer import load_max_cf_artifacts, score_calibrated_pool
from src.schemas.api import HomeRecommendRequest
from src.schemas.catalog import CatalogItem
from src.schemas.common import Role, Vertical


class _FakeCrossEncoder:
    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 16, show_progress_bar: bool = False) -> np.ndarray:
        self.calls.append(list(pairs))
        scores = []
        for q, d in pairs:
            score = 0.0
            if "bio" in q.lower() and "bio" in d.lower():
                score += 4.0
            if "ai" in q.lower() and "ai" in d.lower():
                score += 2.0
            scores.append(score)
        return np.asarray(scores, dtype=np.float32)


class _TinyEmbedder:
    dimension = 3

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.ones((len(texts), 3), dtype=np.float32)
        return l2_normalize(out)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts)


def test_user_and_item_cards_zero_pii_and_cache_determinism(tmp_path: Path) -> None:
    item_bio = CatalogItem(
        item_id="ws-bio",
        vertical=Vertical.WORKSHOP,
        title="Microbial Biomimicry",
        category="AI & BIOTECHNOLOGIES",
        description="Bio-inspired design lab.",
    )
    item_ai = CatalogItem(
        item_id="ws-ai",
        vertical=Vertical.WORKSHOP,
        title="AI Voice Agents",
        category="ARTIFICIAL INTELLIGENCE",
        description="LLM voice pipeline.",
    )
    enriched = {
        "ws-bio": EnrichedCatalogEntry(
            item_id="ws-bio",
            clean_title="Microbial Biomimicry Lab",
            technical_summary="Biotech systems and microbial design.",
            skills_taught=["bio assays", "biomimicry", "microscopy"],
            topics=["biotechnology", "biology"],
            target_branches=[CanonicalBranch.BIOTECH_BIO],
            difficulty=DifficultyLevel.INTERMEDIATE,
            ideal_attendee="Biotech students.",
            enrichment_source="mock",
        )
    }

    user_card = build_user_card(
        role="college_student",
        specialization="Biotechnology",
        course="B.Tech",
        interests=["Biotech"],
        seed_items=[item_ai],
        enriched_by_id=enriched,
    )
    assert "user_id" not in user_card.lower()
    assert "Biotechnology" in user_card
    assert "AI Voice Agents" in user_card

    item_card = build_item_card(item_bio, enriched["ws-bio"])
    assert "Biotechnology & Life Sciences (BIOTECH_BIO)" in item_card

    k1 = make_ce_cache_key("mock-ce", user_card, "ws-bio")
    k2 = make_ce_cache_key("mock-ce", user_card, "ws-bio")
    assert k1 == k2 and len(k1) == 64

    fake_ce = _FakeCrossEncoder()
    cache_path = tmp_path / "ce_scores_cache.json"
    reranker = CrossEncoderReranker(
        model_name="mock-ce",
        cache_path=cache_path,
        _model_override=fake_ce,
    )
    raw1, cal1 = reranker.score_candidates(user_card, [item_bio, item_ai], enriched)
    assert raw1["ws-bio"] > raw1["ws-ai"]
    assert 0.0 < cal1["ws-ai"] < cal1["ws-bio"] < 1.0
    assert len(fake_ce.calls) == 1
    reranker.save_cache()
    assert cache_path.exists()

    # Second reranker instance loads cache -> 0 new predict() calls
    fake_ce2 = _FakeCrossEncoder()
    reranker2 = CrossEncoderReranker(
        model_name="mock-ce",
        cache_path=cache_path,
        _model_override=fake_ce2,
    )
    raw2, _ = reranker2.score_candidates(user_card, [item_bio, item_ai], enriched)
    assert raw2 == raw1
    assert fake_ce2.calls == []
    assert reranker2.cache_hits == 2


def test_fast_isolation_and_gated_prior_and_allow_pickle_false(tmp_path: Path) -> None:
    items = [
        CatalogItem(item_id="ws-bio", vertical=Vertical.WORKSHOP, title="Microbial Bio", category="Bio"),
        CatalogItem(item_id="ws-ai", vertical=Vertical.WORKSHOP, title="AI Workshop", category="AI"),
    ]
    emb = _TinyEmbedder()
    ret = SemanticRetriever.from_catalog(items, emb)
    fake_ce = _FakeCrossEncoder()
    reranker = CrossEncoderReranker(model_name="mock-ce", _model_override=fake_ce)

    # profile="fast" NEVER calls cross-encoder
    svc_fast = RecommendationService(
        catalog=items,
        retriever=ret,
        embedder=emb,
        accuracy_profile="fast",
        cross_encoder=reranker,
        use_cross_encoder=True,
    )
    req_chips = HomeRecommendRequest(
        user_id="u1",
        role=Role.COLLEGE_STUDENT,
        specialization="Biotechnology",
        interests=["AI"],
    )
    svc_fast.recommend_home(req_chips)
    assert fake_ce.calls == []

    # Gated w_prior: onboarding_chips ignores demographic_priors; zero_click_profile applies them
    priors = DemographicPriors(
        global_prior={"ws-bio": 0.5, "ws-ai": 0.5},
        branch_prior={"BIOTECH_BIO": {"ws-bio": 0.99, "ws-ai": 0.01}},
    )
    svc_max = RecommendationService(
        catalog=items,
        retriever=ret,
        embedder=emb,
        accuracy_profile="max",
        use_calibration=True,
        demographic_priors=priors,
        w_prior=0.5,
    )
    # Explicit onboarding chip -> priors skipped -> identical calibrated scores (no Bio boost!)
    r_chips = svc_max.recommend_home(req_chips)
    chip_scores = {x.item_id: x.score for x in r_chips.rails.workshops}
    assert chip_scores["ws-bio"] == chip_scores["ws-ai"]

    # Zero-click (no interests) -> priors applied -> "ws-bio" strictly outranks "ws-ai"
    req_zc = HomeRecommendRequest(
        user_id="u2",
        role=Role.COLLEGE_STUDENT,
        specialization="Biotechnology",
        interests=[],
    )
    r_zc = svc_max.recommend_home(req_zc)
    assert r_zc.rails.workshops[0].item_id == "ws-bio"
    assert r_zc.rails.workshops[0].score > r_zc.rails.workshops[1].score

    # w_prior > 0.85 stays cleanly normalized in [0, 1]
    normed = score_calibrated_pool(
        ["a", "b"], [0.8, 0.2], pop_scores=[1.0, 0.0], prior_scores=[0.9, 0.1], has_seeds=False, w_prior=0.95
    )
    assert 0.0 <= normed["a"] <= 1.0 and 0.0 <= normed["b"] <= 1.0

    # cf_models.npz saves with dtype=str and loads with allow_pickle=False
    X = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    save_max_cf_models(
        tmp_path / "cf_models.npz",
        item_ids=["ws-ai", "ws-bio"],
        ease=fit_ease(X, 1.0),
        rp3beta=fit_rp3beta(X, 1.0, 0.4),
        ppmi=fit_ppmi(X, 1),
        cosine=fit_weighted_cosine(X, 1.0),
        confirmed_counts=np.array([2.0, 2.0]),
        total_counts=np.array([2.0, 2.0]),
        trending_raw=np.array([20.0, 20.0]),
        meta={"rp3_alpha": 1.0},
    )
    loaded = load_max_cf_artifacts(tmp_path)
    assert loaded is not None
    assert loaded.item_ids == ["ws-ai", "ws-bio"]
    assert loaded.meta["rp3_alpha"] == 1.0
