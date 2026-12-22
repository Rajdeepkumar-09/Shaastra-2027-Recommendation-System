"""Unit tests for Part A (Phase 2.3 fixes) and Phase 2.4 CF, priors, calibration & session labels."""

from __future__ import annotations

import json
import math
from datetime import datetime

import numpy as np
import pandas as pd

from src.config import IST
from src.models.bm25_retriever import BM25Retriever, rrf_fuse, scores_to_ranks, tokenize_technical
from src.models.build_cf import fit_ease, fit_ppmi, fit_rp3beta, fit_weighted_cosine
from src.models.embedder import l2_normalize
from src.models.priors import fit_demographic_priors, year_difficulty_match
from src.models.retriever import SemanticRetriever
from src.ranking.constraints import build_confirmed_intervals, evaluate_item
from src.ranking.pipeline import RecommendationService
from src.ranking.scorer import log1p_norm, score_calibrated_pool, zscore_sigmoid
from src.schemas.api import HomeRecommendRequest
from src.schemas.catalog import CatalogItem, Session
from src.schemas.common import Role, SessionMode, Vertical


class _TinyEmbedder:
    dimension = 3

    def __init__(self) -> None:
        self.query_calls: list[list[str]] = []

    def _vec(self, t: str) -> np.ndarray:
        low = t.lower()
        v = np.zeros(3, dtype=np.float32)
        if any(k in low for k in ("ai", "llm", "python", "computer science")):
            v[0] += 1.0
        if any(k in low for k in ("bio", "health", "microbial")):
            v[1] += 1.0
        if any(k in low for k in ("mpcem", "civil", "pcb", "robot")):
            v[2] += 1.0
        if float(np.linalg.norm(v)) == 0.0:
            v[:] = 1.0
        return l2_normalize(v)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts])

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        self.query_calls.append(list(texts))
        return self.encode(texts)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts)


def test_part_a_fixes_bm25_hyphens_zero_drop_role_map_and_pooling_order() -> None:
    # 1. Hyphen splitting in tokenize_technical
    toks = tokenize_technical("full-stack AI/ML")
    assert "full" in toks and "stack" in toks and "ai" in toks and "ml" in toks

    # 2. Zero-BM25 items excluded from bm25_ranks
    ranks = scores_to_ranks({"a": 5.0, "b": 0.0, "c": 0.0, "d": 2.0}, drop_zero=True)
    assert set(ranks.keys()) == {"a", "d"}
    assert ranks == {"a": 1, "d": 2}
    fused = rrf_fuse({"a": 2, "b": 1, "c": 3, "d": 4}, ranks, k=60)
    assert fused["a"] > fused["b"]  # 'b' gets zero BM25 contribution

    # 3. role="school_student" maps to SCHOOL in build_user_vector
    emb = _TinyEmbedder()
    items = [
        CatalogItem(item_id="ws-ai", vertical=Vertical.WORKSHOP, title="AI Workshop", category="AI"),
        CatalogItem(item_id="ws-bio", vertical=Vertical.WORKSHOP, title="Bio Lab", category="Bio"),
        CatalogItem(item_id="ws-mpcem", vertical=Vertical.WORKSHOP, title="MPCEM Concrete", category="Civil"),
    ]
    ret = SemanticRetriever.from_catalog(items, emb)
    ret.build_user_vector(
        embedder=emb,
        interests=["Robotics"],
        role="school_student",
        use_query_prefix=True,
        use_normalized_profile=True,
    )
    assert "School student" in emb.query_calls[-1][0]

    # 4. BM25 is NOT discarded when multi-interest LSE pooling is enabled
    bm25 = BM25Retriever.from_catalog(items)
    svc = RecommendationService(
        catalog=items,
        retriever=ret,
        embedder=emb,
        accuracy_profile="max",
        bm25_retriever=bm25,
        use_bm25=True,
        pooling_mode="lse",
        pooling_tau=0.2,
    )
    req = HomeRecommendRequest(
        user_id="u_test",
        role=Role.COLLEGE_STUDENT,
        registered_item_ids=["ws-ai"],
        interests=["MPCEM"],
    )
    cands, mode = svc._retrieve_ranked_for_vertical(
        Vertical.WORKSHOP,
        req,
        user_vec_cache=svc._compute_user_vec(req, []),
        seed_weights={"ws-ai": 10.0},
    )
    assert mode == "onboarding_chips"
    # ws-mpcem receives BM25 RRF boost (exact token match) over non-matching ws-bio
    score_map = {item.item_id: s for item, s in cands}
    assert score_map["ws-mpcem"] > score_map["ws-bio"]


def test_phase2_4_cf_models_properties() -> None:
    # Small bipartite matrix: item 0 is a super-popular hub, items 1 & 2 co-occur nichely
    X = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )

    B = fit_ease(X, reg_lambda=2.0)
    assert B.shape == (3, 3)
    assert np.allclose(np.diag(B), 0.0)
    # Niche pair (1, 2) should have positive weight
    assert B[1, 2] > 0.0 and B[2, 1] > 0.0

    # RP3beta hub damping: larger beta suppresses popular item 0 relative to niche item 2
    W_low_beta = fit_rp3beta(X, alpha=0.75, beta=0.0)
    W_high_beta = fit_rp3beta(X, alpha=0.75, beta=1.0)
    assert np.allclose(np.diag(W_high_beta), 0.0)
    assert (W_high_beta[1, 2] / (W_high_beta[1, 0] + 1e-9)) > (
        W_low_beta[1, 2] / (W_low_beta[1, 0] + 1e-9)
    )

    # PPMI non-negative, zero diagonal, min_count=2 filters singletons
    P = fit_ppmi(X, min_count=2)
    assert np.all(P >= 0.0)
    assert np.allclose(np.diag(P), 0.0)
    assert P[1, 2] > 0.0

    # Matrix cosine matches zero diagonal & symmetry
    C = fit_weighted_cosine(X, smoothing=1.0)
    assert np.allclose(np.diag(C), 0.0)
    assert np.allclose(C, C.T)


def test_smoothed_priors_zero_pii_and_year_difficulty() -> None:
    users_df = pd.DataFrame(
        [
            {"shaastra_id_hash": "secret_hash_1", "email_hash": "eh1", "specialization": "Biotech", "course": "B.Tech", "profession": "", "class": "COLLEGE", "yearOfGraduation": "2029", "schoolClass": ""},
            {"shaastra_id_hash": "secret_hash_2", "email_hash": "eh2", "specialization": "CS", "course": "B.Tech", "profession": "", "class": "COLLEGE", "yearOfGraduation": "2027", "schoolClass": ""},
        ]
    )
    inter_df = pd.DataFrame(
        [
            {"user_id": "secret_hash_1", "item_id": "ws-bio", "weight": 10.0, "is_confirmed_ownership": True, "source_table": "WorkshopPurchaseItem"},
            {"user_id": "secret_hash_2", "item_id": "ws-ai", "weight": 10.0, "is_confirmed_ownership": True, "source_table": "UnstopRegistration"},
        ]
    )
    priors = fit_demographic_priors(inter_df, users_df, ["ws-bio", "ws-ai"], smoothing_m=5.0)
    assert math.isclose(sum(priors.global_prior.values()), 1.0, rel_tol=1e-6)
    assert math.isclose(sum(priors.branch_prior["BIOTECH_BIO"].values()), 1.0, rel_tol=1e-6)
    assert priors.get_prior("ws-bio", "BIOTECH_BIO") > priors.get_prior("ws-ai", "BIOTECH_BIO")

    # Zero PII serialized
    blob = json.dumps(priors.to_dict())
    assert "secret_hash_1" not in blob
    assert "eh1" not in blob

    assert year_difficulty_match("school", "beginner") == 1.0
    assert year_difficulty_match("school", "advanced") == 0.0
    assert year_difficulty_match("pg_phd", "advanced") == 1.0


def test_score_calibration_eliminates_warm_item_penalty() -> None:
    assert zscore_sigmoid(np.array([1.0, 1.0, 1.0])).tolist() == [0.5, 0.5, 0.5]
    assert np.all(np.isfinite(zscore_sigmoid(np.array([0.0, float("nan"), 1.0]))))
    assert 0.0 < log1p_norm(1.0, 100.0) < log1p_norm(10.0, 100.0) < log1p_norm(100.0, 100.0) == 1.0

    # Warm item with strong semantic (0.65) and modest CF (0.08) vs cold item with 0 CF
    # Under zscore_sigmoid calibration, matching higher semantic + positive CF wins cleanly!
    scores = score_calibrated_pool(
        ["warm_strong", "warm_weak", "cold_avg"],
        semantic_scores=[0.65, 0.50, 0.58],
        cf_scores=[0.08, 0.01, 0.0],
        pop_scores=[0.6, 0.3, 0.1],
        has_seeds=True,
    )
    assert scores["warm_strong"] > scores["cold_avg"] > scores["warm_weak"]


def test_selected_session_labels_partial_batch_blocking() -> None:
    s_morning = Session(label="Morning Batch", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")
    s_afternoon = Session(label="Afternoon Batch", start_iso="2027-01-03T14:00:00+05:30", end_iso="2027-01-03T17:00:00+05:30")
    reg_ws = CatalogItem(
        item_id="ws-choose",
        vertical=Vertical.WORKSHOP,
        title="Choose-One Workshop",
        category="AI",
        session_mode=SessionMode.CHOOSE_ONE,
        sessions=[s_morning, s_afternoon],
    )
    cand_afternoon = CatalogItem(
        item_id="ws-pm",
        vertical=Vertical.WORKSHOP,
        title="Afternoon Only",
        category="AI",
        session_mode=SessionMode.ALL_REQUIRED,
        sessions=[s_afternoon],
    )
    cat_by_id = {"ws-choose": reg_ws, "ws-pm": cand_afternoon}
    now = datetime(2026, 12, 19, 22, 0, tzinfo=IST)

    # Without selected_session_labels: BOTH batches blocked -> rejected (0% conflict guarantee)
    iv_conservative = build_confirmed_intervals(["ws-choose"], cat_by_id)
    assert not evaluate_item(
        cand_afternoon,
        role=Role.COLLEGE_STUDENT,
        registered_item_ids={"ws-choose"},
        cart_or_pending_ids=set(),
        confirmed_intervals=iv_conservative,
        catalog_by_id=cat_by_id,
        now=now,
    ).allowed

    # With selected_session_labels={"ws-choose": "Morning Batch"}: afternoon is FREE!
    iv_known = build_confirmed_intervals(["ws-choose"], cat_by_id, {"ws-choose": "Morning Batch"})
    assert evaluate_item(
        cand_afternoon,
        role=Role.COLLEGE_STUDENT,
        registered_item_ids={"ws-choose"},
        cart_or_pending_ids=set(),
        confirmed_intervals=iv_known,
        catalog_by_id=cat_by_id,
        now=now,
    ).allowed
