"""Unit tests for Phase 2.3 retrieval upgrades: prefixes, BM25, RRF, multi-interest & isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.etl.taxonomy import CanonicalBranch, DifficultyLevel, EnrichedCatalogEntry
from src.models.bm25_retriever import BM25Retriever, rrf_fuse, scores_to_ranks, tokenize_technical
from src.models.embedder import get_model_prefixes, l2_normalize
from src.models.retriever import SemanticRetriever
from src.ranking.pipeline import RecommendationService
from src.schemas.api import HomeRecommendRequest
from src.schemas.catalog import CatalogItem, IOHMetadata
from src.schemas.common import Role, Vertical


class _RecordingEmbedder:
    dimension = 3

    def __init__(self) -> None:
        self.encode_calls: list[list[str]] = []
        self.query_calls: list[list[str]] = []
        self.passage_calls: list[list[str]] = []

    def _vec(self, text: str) -> np.ndarray:
        low = text.lower()
        v = np.zeros(3, dtype=np.float32)
        if any(k in low for k in ("ai", "llm", "voice", "computer science")):
            v[0] += 1.0
        if any(k in low for k in ("bio", "health", "microbial")):
            v[1] += 1.0
        if any(k in low for k in ("pcb", "robotics", "mpcem", "civil")):
            v[2] += 1.0
        if float(np.linalg.norm(v)) == 0.0:
            v[:] = 1.0
        return l2_normalize(v)

    def encode(self, texts: list[str]) -> np.ndarray:
        self.encode_calls.append(list(texts))
        return np.vstack([self._vec(t) for t in texts])

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        self.query_calls.append(list(texts))
        return np.vstack([self._vec(t) for t in texts])

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        self.passage_calls.append(list(texts))
        return np.vstack([self._vec(t) for t in texts])


def test_model_prefix_registry() -> None:
    assert get_model_prefixes("BAAI/bge-large-en-v1.5")[0].startswith("Represent this sentence")
    assert get_model_prefixes("BAAI/bge-large-en-v1.5")[1] == ""
    assert get_model_prefixes("intfloat/e5-large-v2") == ("query: ", "passage: ")
    assert get_model_prefixes("BAAI/bge-m3") == ("", "")
    assert get_model_prefixes("unknown-model") == ("", "")


def test_bm25_preserves_acronyms_raw_title_and_rrf(tmp_path: Path) -> None:
    toks = tokenize_technical("C++ AI/ML 3D PCB ROS2 EEG MRI IoT EV FPGA CFD UAV MPCEM")
    for expected in ("c++", "ai/ml", "ai", "ml", "3d", "pcb", "ros2", "eeg", "mri", "iot", "ev", "fpga", "cfd", "uav", "mpcem"):
        assert expected in toks

    items = [
        CatalogItem(
            item_id="ioh-mpcem",
            vertical=Vertical.IOH,
            title="Mechanical Performance of Civil Engineering Materials (MPCEM) Lab",
            category="Civil",
            description="Concrete and structural material testing.",
            ioh_metadata=IOHMetadata(department="Civil"),
        ),
        CatalogItem(
            item_id="ws-ai",
            vertical=Vertical.WORKSHOP,
            title="AI/ML & C++ Systems",
            category="AI",
            description="Deep learning and embedded C++ optimization.",
        ),
        CatalogItem(
            item_id="ws-bio",
            vertical=Vertical.WORKSHOP,
            title="Microbial Biomimicry",
            category="Biotech",
            description="Wet lab assays for biotech students.",
        ),
    ]
    # Simulate an LLM clean_title that drops the acronym "MPCEM" -> raw CatalogItem.title MUST still be indexed!
    enriched = {
        "ioh-mpcem": EnrichedCatalogEntry(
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
    }
    bm25 = BM25Retriever.from_catalog(items, enriched_by_id=enriched)
    scores = bm25.score_query("MPCEM concrete")
    assert scores["ioh-mpcem"] > scores["ws-ai"]
    assert scores["ioh-mpcem"] > scores["ws-bio"]

    # Round-trip persistence
    idx_path = tmp_path / "bm25_index.pkl"
    bm25.save(idx_path)
    reloaded = BM25Retriever.load(idx_path)
    assert reloaded.score_query("c++ ai/ml")["ws-ai"] > reloaded.score_query("c++ ai/ml")["ws-bio"]

    # RRF fusion rewards items ranked high in both lists
    fused = rrf_fuse(
        scores_to_ranks({"a": 0.9, "b": 0.8, "c": 0.1}),
        scores_to_ranks({"b": 10.0, "c": 5.0, "a": 1.0}),
        k=60,
    )
    assert fused["b"] > fused["a"] > fused["c"]


def test_multi_interest_pooling_prevents_mean_dilution() -> None:
    emb = _RecordingEmbedder()
    items = [
        CatalogItem(item_id="seed-ai", vertical=Vertical.WORKSHOP, title="AI Workshop", category="AI"),
        CatalogItem(item_id="seed-bio", vertical=Vertical.WORKSHOP, title="Bio Workshop", category="Bio"),
        CatalogItem(item_id="cand-ai", vertical=Vertical.WORKSHOP, title="LLM Voice Agents", category="AI"),
        CatalogItem(item_id="cand-pcb", vertical=Vertical.WORKSHOP, title="PCB Robotics", category="Robotics"),
    ]
    retriever = SemanticRetriever.from_catalog(items, emb)
    res = retriever.score_candidates_multi_interest(
        {"seed-ai": 10.0, "seed-bio": 10.0},
        ["cand-ai", "cand-pcb"],
        tau=0.1,
    )
    # Multi-topic user (AI + Bio): cand-ai matches seed-ai perfectly (sim_max=1.0), beating mean dilution
    assert res["cand-ai"]["sim_max"] > res["cand-ai"]["sim_lse"] > res["cand-ai"]["sim_mean"]
    assert res["cand-ai"]["sim_max"] > 0.99
    assert res["cand-pcb"]["sim_max"] < 0.1


def test_profile_fast_vs_max_isolation() -> None:
    items = [
        CatalogItem(item_id="ws-ai", vertical=Vertical.WORKSHOP, title="AI Voice Agents", category="AI"),
        CatalogItem(item_id="ws-bio", vertical=Vertical.WORKSHOP, title="Bio Health AI", category="Bio"),
        CatalogItem(item_id="ws-pcb", vertical=Vertical.WORKSHOP, title="PCB Robotics", category="ECE"),
    ]

    emb_fast = _RecordingEmbedder()
    ret_fast = SemanticRetriever.from_catalog(items, emb_fast, use_passage_prefix=False)
    assert emb_fast.passage_calls == []
    assert len(emb_fast.encode_calls) == 1

    svc_fast = RecommendationService(
        catalog=items,
        retriever=ret_fast,
        embedder=emb_fast,
        accuracy_profile="fast",
        use_bm25=False,
        pooling_mode="mean",
    )
    req = HomeRecommendRequest(
        user_id="u1",
        role=Role.COLLEGE_STUDENT,
        specialization="CS",
        course="btech",
    )
    resp_fast = svc_fast.recommend_home(req)
    assert resp_fast.strategy in {"semantic_v1", "hybrid_v1", "zero_click_profile"}
    assert emb_fast.query_calls == []  # fast NEVER calls encode_queries

    emb_max = _RecordingEmbedder()
    ret_max = SemanticRetriever.from_catalog(items, emb_max, use_passage_prefix=True)
    assert len(emb_max.passage_calls) == 1
    bm25 = BM25Retriever.from_catalog(items)

    svc_max = RecommendationService(
        catalog=items,
        retriever=ret_max,
        embedder=emb_max,
        accuracy_profile="max",
        bm25_retriever=bm25,
        use_bm25=True,
        pooling_mode="lse",
        pooling_tau=0.1,
    )
    resp_max = svc_max.recommend_home(req)
    assert resp_max.strategy in {"semantic_v1", "hybrid_v1", "zero_click_profile"}
    assert len(emb_max.query_calls) == 1
    # Normalized profile query text should expand "CS" / "btech" -> "Computer Science & AI" / "B.Tech"
    assert "B.Tech" in emb_max.query_calls[0][0]
    assert "CSE_AI" in emb_max.query_calls[0][0]
