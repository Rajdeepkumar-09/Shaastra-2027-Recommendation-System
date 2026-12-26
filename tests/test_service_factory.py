"""Unit tests for the shared `src/service_factory.py` helper and `max` default serving."""

from __future__ import annotations

import asyncio

import numpy as np
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.routes import _acquire_timeout_for, _run_bounded
from src.models.retriever import SemanticRetriever
from src.ranking.pipeline import RecommendationService
from src.ranking.scorer import MaxCFArtifacts
from src.schemas.api import HomeRecommendRequest
from src.schemas.catalog import CatalogItem, Session
from src.schemas.common import Role, Vertical, WorkshopDomain
from src.service_factory import build_recommendation_service


class _DummyEmbedder:
    """Zero-network deterministic embedder for unit tests."""

    def __init__(self, dim: int = 384, **_: object) -> None:
        self._dim = dim

    def _vec(self, n: int) -> np.ndarray:
        out = np.zeros((n, self._dim), dtype=np.float32)
        out[:, 0] = 1.0
        return out

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._vec(len(texts))

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._vec(len(texts))


def test_build_service_fast_profile_no_network(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.service_factory.SentenceTransformerEmbedder",
        lambda **kwargs: _DummyEmbedder(dim=384, **kwargs),
    )

    svc = build_recommendation_service(profile="fast")
    assert svc.accuracy_profile == "fast"
    assert svc.use_cross_encoder is False
    assert svc.cross_encoder is None
    assert svc.use_ltr is False

    resp = svc.recommend_home(
        HomeRecommendRequest(
            user_id="factory_test_fast",
            role=Role.COLLEGE_STUDENT,
            specialization="Biotechnology",
            interests=["Biotech"],
            top_k_per_rail=3,
        )
    )
    assert resp.user_id == "factory_test_fast"
    assert resp.rails.workshops or resp.rails.events or resp.rails.ioh_labs


def test_build_service_max_ce_ensure_loaded_failure_falls_back_to_ltr(monkeypatch) -> None:
    import src.models.reranker_ce as reranker_ce

    monkeypatch.setattr(
        "src.service_factory.SentenceTransformerEmbedder",
        lambda **kwargs: _DummyEmbedder(dim=1024, **kwargs),
    )

    class _FailingLoadCE:
        def __init__(self, **_: object) -> None:
            pass

        def _ensure_loaded(self) -> object:
            raise RuntimeError("simulated CE load failure")

    monkeypatch.setattr(reranker_ce, "CrossEncoderReranker", _FailingLoadCE)

    svc = build_recommendation_service(profile="max")
    assert svc.accuracy_profile == "max"
    assert svc.cross_encoder is None
    assert svc.use_cross_encoder is False
    if svc.ltr_bundle is not None and (
        svc.ltr_bundle.warm is not None or svc.ltr_bundle.zeroclick is not None
    ):
        assert svc.use_ltr is True


def test_build_service_max_ce_predict_failure_falls_back_to_ltr(monkeypatch) -> None:
    import src.models.reranker_ce as reranker_ce

    monkeypatch.setattr(
        "src.service_factory.SentenceTransformerEmbedder",
        lambda **kwargs: _DummyEmbedder(dim=1024, **kwargs),
    )

    class _FailingPredictModel:
        def predict(self, *_: object, **__: object) -> list[float]:
            raise RuntimeError("simulated CUDA warmup OOM")

    class _FailingPredictCE:
        def __init__(self, **_: object) -> None:
            pass

        def _ensure_loaded(self) -> object:
            return _FailingPredictModel()

    monkeypatch.setattr(reranker_ce, "CrossEncoderReranker", _FailingPredictCE)

    svc = build_recommendation_service(profile="max")
    assert svc.accuracy_profile == "max"
    assert svc.cross_encoder is None
    assert svc.use_cross_encoder is False
    if svc.ltr_bundle is not None and (
        svc.ltr_bundle.warm is not None or svc.ltr_bundle.zeroclick is not None
    ):
        assert svc.use_ltr is True


def test_build_service_defaults_to_max_and_respects_use_cross_encoder_toggle(monkeypatch) -> None:
    import src.models.reranker_ce as reranker_ce
    from src.config import settings

    monkeypatch.setattr(
        "src.service_factory.SentenceTransformerEmbedder",
        lambda **kwargs: _DummyEmbedder(dim=1024, **kwargs),
    )

    def _must_not_instantiate(**_: object) -> object:
        raise AssertionError("CrossEncoderReranker should not be instantiated when disabled")

    monkeypatch.setattr(reranker_ce, "CrossEncoderReranker", _must_not_instantiate)

    # Explicit override: use_cross_encoder=False
    svc_override = build_recommendation_service(use_cross_encoder=False)
    assert svc_override.accuracy_profile == "max"
    assert svc_override.cross_encoder is None
    assert svc_override.use_cross_encoder is False
    if svc_override.ltr_bundle is not None and (
        svc_override.ltr_bundle.warm is not None or svc_override.ltr_bundle.zeroclick is not None
    ):
        assert svc_override.use_ltr is True

    # Config toggle: settings.max_use_cross_encoder=False
    monkeypatch.setattr(settings, "max_use_cross_encoder", False)
    svc_cfg = build_recommendation_service()
    assert svc_cfg.accuracy_profile == "max"
    assert svc_cfg.cross_encoder is None
    assert svc_cfg.use_cross_encoder is False
    if svc_cfg.ltr_bundle is not None and (
        svc_cfg.ltr_bundle.warm is not None or svc_cfg.ltr_bundle.zeroclick is not None
    ):
        assert svc_cfg.use_ltr is True


def test_cf_loaded_with_max_cf_only_reports_hybrid_and_health() -> None:
    cat = [
        CatalogItem(
            item_id="ws-ai",
            vertical=Vertical.WORKSHOP,
            title="AI Voice",
            category=WorkshopDomain.ARTIFICIAL_INTELLIGENCE.value,
            sessions=[
                Session(
                    label="S",
                    start_iso="2027-01-03T09:00:00+05:30",
                    end_iso="2027-01-03T12:00:00+05:30",
                )
            ],
        )
    ]
    max_cf = MaxCFArtifacts(
        item_ids=["ws-ai"],
        item_to_pos={"ws-ai": 0},
        matrices={"rp3beta": np.zeros((1, 1), dtype=np.float64)},
        confirmed_counts=np.array([5.0], dtype=np.float64),
        total_counts=np.array([5.0], dtype=np.float64),
        trending_raw=np.array([5.0], dtype=np.float64),
        meta={},
    )
    emb = _DummyEmbedder(dim=16)
    retriever = SemanticRetriever.from_catalog(cat, emb)
    svc = RecommendationService(
        catalog=cat,
        retriever=retriever,
        embedder=emb,
        cf_artifacts=None,
        max_cf_artifacts=max_cf,
        accuracy_profile="max",
    )
    assert svc.cf_loaded is True

    resp = svc.recommend_home(
        HomeRecommendRequest(
            user_id="max_cf_user",
            role=Role.COLLEGE_STUDENT,
            interests=["AI"],
            top_k_per_rail=3,
        )
    )
    assert resp.strategy == "hybrid_v1"

    app = create_app(service=svc)
    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["cf_loaded"] is True


def test_run_bounded_and_routes_use_relaxed_acquire_timeout_for_max() -> None:
    cat = [
        CatalogItem(
            item_id="ws-ai",
            vertical=Vertical.WORKSHOP,
            title="AI Voice",
            category=WorkshopDomain.ARTIFICIAL_INTELLIGENCE.value,
            sessions=[
                Session(
                    label="S",
                    start_iso="2027-01-03T09:00:00+05:30",
                    end_iso="2027-01-03T12:00:00+05:30",
                )
            ],
        )
    ]
    emb = _DummyEmbedder(dim=16)
    retriever = SemanticRetriever.from_catalog(cat, emb)
    fast_svc = RecommendationService(
        catalog=cat,
        retriever=retriever,
        embedder=emb,
        accuracy_profile="fast",
        retrieval_timeout_seconds=0.15,
    )
    max_svc = RecommendationService(
        catalog=cat,
        retriever=retriever,
        embedder=emb,
        accuracy_profile="max",
        retrieval_timeout_seconds=2.0,
    )
    assert _acquire_timeout_for(fast_svc, 0.15) == 0.03
    assert _acquire_timeout_for(max_svc, 2.0) == 1.0
    assert _acquire_timeout_for(max_svc, 0.8) == 0.4

    async def _exercise_semaphore() -> tuple[str, str]:
        sem_fast = asyncio.Semaphore(0)

        async def _release_soon(s: asyncio.Semaphore) -> None:
            await asyncio.sleep(0.10)
            s.release()

        t_fast = asyncio.create_task(_release_soon(sem_fast))
        try:
            await _run_bounded(
                sem_fast,
                lambda: "ok",
                timeout_s=0.5,
                acquire_timeout_s=_acquire_timeout_for(fast_svc, 0.15),
            )
            fast_outcome = "ok"
        except asyncio.TimeoutError:
            fast_outcome = "timeout"
        await t_fast

        sem_max = asyncio.Semaphore(0)
        t_max = asyncio.create_task(_release_soon(sem_max))
        max_outcome = await _run_bounded(
            sem_max,
            lambda: "ok",
            timeout_s=2.0,
            acquire_timeout_s=_acquire_timeout_for(max_svc, 2.0),
        )
        await t_max
        return fast_outcome, max_outcome

    fast_out, max_out = asyncio.run(_exercise_semaphore())
    assert fast_out == "timeout"
    assert max_out == "ok"

    # Also verify /recommend/home passes the relaxed acquire_timeout_s on max profile
    captured: list[float] = []
    import src.api.routes as routes_mod

    orig_run_bounded = routes_mod._run_bounded

    async def _spy_run_bounded(sem, fn, *args, timeout_s, acquire_timeout_s=0.03, **kwargs):
        captured.append(acquire_timeout_s)
        return await orig_run_bounded(
            sem, fn, *args, timeout_s=timeout_s, acquire_timeout_s=acquire_timeout_s, **kwargs
        )

    routes_mod._run_bounded = _spy_run_bounded
    try:
        app = create_app(service=max_svc)
        with TestClient(app) as client:
            r = client.post(
                "/api/v1/recommend/home",
                json={"user_id": "spy_u", "role": "college_student", "registered_item_ids": ["nonexistent"]},
            )
            assert r.status_code == 200
            r_sim = client.get("/api/v1/recommend/similar/ws-ai")
            assert r_sim.status_code == 200
            r_itin = client.post(
                "/api/v1/recommend/itinerary",
                json={
                    "user_id": "spy_u",
                    "role": "college_student",
                    "registered_item_ids": ["nonexistent"],
                    "active_day": "2027-01-03",
                },
            )
            assert r_itin.status_code == 200
    finally:
        routes_mod._run_bounded = orig_run_bounded

    assert captured == [1.0, 1.0, 1.0]
