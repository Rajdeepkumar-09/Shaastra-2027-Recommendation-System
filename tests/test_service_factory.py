"""Unit tests for the shared `src/service_factory.py` helper."""

from __future__ import annotations

import numpy as np

from src.schemas.api import HomeRecommendRequest
from src.schemas.common import Role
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
