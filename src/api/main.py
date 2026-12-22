"""FastAPI application entrypoint loading catalog, FAISS, CF, cache & warmup at startup.

Honors `ACCURACY_PROFILE=fast|max`:
  - `fast` (default): Part 1 artifacts, sub-50ms p95, `settings.retrieval_timeout_ms` (150ms).
  - `max`: `data/artifacts/max/` artifacts (`bge-large-en-v1.5`, BM25, RP3beta CF,
    zero-PII demographic priors, cross-encoder, and pure-JSON `ltr_weights.json`)
    with relaxed timeout budget `max(settings.retrieval_timeout_ms, 2000)` ms.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI

from src.api.routes import router
from src.config import IST, MMR_LAMBDA, resolve_device, settings
from src.models.build_index import build_fallback_trending, load_catalog
from src.models.embedder import SentenceTransformerEmbedder
from src.models.retriever import SemanticRetriever
from src.ranking.pipeline import RecommendationService
from src.ranking.scorer import load_cf_artifacts, load_max_cf_artifacts
from src.services.cache import build_cache_backend, load_fallback_trending
from src.services.telemetry import TelemetryLogger

logger = logging.getLogger(__name__)


def create_app(
    *,
    service: RecommendationService | None = None,
    telemetry: TelemetryLogger | None = None,
    artifacts_dir: Path | None = None,
) -> FastAPI:
    """Create a FastAPI app. Inject `service` in tests to skip loading heavy models."""
    resolved_artifacts = artifacts_dir if artifacts_dir is not None else settings.artifacts_dir

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cache = build_cache_backend(settings.cache_backend, settings.redis_url)
        app.state.cache = cache
        app.state.cache_backend = cache.backend_name
        app.state.compute_semaphore = asyncio.Semaphore(settings.max_concurrent_compute)
        app.state.telemetry = telemetry or TelemetryLogger(log_path=settings.telemetry_log_path)
        app.state.last_refresh_iso = datetime.now(IST).isoformat()

        if service is not None:
            if service.cache is None:
                service.cache = cache
            app.state.recsys_service = service
        elif settings.accuracy_profile == "max":
            max_dir = (
                resolved_artifacts / "max"
                if (resolved_artifacts / "max").exists()
                else resolved_artifacts
            )
            catalog = load_catalog(settings.catalog_path)
            fallback = load_fallback_trending(max_dir / "fallback_trending.json")
            if not any(fallback.values()):
                fallback = build_fallback_trending(catalog, settings.interactions_path)

            cf_artifacts = load_cf_artifacts(resolved_artifacts)
            max_cf = load_max_cf_artifacts(max_dir)
            retriever: SemanticRetriever | None = None
            embedder = None
            bm25 = None
            priors = None
            enriched_by_id = None
            cross_encoder = None
            ltr_bundle = None

            try:
                from src.etl.enrich_catalog import load_enriched_catalog

                enriched_by_id = load_enriched_catalog(Path("data/processed/catalog_enriched.json"))
            except Exception:
                logger.exception("Failed to load catalog_enriched.json for max profile.")

            try:
                retriever = SemanticRetriever.load(catalog, max_dir)
            except Exception:
                logger.exception("Failed to load max FAISS artifacts from %s", max_dir)

            try:
                from src.models.bm25_retriever import BM25Retriever

                if (max_dir / "bm25_index.pkl").exists():
                    bm25 = BM25Retriever.load(max_dir / "bm25_index.pkl")
            except Exception:
                logger.exception("Failed to load BM25 index from %s", max_dir)

            try:
                from src.models.priors import DemographicPriors

                if (max_dir / "demographic_priors.json").exists():
                    priors = DemographicPriors.load(max_dir / "demographic_priors.json")
            except Exception:
                logger.exception("Failed to load demographic priors from %s", max_dir)

            try:
                from src.models.train_ranker import LTRBundle

                ltr_bundle = LTRBundle.load(max_dir / "ltr_weights.json")
            except Exception:
                logger.exception("Failed to load LTR weights from %s", max_dir)

            model_name = settings.embedding_model
            meta_path = max_dir / "model_meta.json"
            if meta_path.exists():
                try:
                    model_name = json.loads(meta_path.read_text(encoding="utf-8")).get("model_name", model_name)
                except Exception:
                    pass

            try:
                embedder = SentenceTransformerEmbedder(
                    model_name=model_name,
                    device=resolve_device(),
                    use_fp16_on_cuda=True,
                    batch_size=16,
                )
                embedder.encode_queries(["warmup"])
            except Exception:
                logger.exception("Failed to initialize max embedder %s", model_name)
                embedder = None

            try:
                from src.models.reranker_ce import DEFAULT_CE_CACHE_PATH, CrossEncoderReranker

                ce_model = "BAAI/bge-reranker-large"
                if ltr_bundle and ltr_bundle.cross_vertical.get("ce_model"):
                    ce_model = str(ltr_bundle.cross_vertical["ce_model"])
                cross_encoder = CrossEncoderReranker(
                    model_name=ce_model,
                    device=resolve_device(),
                    batch_size=16,
                    cache_path=DEFAULT_CE_CACHE_PATH,
                    use_fp16_on_cuda=True,
                )
                # Warm up CE weights + CUDA kernels so first live request doesn't hit 2.0s timeout
                ce_model_obj = cross_encoder._ensure_loaded()
                ce_model_obj.predict(
                    [("warmup query", "warmup doc")],
                    batch_size=1,
                    show_progress_bar=False,
                )
            except Exception:
                logger.exception("Failed to initialize cross-encoder for max profile.")

            timeout_s = max(settings.retrieval_timeout_ms, 2000) / 1000.0
            mmr_lam = ltr_bundle.mmr_lambda if ltr_bundle is not None else MMR_LAMBDA
            app.state.recsys_service = RecommendationService(
                catalog=catalog,
                retriever=retriever,
                embedder=embedder,
                fallback_trending=fallback,
                cf_artifacts=cf_artifacts,
                cache=cache,
                lambda_mmr=mmr_lam,
                retrieval_timeout_seconds=timeout_s,
                accuracy_profile="max",
                bm25_retriever=bm25,
                use_bm25=(bm25 is not None),
                pooling_mode="lse",
                pooling_tau=0.2,
                max_cf_artifacts=max_cf,
                demographic_priors=priors,
                cf_model_name="rp3beta",
                use_calibration=True,
                w_prior=0.25,
                cross_encoder=cross_encoder,
                enriched_by_id=enriched_by_id,
                use_cross_encoder=(cross_encoder is not None),
                ce_mode="blend",
                w_ce=0.20,
                ltr_bundle=ltr_bundle,
                use_ltr=(
                    ltr_bundle is not None
                    and (ltr_bundle.warm is not None or ltr_bundle.zeroclick is not None)
                ),
            )
        else:
            catalog = load_catalog(settings.catalog_path)
            fallback = load_fallback_trending(resolved_artifacts / "fallback_trending.json")
            if not any(fallback.values()):
                fallback = build_fallback_trending(catalog, settings.interactions_path)

            cf_artifacts = load_cf_artifacts(resolved_artifacts)
            if cf_artifacts is None:
                logger.warning("CF artifacts not found in %s; running without CF.", resolved_artifacts)

            retriever = None
            embedder = None

            # Separate try/except blocks so FAISS remains alive for /similar if embedder fails
            try:
                retriever = SemanticRetriever.load(catalog, resolved_artifacts)
            except Exception:
                logger.exception("Failed to load FAISS artifacts from %s", resolved_artifacts)
                retriever = None

            try:
                embedder = SentenceTransformerEmbedder(
                    model_name=settings.embedding_model,
                    device=resolve_device(),
                    use_fp16_on_cuda=False,
                )
                # Warm up CUDA/CPU kernels so first live request doesn't trip timeout
                embedder.encode(["warmup"])
            except Exception:
                logger.exception(
                    "Failed to initialize embedding model %s; semantic query encoding disabled.",
                    settings.embedding_model,
                )
                embedder = None

            app.state.recsys_service = RecommendationService(
                catalog=catalog,
                retriever=retriever,
                embedder=embedder,
                fallback_trending=fallback,
                cf_artifacts=cf_artifacts,
                cache=cache,
                retrieval_timeout_seconds=settings.retrieval_timeout_ms / 1000.0,
            )

        try:
            yield
        finally:
            cache.close()

    app = FastAPI(
        title="Shaastra 2027 Recommendation System",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
