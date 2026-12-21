"""FastAPI application entrypoint loading catalog, FAISS, CF, cache & warmup at startup."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI

from src.api.routes import router
from src.config import IST, resolve_device, settings
from src.models.build_index import build_fallback_trending, load_catalog
from src.models.embedder import SentenceTransformerEmbedder
from src.models.retriever import SemanticRetriever
from src.ranking.pipeline import RecommendationService
from src.ranking.scorer import load_cf_artifacts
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
        else:
            catalog = load_catalog(settings.catalog_path)
            fallback = load_fallback_trending(resolved_artifacts / "fallback_trending.json")
            if not any(fallback.values()):
                fallback = build_fallback_trending(catalog, settings.interactions_path)

            cf_artifacts = load_cf_artifacts(resolved_artifacts)
            if cf_artifacts is None:
                logger.warning("CF artifacts not found in %s; running without CF.", resolved_artifacts)

            retriever: SemanticRetriever | None = None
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
