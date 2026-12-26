"""FastAPI application entrypoint delegating service construction to `src/service_factory.py`."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI

from src.api.routes import router
from src.config import IST, settings
from src.ranking.pipeline import RecommendationService
from src.service_factory import build_recommendation_service
from src.services.cache import build_cache_backend
from src.services.telemetry import TelemetryLogger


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
            app.state.recsys_service = build_recommendation_service(
                profile=settings.accuracy_profile,
                artifacts_dir=resolved_artifacts,
                cache=cache,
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
