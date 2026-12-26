"""FastAPI route definitions with semaphore load-shedding, caching & sticky A/B routing."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import TypeVar

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request, status

from src.config import settings
from src.schemas.api import (
    EventLogResponse,
    HealthResponse,
    HomeRecommendRequest,
    HomeRecommendResponse,
    ItineraryRecommendRequest,
    RecommendedItem,
)
from src.schemas.events import TelemetryEvent
from src.services.cache import (
    assign_ab_variant,
    make_home_cache_key,
    make_itinerary_cache_key,
    make_similar_cache_key,
)

logger = logging.getLogger(__name__)
RESPONSE_CACHE_TTL_SECONDS = 300.0  # 5 min for anonymous / onboarding / similar / itinerary
SEMAPHORE_ACQUIRE_TIMEOUT_SECONDS = 0.03

T = TypeVar("T")

router = APIRouter(prefix="/api/v1", tags=["recommendations"])


def _is_unpersonalized_request(payload: HomeRecommendRequest) -> bool:
    return not (
        payload.registered_item_ids
        or payload.cart_item_ids
        or payload.pending_workshop_ids
        or payload.viewed_item_ids
        or payload.bookmarked_item_ids
        or payload.pending_passport_type is not None
    )


async def _cache_get(cache, key: str):
    if getattr(cache, "backend_name", "memory") == "redis":
        return await asyncio.to_thread(cache.get, key)
    return cache.get(key)


async def _cache_set(cache, key: str, value, *, ttl_seconds: float) -> None:
    if getattr(cache, "backend_name", "memory") == "redis":
        await asyncio.to_thread(cache.set, key, value, ttl_seconds=ttl_seconds)
        return
    cache.set(key, value, ttl_seconds=ttl_seconds)


def _acquire_timeout_for(service, timeout_s: float) -> float:
    if getattr(service, "accuracy_profile", "fast") == "max":
        return min(1.0, timeout_s * 0.5)
    return SEMAPHORE_ACQUIRE_TIMEOUT_SECONDS


async def _run_bounded(
    sem: asyncio.Semaphore,
    fn: Callable[..., T],
    *args,
    timeout_s: float,
    acquire_timeout_s: float = SEMAPHORE_ACQUIRE_TIMEOUT_SECONDS,
    **kwargs,
) -> T:
    """Acquire semaphore before dispatching to threadpool; shed load if saturated."""
    await asyncio.wait_for(sem.acquire(), timeout=acquire_timeout_s)
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(fn, *args, **kwargs),
            timeout=timeout_s,
        )
    finally:
        sem.release()


@router.post("/recommend/home", response_model=HomeRecommendResponse)
async def recommend_home(payload: HomeRecommendRequest, request: Request) -> HomeRecommendResponse:
    service = request.app.state.recsys_service
    cache = request.app.state.cache
    sem = request.app.state.compute_semaphore
    timeout_s = float(
        getattr(service, "retrieval_timeout_seconds", settings.retrieval_timeout_ms / 1000.0)
    )

    variant = assign_ab_variant(
        payload.user_id,
        enabled=settings.ab_test_enabled,
        salt=settings.ab_test_salt,
    )
    force_baseline = variant == "baseline_trending"

    cache_key: str | None = None
    if _is_unpersonalized_request(payload):
        cache_key = make_home_cache_key(payload.model_dump(mode="json"), variant)
        cached = await _cache_get(cache, cache_key)
        if isinstance(cached, dict):
            resp = HomeRecommendResponse.model_validate(cached)
            return resp.model_copy(update={"user_id": payload.user_id})

    try:
        resp = await _run_bounded(
            sem,
            service.recommend_home,
            payload,
            timeout_s=timeout_s,
            acquire_timeout_s=_acquire_timeout_for(service, timeout_s),
            force_baseline=force_baseline,
        )
    except asyncio.TimeoutError:
        logger.warning("recommend_home shed or timed out; serving static fallback.")
        resp = service.build_fallback_home_response(payload, strategy="fallback_timeout")
    except Exception:
        logger.exception("recommend_home failed; serving static fallback.")
        resp = service.build_fallback_home_response(payload, strategy="fallback_error")

    # Cache normal + fallback_trending anonymous responses; never cache timeout/error responses
    if cache_key is not None and resp.strategy not in {"fallback_timeout", "fallback_error"}:
        await _cache_set(
            cache,
            cache_key,
            resp.model_dump(mode="json"),
            ttl_seconds=RESPONSE_CACHE_TTL_SECONDS,
        )
    return resp


@router.get("/recommend/similar/{item_id}", response_model=list[RecommendedItem])
async def recommend_similar(
    item_id: str,
    request: Request,
    user_id: str | None = Query(default=None),
    role: str = Query(default="general_public"),
    registered_item_ids: str | None = Query(default=None),
    passport_tier_rank: int = Query(default=0, ge=0, le=4),
) -> list[RecommendedItem]:
    _ = user_id
    service = request.app.state.recsys_service
    cache = request.app.state.cache
    sem = request.app.state.compute_semaphore
    timeout_s = float(
        getattr(service, "retrieval_timeout_seconds", settings.retrieval_timeout_ms / 1000.0)
    )
    reg_list = (
        [s.strip() for s in registered_item_ids.split(",") if s.strip()]
        if registered_item_ids
        else []
    )

    if item_id not in service.catalog_by_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Item not found in unified catalog: {item_id}",
        )

    cache_key: str | None = None
    if not reg_list:
        cache_key = make_similar_cache_key(item_id, role, reg_list, passport_tier_rank)
        cached = await _cache_get(cache, cache_key)
        if isinstance(cached, list):
            return [RecommendedItem.model_validate(row) for row in cached]

    try:
        items = await _run_bounded(
            sem,
            service.recommend_similar,
            item_id,
            timeout_s=timeout_s,
            acquire_timeout_s=_acquire_timeout_for(service, timeout_s),
            role=role,
            registered_item_ids=reg_list,
            passport_tier_rank=passport_tier_rank,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Item not found in unified catalog: {item_id}",
        ) from exc
    except asyncio.TimeoutError:
        logger.warning("recommend_similar shed or timed out; returning empty list.")
        return []
    except Exception:
        logger.exception("recommend_similar failed for item_id=%s", item_id)
        return []

    if cache_key is not None:
        await _cache_set(
            cache,
            cache_key,
            [i.model_dump(mode="json") for i in items],
            ttl_seconds=RESPONSE_CACHE_TTL_SECONDS,
        )
    return items


@router.post("/recommend/itinerary", response_model=list[RecommendedItem])
async def recommend_itinerary(
    payload: ItineraryRecommendRequest,
    request: Request,
) -> list[RecommendedItem]:
    service = request.app.state.recsys_service
    cache = request.app.state.cache
    sem = request.app.state.compute_semaphore
    timeout_s = float(
        getattr(service, "retrieval_timeout_seconds", settings.retrieval_timeout_ms / 1000.0)
    )

    cache_key: str | None = None
    if _is_unpersonalized_request(payload):
        cache_key = make_itinerary_cache_key(payload.model_dump(mode="json"))
        cached = await _cache_get(cache, cache_key)
        if isinstance(cached, list):
            return [RecommendedItem.model_validate(row) for row in cached]

    try:
        items = await _run_bounded(
            sem,
            service.recommend_itinerary,
            payload,
            timeout_s=timeout_s,
            acquire_timeout_s=_acquire_timeout_for(service, timeout_s),
        )
    except asyncio.TimeoutError:
        logger.warning("recommend_itinerary shed or timed out; returning empty list.")
        return []
    except Exception:
        logger.exception("recommend_itinerary failed.")
        return []

    if cache_key is not None:
        await _cache_set(
            cache,
            cache_key,
            [i.model_dump(mode="json") for i in items],
            ttl_seconds=RESPONSE_CACHE_TTL_SECONDS,
        )
    return items


@router.post(
    "/events/log",
    response_model=EventLogResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def log_event(
    payload: TelemetryEvent,
    background_tasks: BackgroundTasks,
    request: Request,
) -> EventLogResponse:
    telemetry = request.app.state.telemetry
    if telemetry.log_path is None:
        # Pure in-memory deque append: avoid threadpool overhead
        telemetry.record(payload)
    else:
        background_tasks.add_task(telemetry.record, payload)
    return EventLogResponse(status="queued")


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(request: Request) -> HealthResponse:
    state = request.app.state
    return HealthResponse(
        status="ok",
        catalog_count=len(state.recsys_service.catalog),
        faiss_indexed=bool(
            state.recsys_service.retriever is not None
            and state.recsys_service.retriever.index.ntotal > 0
        ),
        cf_loaded=bool(getattr(state.recsys_service, "cf_loaded", False)),
        cache_backend=state.cache_backend,
        last_refresh_iso=state.last_refresh_iso,
    )
