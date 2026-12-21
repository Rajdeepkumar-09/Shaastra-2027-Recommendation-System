"""Memory/Redis cache abstraction, response caching keys, A/B routing & fallback loader."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class MemoryCache:
    """Local bounded LRU+TTL cache used when CACHE_BACKEND=memory or Redis is unreachable."""

    backend_name = "memory"

    def __init__(self, maxsize: int = 2048) -> None:
        self.maxsize = max(1, int(maxsize))
        self._store: OrderedDict[str, tuple[Any, float | None]] = OrderedDict()

    def get(self, key: str) -> Any | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if expires_at is not None and time.monotonic() >= expires_at:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return value

    def set(self, key: str, value: Any, *, ttl_seconds: float | None = 60.0) -> None:
        expires_at = (time.monotonic() + ttl_seconds) if ttl_seconds is not None else None
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (value, expires_at)
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def close(self) -> None:
        self._store.clear()


class RedisCache:
    """Redis TTL cache with automatic per-call fallback to MemoryCache on errors."""

    backend_name = "redis"

    def __init__(self, redis_url: str, fallback: MemoryCache | None = None) -> None:
        import redis

        self._fallback = fallback or MemoryCache()
        self._client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=0.05,
            socket_timeout=0.05,
        )
        # Verify reachability at startup
        self._client.ping()

    def get(self, key: str) -> Any | None:
        try:
            raw = self._client.get(key)
            if raw is None:
                return None
            if raw.startswith("{") or raw.startswith("["):
                return json.loads(raw)
            return raw
        except Exception:
            logger.warning("Redis GET failed for key=%s; falling back to memory cache", key)
            return self._fallback.get(key)

    def set(self, key: str, value: Any, *, ttl_seconds: float | None = 60.0) -> None:
        self._fallback.set(key, value, ttl_seconds=ttl_seconds)
        try:
            encoded = value if isinstance(value, str) else json.dumps(value)
            ex = int(ttl_seconds) if ttl_seconds is not None and ttl_seconds >= 1 else None
            self._client.set(key, encoded, ex=ex)
        except Exception:
            logger.warning("Redis SET failed for key=%s; stored in memory fallback", key)

    def delete(self, key: str) -> None:
        self._fallback.delete(key)
        try:
            self._client.delete(key)
        except Exception:
            pass

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
        self._fallback.close()


def build_cache_backend(backend: str, redis_url: str) -> MemoryCache | RedisCache:
    """Instantiate RedisCache when configured and reachable; otherwise fall back to MemoryCache."""
    if backend.strip().lower() == "redis":
        try:
            return RedisCache(redis_url)
        except Exception:
            logger.warning(
                "Redis unavailable at %s; falling back to CACHE_BACKEND=memory", redis_url
            )
    return MemoryCache()


def assign_ab_variant(user_id: str, *, enabled: bool, salt: str) -> str:
    """Deterministic, sticky 50/50 A/B assignment ('hybrid' vs 'baseline_trending')."""
    if not enabled:
        return "hybrid"
    digest = hmac.new(
        salt.encode("utf-8"),
        (user_id or "anonymous").strip().encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return "hybrid" if (digest[0] % 2 == 0) else "baseline_trending"


def make_home_cache_key(payload: dict[str, Any], variant: str) -> str:
    """Build deterministic cache key for anonymous / onboarding /recommend/home requests."""
    normalized = {
        "variant": variant,
        "role": payload.get("role", "general_public"),
        "interests": sorted(s.strip().lower() for s in payload.get("interests", []) if s and s.strip()),
        "specialization": (payload.get("specialization") or "").strip().lower(),
        "course": (payload.get("course") or "").strip().lower(),
        "profession": (payload.get("profession") or "").strip().lower(),
        "attending_days": sorted(payload.get("attending_days", [])),
        "passport_tier_rank": payload.get("passport_tier_rank", 0),
        "ioh_selected_slot": payload.get("ioh_selected_slot"),
        "is_person_with_disability": bool(payload.get("is_person_with_disability", False)),
        "top_k_per_rail": payload.get("top_k_per_rail", 5),
    }
    blob = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return "resp:home:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def make_similar_cache_key(
    item_id: str,
    role: str,
    registered_item_ids: list[str],
    passport_tier_rank: int,
) -> str:
    normalized = {
        "item_id": item_id,
        "role": role,
        "registered": sorted(registered_item_ids),
        "passport_tier_rank": passport_tier_rank,
    }
    blob = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return "resp:similar:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def make_itinerary_cache_key(payload: dict[str, Any]) -> str:
    """Build deterministic cache key for unpersonalized /recommend/itinerary requests."""
    normalized = {
        "active_day": payload.get("active_day"),
        "role": payload.get("role", "general_public"),
        "interests": sorted(s.strip().lower() for s in payload.get("interests", []) if s and s.strip()),
        "specialization": (payload.get("specialization") or "").strip().lower(),
        "course": (payload.get("course") or "").strip().lower(),
        "profession": (payload.get("profession") or "").strip().lower(),
        "attending_days": sorted(payload.get("attending_days", [])),
        "passport_tier_rank": payload.get("passport_tier_rank", 0),
        "ioh_selected_slot": payload.get("ioh_selected_slot"),
        "is_person_with_disability": bool(payload.get("is_person_with_disability", False)),
        "top_k_per_rail": payload.get("top_k_per_rail", 5),
    }
    blob = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return "resp:itinerary:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def load_fallback_trending(path: Path) -> dict[str, list[dict[str, object]]]:
    """Load `fallback_trending.json` gracefully; return empty structure if missing."""
    if not path.exists():
        return {"workshops": [], "events": [], "ioh_labs": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {"workshops": [], "events": [], "ioh_labs": []}
