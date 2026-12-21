"""Adaptive hybrid scorer combining Semantic, Co-Occurrence CF, and Trending scores.

Smooth linear ramp based on candidate item's confirmed unique user count `n`:
  alpha     = clamp((n - 2) / 18.0, 0.0, 1.0)
  w_cf      = 0.4 * alpha
  w_content = 0.7 - 0.3 * alpha
  w_pop     = 0.3 - 0.1 * alpha

Endpoints:
  n <= 2  -> (w_content=0.7, w_cf=0.0, w_pop=0.3)
  n >= 20 -> (w_content=0.4, w_cf=0.4, w_pop=0.2)
Weights always sum strictly to 1.0.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


def adaptive_weights(confirmed_unique_users: float) -> tuple[float, float, float]:
    """Return `(w_content, w_cf, w_pop)` summing to 1.0."""
    n = 0.0 if (confirmed_unique_users is None or math.isnan(confirmed_unique_users)) else float(confirmed_unique_users)
    alpha = min(1.0, max(0.0, (n - 2.0) / 18.0))
    w_cf = 0.4 * alpha
    w_content = 0.7 - 0.3 * alpha
    w_pop = 0.3 - 0.1 * alpha
    return (w_content, w_cf, w_pop)


def _clamp01(value: float) -> float:
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return min(1.0, max(0.0, float(value)))


@dataclass
class CFArtifacts:
    """Loaded item-item co-occurrence matrix and per-item stats."""

    cooccurrence: dict[str, dict[str, dict[str, float]]]
    item_stats: dict[str, dict[str, float]]

    def confirmed_users(self, item_id: str) -> float:
        return float(self.item_stats.get(item_id, {}).get("confirmed_unique_users", 0.0))

    def trending_score(self, item_id: str) -> float:
        return _clamp01(float(self.item_stats.get(item_id, {}).get("trending_score", 0.0)))

    def cf_score_for_user(self, candidate_id: str, seed_item_weights: dict[str, float]) -> float:
        """Compute normalized [0, 1] co-occurrence score averaged over ALL valid seeds.

        Summing `total_w` across every valid seed (not just matched neighbors) guarantees
        matching 5/5 seeds strictly outranks matching 1/5 seeds.
        """
        if not seed_item_weights:
            return 0.0
        nbrs = self.cooccurrence.get(candidate_id) or {}
        weighted_sim = 0.0
        total_w = 0.0
        for seed_id, w in seed_item_weights.items():
            if w <= 0.0 or seed_id == candidate_id:
                continue
            total_w += w
            entry = nbrs.get(seed_id)
            if entry is None:
                continue
            sim = float(entry.get("sim", 0.0)) if isinstance(entry, dict) else float(entry)
            weighted_sim += w * sim
        if total_w <= 0.0:
            return 0.0
        return _clamp01(weighted_sim / total_w)

    def cf_score_for_item(self, candidate_id: str, anchor_item_id: str) -> float:
        entry = self.cooccurrence.get(anchor_item_id, {}).get(candidate_id)
        if entry is None:
            return 0.0
        sim = float(entry.get("sim", 0.0)) if isinstance(entry, dict) else float(entry)
        return _clamp01(sim)


def load_cf_artifacts(artifacts_dir: Path) -> CFArtifacts | None:
    """Gracefully load CF artifacts; return None if missing or unreadable."""
    cooccur_path = artifacts_dir / "cooccurrence.json"
    stats_path = artifacts_dir / "item_stats.json"
    if not cooccur_path.exists():
        return None
    try:
        cooccur = json.loads(cooccur_path.read_text(encoding="utf-8"))
        item_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
        if not isinstance(cooccur, dict) or not isinstance(item_stats, dict):
            return None
        return CFArtifacts(cooccurrence=cooccur, item_stats=item_stats)
    except Exception:
        return None


class HybridScorer:
    """Blends normalized semantic, CF, and trending scores with smooth adaptive weights."""

    def __init__(self, cf: CFArtifacts | None = None) -> None:
        self.cf = cf

    def score_item(
        self,
        item_id: str,
        *,
        semantic_score: float,
        seed_item_weights: dict[str, float] | None = None,
        fallback_trending_score: float | None = None,
    ) -> float:
        s_sem = _clamp01(semantic_score)
        if self.cf is None:
            s_trend = _clamp01(fallback_trending_score or 0.0)
            w_c, _w_cf, w_p = adaptive_weights(0.0)
            return round(_clamp01(w_c * s_sem + w_p * s_trend), 6)

        # When user has no CF seeds (onboarding / zero-click), never penalize popular items with 0.4 * 0.0
        valid_seeds = {
            k: v for k, v in (seed_item_weights or {}).items() if v > 0.0 and k != item_id
        }
        # When CF is loaded, keep s_trend=0.0 for items absent from item_stats so
        # unranked events/IOH labs never inherit alphabetical fallback scores.
        s_trend = self.cf.trending_score(item_id)

        if not valid_seeds:
            w_content, _w_cf, w_pop = adaptive_weights(0.0)
            return round(_clamp01(w_content * s_sem + w_pop * s_trend), 6)

        n_confirmed = self.cf.confirmed_users(item_id)
        s_cf = self.cf.cf_score_for_user(item_id, valid_seeds)
        w_content, w_cf, w_pop = adaptive_weights(n_confirmed)
        blended = w_content * s_sem + w_cf * s_cf + w_pop * s_trend
        return round(_clamp01(blended), 6)

    def build_seed_weights(
        self,
        registered_item_ids: Iterable[str],
        cart_or_pending_ids: Iterable[str] = (),
        *,
        catalog_by_id: dict[str, object] | None = None,
    ) -> dict[str, float]:
        """Deduplicate user seed items keeping max weight (`10.0` confirmed > `5.0` pending)."""
        seeds: dict[str, float] = {}
        for iid in cart_or_pending_ids:
            if iid.startswith("passport-"):
                continue
            seeds[iid] = max(seeds.get(iid, 0.0), 5.0)
        for iid in registered_item_ids:
            if iid.startswith("passport-"):
                continue
            seeds[iid] = max(seeds.get(iid, 0.0), 10.0)
        _ = catalog_by_id
        return seeds
