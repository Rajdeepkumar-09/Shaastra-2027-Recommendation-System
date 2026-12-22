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

import numpy as np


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


# ---------------------------------------------------------------------------
# Phase 2.4 Score Calibration & Multi-Model CF Scorer (ACCURACY_PROFILE=max)
# ---------------------------------------------------------------------------


def log1p_norm(raw: float, max_raw: float) -> float:
    """Normalize non-negative popularity using `log1p(raw) / log1p(max_raw)` in [0, 1]."""
    if math.isnan(raw) or math.isnan(max_raw) or max_raw <= 0.0 or raw <= 0.0:
        return 0.0
    denom = math.log1p(float(max_raw))
    if denom <= 0.0:
        return 0.0
    return _clamp01(math.log1p(float(raw)) / denom)


def zscore_sigmoid(scores: np.ndarray) -> np.ndarray:
    """Within-pool robust z-score + sigmoid calibration (safe for sigma=0, len<2, NaNs)."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return arr
    arr = np.where(np.isfinite(arr), arr, 0.0)
    if arr.size < 2:
        return np.full_like(arr, 0.5, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std())
    if std < 1e-8:
        return np.full_like(arr, 0.5, dtype=np.float64)
    z = np.clip((arr - mean) / max(std, 1e-6), -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class MaxCFArtifacts:
    """Loaded Phase 2.4 CF matrices (`ease`, `rp3beta`, `ppmi`, `cosine`) + stats."""

    item_ids: list[str]
    item_to_pos: dict[str, int]
    matrices: dict[str, np.ndarray]
    confirmed_counts: np.ndarray
    total_counts: np.ndarray
    trending_raw: np.ndarray
    meta: dict[str, object]

    def score_seeds(
        self,
        candidate_ids: list[str],
        seed_weights: dict[str, float],
        *,
        model_name: str = "ease",
    ) -> np.ndarray:
        """Compute raw CF scores predicting each candidate from `seed_weights`."""
        mat = self.matrices.get(model_name)
        out = np.zeros(len(candidate_ids), dtype=np.float64)
        if mat is None or not seed_weights:
            return out
        valid = [
            (self.item_to_pos[sid], float(w))
            for sid, w in seed_weights.items()
            if float(w) > 0.0 and sid in self.item_to_pos
        ]
        if not valid:
            return out
        total_w = sum(w for _, w in valid)
        if total_w <= 0.0:
            return out
        # For linear models (`ease`, `rp3beta`, `ppmi`, `cosine`), sum weighted rows of B/W
        s_vec = np.zeros(len(self.item_ids), dtype=np.float64)
        for pos, w in valid:
            s_vec += (w / total_w) * mat[pos]
        for idx, cid in enumerate(candidate_ids):
            cpos = self.item_to_pos.get(cid)
            if cpos is not None:
                out[idx] = float(s_vec[cpos])
        return out

    def log_pop_scores(self, candidate_ids: list[str]) -> np.ndarray:
        max_tr = float(self.trending_raw.max()) if self.trending_raw.size > 0 else 0.0
        out = np.zeros(len(candidate_ids), dtype=np.float64)
        for idx, cid in enumerate(candidate_ids):
            pos = self.item_to_pos.get(cid)
            if pos is not None:
                out[idx] = log1p_norm(float(self.trending_raw[pos]), max_tr)
        return out

    def confirmed_count(self, item_id: str) -> float:
        pos = self.item_to_pos.get(item_id)
        return float(self.confirmed_counts[pos]) if pos is not None else 0.0


def load_max_cf_artifacts(max_artifacts_dir: Path) -> MaxCFArtifacts | None:
    """Gracefully load `cf_models.npz` under `data/artifacts/max/`."""
    path = max_artifacts_dir / "cf_models.npz"
    if not path.exists():
        return None
    try:
        data = np.load(path, allow_pickle=False)
        item_ids = [str(x) for x in data["item_ids"].tolist()]
        meta_raw = data["meta_json"].tolist()[0] if "meta_json" in data else "{}"
        meta = json.loads(str(meta_raw))
        return MaxCFArtifacts(
            item_ids=item_ids,
            item_to_pos={iid: i for i, iid in enumerate(item_ids)},
            matrices={
                "ease": data["ease"].astype(np.float64),
                "rp3beta": data["rp3beta"].astype(np.float64),
                "ppmi": data["ppmi"].astype(np.float64),
                "cosine": data["cosine"].astype(np.float64),
            },
            confirmed_counts=data["confirmed_counts"].astype(np.float64),
            total_counts=data["total_counts"].astype(np.float64),
            trending_raw=data["trending_raw"].astype(np.float64),
            meta=meta,
        )
    except Exception:
        return None


def score_calibrated_pool(
    candidate_ids: list[str],
    semantic_scores: list[float],
    cf_scores: list[float] | None = None,
    pop_scores: list[float] | None = None,
    prior_scores: list[float] | None = None,
    *,
    has_seeds: bool = False,
    w_content: float = 0.45,
    w_cf: float = 0.40,
    w_pop: float = 0.15,
    w_prior: float = 0.25,
) -> dict[str, float]:
    """Within-pool calibrated blend (`zscore_sigmoid` on semantic, CF, and prior).

    Putting `S_semantic` (~0.65) and `S_cf` (~0.04) onto the exact same `[0, 1]`
    spread via `zscore_sigmoid` eliminates the warm-item CF penalty completely.
    """
    n = len(candidate_ids)
    if n == 0:
        return {}
    sem_cal = zscore_sigmoid(np.asarray(semantic_scores, dtype=np.float64))
    pop_arr = (
        np.asarray(pop_scores, dtype=np.float64)
        if pop_scores is not None
        else np.zeros(n, dtype=np.float64)
    )
    pop_arr = np.clip(np.where(np.isfinite(pop_arr), pop_arr, 0.0), 0.0, 1.0)

    if has_seeds and cf_scores is not None:
        cf_raw = np.asarray(cf_scores, dtype=np.float64)
        has_cf_signal = bool(np.std(cf_raw) >= 1e-8)
        if has_cf_signal:
            cf_cal = zscore_sigmoid(cf_raw)
            tw = w_content + w_cf + w_pop
            blended = (w_content * sem_cal + w_cf * cf_cal + w_pop * pop_arr) / max(tw, 1e-9)
        else:
            tw = w_content + w_pop
            blended = (w_content * sem_cal + w_pop * pop_arr) / max(tw, 1e-9)
    elif prior_scores is not None:
        pr_raw = np.asarray(prior_scores, dtype=np.float64)
        if float(np.std(pr_raw)) >= 1e-8:
            pr_cal = zscore_sigmoid(pr_raw)
            wp = 0.15
            wc = max(0.0, 1.0 - w_prior - wp)
            tw = wc + w_prior + wp
            blended = (wc * sem_cal + w_prior * pr_cal + wp * pop_arr) / max(tw, 1e-9)
        else:
            blended = 0.80 * sem_cal + 0.20 * pop_arr
    else:
        blended = 0.80 * sem_cal + 0.20 * pop_arr

    return {
        cid: round(_clamp01(float(blended[i])), 6)
        for i, cid in enumerate(candidate_ids)
    }
