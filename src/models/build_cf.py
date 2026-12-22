"""Batch item-item weighted cosine co-occurrence CF & time-decayed trending stats builder.

Rules:
- Deduplicates interactions per `(user_id, item_id)` keeping MAX weight, then
  confirmed ownership, then newest `timestamp_iso` as tie-breaker.
- Uses normalized weights `w_norm = weight / 10.0` (1.0 SUCCESS, 0.5 PENDING) for
  weighted cosine similarity:
    sum(w_a * w_b) / sqrt((sum(w_a^2) + smoothing) * (sum(w_b^2) + smoothing))
  while retaining raw integer `count` and strictly confirmed `confirmed_unique_users`.
- Strictly excludes `passport` items from baskets and similarity matrices.
- Keeps `CLOSED` workshops inside the co-occurrence matrix as SEED items so
  existing registrants still receive collaborative neighbors (Stage-3 filters
  `CLOSED` items out as recommended candidates).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import IST, RECENCY_DECAY_LAMBDA_DAYS, settings


def _parse_ts_optional(raw: Any) -> datetime | None:
    if raw is None or (isinstance(raw, float) and raw != raw):
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "null", "none", "nat"}:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=IST)
    except ValueError:
        return None


def compute_cf_and_stats(
    interactions_df: pd.DataFrame,
    *,
    now: datetime | None = None,
    recency_lambda_days: float = RECENCY_DECAY_LAMBDA_DAYS,
    smoothing: float = 1.0,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, float]], dict[str, Any]]:
    """Compute weighted cosine co-occurrence similarity, per-item stats & aggregate diagnostics."""
    ref_time = now if now is not None else datetime.now(IST)
    if ref_time.tzinfo is None:
        ref_time = ref_time.replace(tzinfo=IST)

    if interactions_df.empty:
        return {}, {}, {"total_baskets": 0, "multi_item_baskets": 0, "unique_pairs": 0}

    df = interactions_df.copy()
    if "source_table" in df.columns:
        df = df[df["source_table"].astype(str) != "Passport"]
    df = df[~df["item_id"].astype(str).str.startswith("passport-")]

    if df.empty:
        return {}, {}, {"total_baskets": 0, "multi_item_baskets": 0, "unique_pairs": 0}

    # Deduplicate retried checkouts: MAX weight -> confirmed -> newest timestamp_iso
    df["weight"] = df["weight"].astype(float)
    df["is_confirmed_ownership"] = df["is_confirmed_ownership"].astype(bool)
    if "timestamp_iso" in df.columns:
        df["_ts_sort"] = df["timestamp_iso"].map(
            lambda v: (dt.timestamp() if (dt := _parse_ts_optional(v)) is not None else float("-inf"))
        )
    else:
        df["_ts_sort"] = float("-inf")

    df = df.sort_values(
        by=["user_id", "item_id", "weight", "is_confirmed_ownership", "_ts_sort"],
        ascending=[True, True, False, False, False],
    )
    deduped = df.drop_duplicates(subset=["user_id", "item_id"], keep="first")

    # Build weighted baskets, squared-norm sums, confirmed unique users & time-decayed trending
    baskets: dict[str, dict[str, float]] = defaultdict(dict)
    item_basket_count: Counter[str] = Counter()
    item_sq_weight_sum: Counter[str] = Counter()
    confirmed_users: dict[str, set[str]] = defaultdict(set)
    trending_raw: Counter[str] = Counter()

    for _, row in deduped.iterrows():
        uid = str(row["user_id"])
        iid = str(row["item_id"])
        w = float(row["weight"])
        w_norm = max(0.0, w / 10.0)  # 1.0 SUCCESS, 0.5 PENDING
        confirmed = bool(row["is_confirmed_ownership"])
        ts = _parse_ts_optional(row.get("timestamp_iso"))

        baskets[uid][iid] = w_norm
        item_basket_count[iid] += 1
        item_sq_weight_sum[iid] += w_norm * w_norm
        if confirmed:
            confirmed_users[iid].add(uid)

        if ts is not None:
            age_days = max((ref_time - ts).total_seconds() / 86400.0, 0.0)
            decay = math.exp(-recency_lambda_days * age_days)
        else:
            decay = 1.0
        trending_raw[iid] += w * decay

    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_weighted_sum: Counter[tuple[str, str]] = Counter()
    multi_item_baskets = 0
    for item_weights in baskets.values():
        unique_items = sorted(item_weights.keys())
        if len(unique_items) >= 2:
            multi_item_baskets += 1
            for a, b in combinations(unique_items, 2):
                pair_counts[(a, b)] += 1
                pair_weighted_sum[(a, b)] += item_weights[a] * item_weights[b]

    # Weighted cosine co-occurrence similarity with smoothing
    cooccur: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for (a, b), count in pair_counts.items():
        denom = math.sqrt((item_sq_weight_sum[a] + smoothing) * (item_sq_weight_sum[b] + smoothing))
        sim = round(float(pair_weighted_sum[(a, b)] / denom), 6) if denom > 0 else 0.0
        cooccur[a][b] = {"sim": sim, "count": int(count)}
        cooccur[b][a] = {"sim": sim, "count": int(count)}

    cooccur_sorted: dict[str, dict[str, dict[str, float]]] = {
        seed: dict(sorted(nbrs.items(), key=lambda kv: (-kv[1]["sim"], -kv[1]["count"], kv[0])))
        for seed, nbrs in cooccur.items()
    }

    all_items = set(item_basket_count.keys())
    max_trend = max(trending_raw.values(), default=0.0)
    item_stats: dict[str, dict[str, float]] = {}
    for iid in sorted(all_items):
        trend_norm = round(float(trending_raw[iid] / max_trend), 6) if max_trend > 0.0 else 0.0
        item_stats[iid] = {
            "confirmed_unique_users": float(len(confirmed_users[iid])),
            "total_unique_users": float(item_basket_count[iid]),
            "trending_score": trend_norm,
        }

    top_pairs = sorted(
        (
            {
                "item_a": a,
                "item_b": b,
                "count": int(c),
                "sim": round(float(cooccur_sorted[a][b]["sim"]), 4),
            }
            for (a, b), c in pair_counts.items()
        ),
        key=lambda r: (-r["count"], -r["sim"], r["item_a"], r["item_b"]),
    )[:10]

    summary = {
        "total_baskets": len(baskets),
        "multi_item_baskets": multi_item_baskets,
        "unique_pairs": len(pair_counts),
        "deduped_interactions": len(deduped),
        "raw_interactions_after_passport_filter": len(df),
        "top_pairs": top_pairs,
    }
    return cooccur_sorted, item_stats, summary


# ---------------------------------------------------------------------------
# Phase 2.4 Small-Data Collaborative Filtering Models (ACCURACY_PROFILE=max)
# ---------------------------------------------------------------------------


def build_interaction_matrix(
    interactions_df: pd.DataFrame,
    *,
    pending_weight: float = 0.5,
    now: datetime | None = None,
    recency_lambda_days: float = RECENCY_DECAY_LAMBDA_DAYS,
    allowed_item_ids: set[str] | None = None,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deduplicated user-item matrix `X` (U x I) excluding passports.

    Returns `(item_ids, user_ids, X, confirmed_counts, total_counts, trending_raw)`.
    Keeps `CLOSED` workshops as seed columns so existing registrants still get CF neighbors.
    """
    ref_time = now if now is not None else datetime.now(IST)
    if ref_time.tzinfo is None:
        ref_time = ref_time.replace(tzinfo=IST)

    if interactions_df.empty:
        empty = np.zeros(0, dtype=np.float64)
        return [], [], np.zeros((0, 0), dtype=np.float64), empty, empty, empty

    df = interactions_df.copy()
    if "source_table" in df.columns:
        df = df[df["source_table"].astype(str) != "Passport"]
    df = df[~df["item_id"].astype(str).str.startswith("passport-")]
    if allowed_item_ids is not None:
        df = df[df["item_id"].astype(str).isin(allowed_item_ids)]
    if df.empty:
        empty = np.zeros(0, dtype=np.float64)
        return [], [], np.zeros((0, 0), dtype=np.float64), empty, empty, empty

    df["weight"] = df["weight"].astype(float)
    df["is_confirmed_ownership"] = df["is_confirmed_ownership"].astype(bool)
    if "timestamp_iso" in df.columns:
        df["_ts_sort"] = df["timestamp_iso"].map(
            lambda v: (dt.timestamp() if (dt := _parse_ts_optional(v)) is not None else float("-inf"))
        )
    else:
        df["_ts_sort"] = float("-inf")

    df = df.sort_values(
        by=["user_id", "item_id", "weight", "is_confirmed_ownership", "_ts_sort"],
        ascending=[True, True, False, False, False],
    )
    deduped = df.drop_duplicates(subset=["user_id", "item_id"], keep="first")

    item_ids = sorted(deduped["item_id"].astype(str).unique().tolist())
    user_ids = sorted(deduped["user_id"].astype(str).unique().tolist())
    u_idx = {u: idx for idx, u in enumerate(user_ids)}
    i_idx = {i: idx for idx, i in enumerate(item_ids)}

    X = np.zeros((len(user_ids), len(item_ids)), dtype=np.float64)
    confirmed_counts = np.zeros(len(item_ids), dtype=np.float64)
    total_counts = np.zeros(len(item_ids), dtype=np.float64)
    trending_raw = np.zeros(len(item_ids), dtype=np.float64)
    ref_ts = ref_time.timestamp()

    for uid, iid, w, conf, ts_val in zip(
        deduped["user_id"].astype(str),
        deduped["item_id"].astype(str),
        deduped["weight"].astype(float),
        deduped["is_confirmed_ownership"].astype(bool),
        deduped["_ts_sort"].astype(float),
    ):
        ui = u_idx[uid]
        ii = i_idx[iid]
        w_norm = 1.0 if conf else min(max(0.0, float(pending_weight)), max(0.0, w / 10.0))
        if w_norm <= 0.0:
            continue
        X[ui, ii] = w_norm
        total_counts[ii] += 1.0
        if conf:
            confirmed_counts[ii] += 1.0
        age_days = max((ref_ts - ts_val) / 86400.0, 0.0) if ts_val != float("-inf") else 0.0
        decay = math.exp(-recency_lambda_days * age_days)
        trending_raw[ii] += w * decay

    return item_ids, user_ids, X, confirmed_counts, total_counts, trending_raw


def fit_ease(X: np.ndarray, reg_lambda: float = 50.0) -> np.ndarray:
    """Closed-form EASE^R item-item weight matrix with strict zero diagonal.

    Note: `B[i, j]` is the weight predicting item `j` from seed item `i` (signed).
    """
    n_items = X.shape[1]
    if n_items == 0:
        return np.zeros((0, 0), dtype=np.float64)
    lam = max(1e-6, float(reg_lambda))
    G = X.T @ X
    G[np.diag_indices(n_items)] += lam
    P = np.linalg.inv(G)
    diag_P = np.diag(P)
    safe_diag = np.where(np.abs(diag_P) < 1e-12, 1e-12, diag_P)
    B = -(P / safe_diag[None, :])
    np.fill_diagonal(B, 0.0)
    return B.astype(np.float64)


def fit_rp3beta(X: np.ndarray, alpha: float = 0.75, beta: float = 0.4) -> np.ndarray:
    """3-hop bipartite random walk RP3beta with popularity damping and zero diagonal.

    `W[i, j]` = score predicting candidate `j` from seed `i`.
    """
    n_items = X.shape[1]
    if n_items == 0:
        return np.zeros((0, 0), dtype=np.float64)
    row_sums = X.sum(axis=1, keepdims=True)
    col_sums = X.sum(axis=0, keepdims=True)
    P_ui = np.divide(X, np.where(row_sums > 0.0, row_sums, 1.0))
    P_iu = np.divide(X, np.where(col_sums > 0.0, col_sums, 1.0))
    # 3-hop item -> user -> item transition: T[i, j] = sum_u P_iu[u, i] * P_ui[u, j]
    T = P_iu.T @ P_ui
    T_alpha = np.power(np.maximum(T, 0.0), float(alpha))
    pop_deg = np.maximum(col_sums[0], 1.0)
    W = T_alpha / np.power(pop_deg[None, :], float(beta))
    np.fill_diagonal(W, 0.0)
    return W.astype(np.float64)


def fit_ppmi(X: np.ndarray, min_count: int = 2, eps: float = 1e-8) -> np.ndarray:
    """Positive Pointwise Mutual Information (non-negative, zero diagonal, min-support)."""
    n_users, n_items = X.shape
    if n_users == 0 or n_items == 0:
        return np.zeros((n_items, n_items), dtype=np.float64)
    X_bin = (X > 0.0).astype(np.float64)
    active_users = float((X_bin.sum(axis=1) > 0.0).sum())
    if active_users <= 0.0:
        return np.zeros((n_items, n_items), dtype=np.float64)
    C = X_bin.T @ X_bin
    p_i = X_bin.sum(axis=0) / active_users
    p_ij = C / active_users
    denom = np.outer(p_i, p_i)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (p_ij + eps) / np.where(denom > 0.0, denom + eps, 1.0)
        pmi = np.where((C >= min_count) & (denom > 0.0), np.log(np.maximum(ratio, eps)), 0.0)
    ppmi = np.maximum(pmi, 0.0)
    np.fill_diagonal(ppmi, 0.0)
    return ppmi.astype(np.float64)


def fit_weighted_cosine(X: np.ndarray, smoothing: float = 1.0) -> np.ndarray:
    """Matrix form of weighted cosine co-occurrence CF with smoothing and zero diagonal."""
    n_items = X.shape[1]
    if n_items == 0:
        return np.zeros((0, 0), dtype=np.float64)
    G = X.T @ X
    sq = np.diag(G) + max(0.0, float(smoothing))
    denom = np.sqrt(np.outer(sq, sq))
    W = np.divide(G, np.where(denom > 0.0, denom, 1.0))
    np.fill_diagonal(W, 0.0)
    return W.astype(np.float64)


def save_max_cf_models(
    out_path: Path,
    *,
    item_ids: list[str],
    ease: np.ndarray,
    rp3beta: np.ndarray,
    ppmi: np.ndarray,
    cosine: np.ndarray,
    confirmed_counts: np.ndarray,
    total_counts: np.ndarray,
    trending_raw: np.ndarray,
    meta: dict[str, Any] | None = None,
) -> None:
    """Persist Phase 2.4 CF matrices under `data/artifacts/max/cf_models.npz`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        item_ids=np.asarray(item_ids, dtype=str),
        ease=ease.astype(np.float32),
        rp3beta=rp3beta.astype(np.float32),
        ppmi=ppmi.astype(np.float32),
        cosine=cosine.astype(np.float32),
        confirmed_counts=confirmed_counts.astype(np.float32),
        total_counts=total_counts.astype(np.float32),
        trending_raw=trending_raw.astype(np.float32),
        meta_json=np.asarray([json.dumps(meta or {})], dtype=str),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build weighted cosine CF artifacts.")
    parser.add_argument("--interactions", type=Path, default=settings.interactions_path)
    parser.add_argument("--catalog", type=Path, default=settings.catalog_path)
    parser.add_argument("--artifacts-dir", type=Path, default=settings.artifacts_dir)
    args = parser.parse_args(argv)

    df = pd.read_parquet(args.interactions)
    cooccur, item_stats, summary = compute_cf_and_stats(df)

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (args.artifacts_dir / "cooccurrence.json").write_text(
        json.dumps(cooccur, indent=2), encoding="utf-8"
    )
    (args.artifacts_dir / "item_stats.json").write_text(
        json.dumps(item_stats, indent=2), encoding="utf-8"
    )

    title_by_id: dict[str, str] = {}
    if args.catalog.exists():
        cat = json.loads(args.catalog.read_text(encoding="utf-8"))
        title_by_id = {row["item_id"]: row["title"] for row in cat}

    print(f"CF artifacts saved -> {args.artifacts_dir}")
    print(f"  total_baskets: {summary['total_baskets']}")
    print(f"  multi_item_baskets: {summary['multi_item_baskets']}")
    print(f"  unique_cooccurring_pairs: {summary['unique_pairs']}")
    print(
        f"  deduped_non_passport_rows: {summary['deduped_interactions']} "
        f"(from {summary['raw_interactions_after_passport_filter']})"
    )
    print("  top_5_pairs:")
    for rank, pair in enumerate(summary["top_pairs"][:5], start=1):
        ta = title_by_id.get(pair["item_a"], pair["item_a"])
        tb = title_by_id.get(pair["item_b"], pair["item_b"])
        print(f"    {rank}. {ta} <-> {tb} (count={pair['count']}, sim={pair['sim']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
