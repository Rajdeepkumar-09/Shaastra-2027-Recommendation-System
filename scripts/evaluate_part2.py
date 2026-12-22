"""Part 2 Evaluation Harness (Phase 2.1): 4 slices, all-items LOO, 1,000 bootstrap CIs.

Slices:
  A: Warm Workshop Ranking — all-items LOO (leak-free), macro-averaged per user,
     pre-MMR & post-MMR, Head (top-5 pop) vs Long-Tail split, 95% CIs + paired p-values.
  B: Zero-Click Profile Eval — User.csv matched registrants, all history hidden.
  C: Cross-Vertical Graded Benchmark — 28 frozen personas (Workshops, Events, IOH Labs),
     NDCG@5, Precision@3 (grade>=2), Coverage, Conflict Rate=0%, Leakage=0.
  D: Error Analysis Breakdown — worst 15 zero-PII misses + 7 golden personas summary.

Outputs:
  - data/artifacts/eval_report_part2.json
  - data/artifacts/ablation_log.csv (append-only unless --skip-log)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    IST,
    MAX_SAME_CATEGORY_PER_RAIL,
    MMR_LAMBDA,
    RECENCY_DECAY_LAMBDA_DAYS,
    resolve_device,
    settings,
)
from src.models.build_index import load_catalog
from src.models.embedder import SentenceTransformerEmbedder
from src.models.retriever import SemanticRetriever
from src.ranking.constraints import intervals_overlap
from src.ranking.pipeline import RecommendationService
from src.ranking.reranker import mmr_rerank
from src.ranking.scorer import CFArtifacts, HybridScorer, adaptive_weights, load_cf_artifacts
from src.schemas.api import HomeRecommendRequest, RecommendedItem
from src.schemas.catalog import CatalogItem
from src.schemas.common import (
    PassportType,
    RegistrationStatus,
    Role,
    SelectedSlot,
    Vertical,
    map_user_class_to_role,
)
from src.services.cache import MemoryCache, load_fallback_trending

DEFAULT_NOW_ISO = "2026-12-19T22:50:00+05:30"
GRADED_PERSONAS_PATH = Path("data/eval/graded_personas.json")
ABLATION_LOG_PATH = Path("data/artifacts/ablation_log.csv")
REPORT_OUT_PATH = Path("data/artifacts/eval_report_part2.json")

ABLATION_COLUMNS = [
    "timestamp_iso",
    "experiment_tag",
    "profile",
    "warm_hr5_pre",
    "warm_ndcg5_pre",
    "warm_hr5_post",
    "warm_ndcg5_post",
    "warm_tail_ndcg5",
    "warm_mrr",
    "zeroclick_hr5",
    "zeroclick_ndcg5",
    "graded_ws_ndcg5",
    "graded_ev_ndcg5",
    "graded_ioh_ndcg5",
    "coverage",
    "conflict_rate",
    "leakage",
]


def _is_expired_closed(item: CatalogItem, now: datetime) -> bool:
    if item.registration_deadline_iso is None:
        return False
    dl = datetime.fromisoformat(item.registration_deadline_iso)
    if dl.tzinfo is None:
        dl = dl.replace(tzinfo=IST)
    return dl <= now and not item.spectator_open


def bootstrap_ci(
    values: list[float],
    *,
    n_samples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Deterministic percentile bootstrap mean and 95% confidence interval."""
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(arr.mean())
    if len(arr) == 1 or n_samples <= 0:
        return {"mean": round(mean_val, 4), "ci_low": round(mean_val, 4), "ci_high": round(mean_val, 4)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_samples, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": round(mean_val, 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
    }


def paired_bootstrap_pvalue(
    a_values: list[float],
    b_values: list[float],
    *,
    n_samples: int = 1000,
    seed: int = 42,
) -> float:
    """Two-sided paired bootstrap p-value testing H0: mean(a - b) == 0."""
    if not a_values or len(a_values) != len(b_values):
        return 1.0
    diff = np.asarray(a_values, dtype=np.float64) - np.asarray(b_values, dtype=np.float64)
    obs = abs(float(diff.mean()))
    if obs == 0.0 or n_samples <= 0:
        return 1.0
    rng = np.random.default_rng(seed)
    # Center diffs under H0
    centered = diff - diff.mean()
    idx = rng.integers(0, len(centered), size=(n_samples, len(centered)))
    boot_means = np.abs(centered[idx].mean(axis=1))
    p = (float(np.sum(boot_means >= obs)) + 1.0) / (n_samples + 1.0)
    return round(min(1.0, p), 4)


def _dcg_at_k(gains: list[float], k: int = 5) -> float:
    return sum((2.0**g - 1.0) / math.log2(idx + 2) for idx, g in enumerate(gains[:k]))


def _ndcg_at_k_graded(ranked_ids: list[str], grades: dict[str, int], k: int = 5) -> float:
    ideal = sorted((g for g in grades.values() if g > 0), reverse=True)
    if not ideal:
        return 0.0
    idcg = _dcg_at_k([float(g) for g in ideal], k)
    if idcg == 0.0:
        return 0.0
    actual_gains = [float(grades.get(iid, 0)) for iid in ranked_ids[:k]]
    return _dcg_at_k(actual_gains, k) / idcg


def _binary_metrics_at_rank(ranked_ids: list[str], target_id: str) -> dict[str, float]:
    if target_id in ranked_ids:
        rank = ranked_ids.index(target_id) + 1
    else:
        rank = len(ranked_ids) + 1
    return {
        "rank": float(rank),
        "hr3": 1.0 if rank <= 3 else 0.0,
        "hr5": 1.0 if rank <= 5 else 0.0,
        "ndcg5": (1.0 / math.log2(rank + 1)) if rank <= 5 else 0.0,
        "mrr": 1.0 / rank,
    }


def _set_metrics_at_5(ranked_ids: list[str], targets: set[str]) -> dict[str, float]:
    if not targets:
        return {"hr5": 0.0, "ndcg5": 0.0, "recall5": 0.0, "mrr": 0.0}
    top5 = ranked_ids[:5]
    hits = [iid for iid in top5 if iid in targets]
    hr5 = 1.0 if hits else 0.0
    recall5 = len(hits) / len(targets)
    grades = {t: 1 for t in targets}
    ndcg5 = _ndcg_at_k_graded(ranked_ids, grades, k=5)
    rr = 0.0
    for idx, iid in enumerate(ranked_ids, start=1):
        if iid in targets:
            rr = 1.0 / idx
            break
    return {"hr5": hr5, "ndcg5": ndcg5, "recall5": recall5, "mrr": rr}


def _precision_at_3_graded(ranked_ids: list[str], grades: dict[str, int], min_grade: int = 2) -> float:
    top3 = ranked_ids[:3]
    if not top3:
        return 0.0
    hits = sum(1 for iid in top3 if grades.get(iid, 0) >= min_grade)
    return hits / 3.0


def _compute_head_workshop_ids(
    interactions_df: pd.DataFrame,
    open_ws_ids: set[str],
    top_n: int = 5,
) -> set[str]:
    """Identify top-N most popular open workshops by confirmed unique user count."""
    conf = interactions_df[
        (interactions_df["is_confirmed_ownership"] == True)  # noqa: E712
        & (interactions_df["source_table"].isin(["WorkshopPurchaseItem", "UnstopRegistration"]))
        & (interactions_df["item_id"].isin(open_ws_ids))
    ].drop_duplicates(subset=["user_id", "item_id"])
    counts = Counter(conf["item_id"].astype(str))
    ranked = sorted(open_ws_ids, key=lambda iid: (-counts.get(iid, 0), iid))
    return set(ranked[:top_n])


def _apply_mmr_to_ranked(
    scored_pairs: list[tuple[str, float]],
    catalog_by_id: dict[str, CatalogItem],
    embeddings_by_id: dict[str, np.ndarray],
    limit: int = 5,
) -> list[str]:
    recs = [
        RecommendedItem(
            item_id=iid,
            title=catalog_by_id[iid].title,
            vertical=catalog_by_id[iid].vertical,
            score=score,
            reason="eval",
        )
        for iid, score in scored_pairs
    ]
    reranked = mmr_rerank(
        recs,
        catalog_by_id=catalog_by_id,
        embeddings_by_id=embeddings_by_id,
        limit=limit,
        lambda_mmr=MMR_LAMBDA,
        max_same_category=MAX_SAME_CATEGORY_PER_RAIL,
    )
    return [r.item_id for r in reranked]


def _score_slice_a_all_items_loo(
    catalog: list[CatalogItem],
    retriever: SemanticRetriever,
    interactions_df: pd.DataFrame,
    *,
    now: datetime,
    n_bootstrap: int = 1000,
    seed: int = 42,
    pooling_mode: str = "mean",
    pooling_tau: float = 0.1,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Slice A: Leak-free all-items LOO with pre-MMR/post-MMR & Head/Long-Tail splits."""
    cat_by_id = {i.item_id: i for i in catalog}
    ws_ids = {i.item_id for i in catalog if i.vertical == Vertical.WORKSHOP}
    open_ws_ids = {
        i.item_id
        for i in catalog
        if i.vertical == Vertical.WORKSHOP
        and i.is_active
        and i.registration_status != RegistrationStatus.CLOSED
        and (i.seats_remaining is None or i.seats_remaining > 0)
        and not _is_expired_closed(i, now)
    }
    head_ws_ids = _compute_head_workshop_ids(interactions_df, open_ws_ids, top_n=5)

    base_non_passport = interactions_df[interactions_df["source_table"] != "Passport"].copy()
    conf = base_non_passport[
        (base_non_passport["is_confirmed_ownership"] == True)  # noqa: E712
        & (base_non_passport["source_table"].isin(["WorkshopPurchaseItem", "UnstopRegistration"]))
        & (base_non_passport["item_id"].isin(ws_ids))
    ].drop_duplicates(subset=["user_id", "item_id"])

    user_baskets = conf.groupby("user_id")["item_id"].apply(lambda s: sorted(set(s))).to_dict()
    pos_map = retriever.item_id_to_pos
    emb_matrix = retriever.embeddings
    embeddings_by_id = {item.item_id: emb_matrix[pos] for pos, item in enumerate(retriever.items)}
    all_open_sorted = sorted(open_ws_ids)

    # Pre-aggregate full deduplicated weighted graph ONCE for exact O(|B_u|) leak-free LOO removal
    # (mathematically identical to dropping all rows for (uid, held_out) and rebuilding CF).
    base_df = base_non_passport.copy()
    base_df["weight"] = base_df["weight"].astype(float)
    base_df["is_confirmed_ownership"] = base_df["is_confirmed_ownership"].astype(bool)

    def _ts_epoch(raw: Any) -> float:
        if raw is None or (isinstance(raw, float) and raw != raw):
            return float("-inf")
        s = str(raw).strip()
        if not s or s.lower() in {"nan", "null", "none", "nat"}:
            return float("-inf")
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=IST)
            return dt.timestamp()
        except ValueError:
            return float("-inf")

    if "timestamp_iso" in base_df.columns:
        base_df["_ts_sort"] = base_df["timestamp_iso"].map(_ts_epoch)
    else:
        base_df["_ts_sort"] = float("-inf")

    base_df = base_df.sort_values(
        by=["user_id", "item_id", "weight", "is_confirmed_ownership", "_ts_sort"],
        ascending=[True, True, False, False, False],
    )
    deduped = base_df.drop_duplicates(subset=["user_id", "item_id"], keep="first")

    now_ts = now.timestamp()
    baskets_full: dict[str, dict[str, tuple[float, float, bool]]] = defaultdict(dict)
    sq_sum_full: dict[str, float] = defaultdict(float)
    conf_count_full: dict[str, int] = defaultdict(int)
    trend_raw_full: dict[str, float] = defaultdict(float)

    for uid_v, iid_v, w_v, conf_v, ts_v in zip(
        deduped["user_id"].astype(str),
        deduped["item_id"].astype(str),
        deduped["weight"].astype(float),
        deduped["is_confirmed_ownership"].astype(bool),
        deduped["_ts_sort"].astype(float),
    ):
        w_norm = max(0.0, w_v / 10.0)
        decay = (
            math.exp(-RECENCY_DECAY_LAMBDA_DAYS * max((now_ts - ts_v) / 86400.0, 0.0))
            if ts_v != float("-inf")
            else 1.0
        )
        t_contrib = w_v * decay
        baskets_full[uid_v][iid_v] = (w_norm, t_contrib, conf_v)
        sq_sum_full[iid_v] += w_norm * w_norm
        if conf_v:
            conf_count_full[iid_v] += 1
        trend_raw_full[iid_v] += t_contrib

    pair_wsum_full: dict[tuple[str, str], float] = defaultdict(float)
    for b_items in baskets_full.values():
        keys = sorted(b_items.keys())
        for i_idx in range(len(keys)):
            a = keys[i_idx]
            wa = b_items[a][0]
            for j_idx in range(i_idx + 1, len(keys)):
                b = keys[j_idx]
                wb = b_items[b][0]
                pair_wsum_full[(a, b)] += wa * wb

    smoothing = 1.0

    # Per-user macro accumulators
    user_hyb_pre: dict[str, list[dict[str, float]]] = defaultdict(list)
    user_hyb_post: dict[str, list[dict[str, float]]] = defaultdict(list)
    user_pop_pre: dict[str, list[dict[str, float]]] = defaultdict(list)
    user_head_hyb: dict[str, list[float]] = defaultdict(list)
    user_tail_hyb: dict[str, list[float]] = defaultdict(list)
    user_head_pop: dict[str, list[float]] = defaultdict(list)
    user_tail_pop: dict[str, list[float]] = defaultdict(list)

    error_records: list[dict[str, Any]] = []
    total_pairs_eval = 0

    for uid, basket in sorted(user_baskets.items()):
        if len(basket) < 2:
            continue
        open_targets = [iid for iid in basket if iid in open_ws_ids]
        if not open_targets:
            continue
        u_full_basket = baskets_full[uid]

        for held_out in open_targets:
            train_items = [iid for iid in basket if iid != held_out]
            if not train_items:
                continue

            # Exact leak-free subtraction of (uid, held_out) from global sufficient statistics
            h_wnorm, h_tcontrib, h_conf = u_full_basket[held_out]
            sq_h = max(0.0, sq_sum_full[held_out] - h_wnorm * h_wnorm)
            conf_h = max(0, conf_count_full[held_out] - (1 if h_conf else 0))
            trend_h = max(0.0, trend_raw_full[held_out] - h_tcontrib)

            # Max trending score after removing (uid, held_out)
            max_trend = trend_h
            for iid_k, tr_v in trend_raw_full.items():
                if iid_k != held_out and tr_v > max_trend:
                    max_trend = tr_v

            valid_pos = [pos_map[iid] for iid in train_items if iid in pos_map]
            if not valid_pos:
                continue
            uvec = emb_matrix[valid_pos].mean(axis=0)
            norm = float(np.linalg.norm(uvec))
            if norm > 0.0:
                uvec = uvec / norm

            seed_weights = {iid: 10.0 for iid in train_items}
            candidates = [iid for iid in all_open_sorted if iid not in seed_weights]
            total_seed_w = sum(seed_weights.values())

            mi_scores: dict[str, dict[str, float]] = {}
            if pooling_mode in {"max", "lse"}:
                mi_scores = retriever.score_candidates_multi_interest(
                    seed_weights, candidates, tau=pooling_tau
                )
            mi_key = "sim_max" if pooling_mode == "max" else "sim_lse"

            hyb_scored: list[tuple[str, float]] = []
            pop_scored: list[tuple[str, float]] = []
            breakdown_by_id: dict[str, dict[str, float]] = {}

            for cid in candidates:
                if pooling_mode in {"max", "lse"}:
                    sem = mi_scores[cid][mi_key]
                else:
                    sem = float(emb_matrix[pos_map[cid]] @ uvec) if cid in pos_map else 0.0
                s_sem_clamped = min(1.0, max(0.0, sem))

                sq_c = sq_h if cid == held_out else sq_sum_full.get(cid, 0.0)
                conf_c = float(conf_h if cid == held_out else conf_count_full.get(cid, 0))
                tr_c = trend_h if cid == held_out else trend_raw_full.get(cid, 0.0)
                s_pop = min(1.0, max(0.0, tr_c / max_trend)) if max_trend > 0.0 else 0.0

                w_sim_sum = 0.0
                for sid, sw in seed_weights.items():
                    key = (cid, sid) if cid < sid else (sid, cid)
                    pw = pair_wsum_full.get(key, 0.0)
                    if cid == held_out and sid in u_full_basket:
                        pw = max(0.0, pw - h_wnorm * u_full_basket[sid][0])
                    if pw > 0.0:
                        sq_s = sq_sum_full.get(sid, 0.0)
                        denom = math.sqrt((sq_c + smoothing) * (sq_s + smoothing))
                        sim = (pw / denom) if denom > 0.0 else 0.0
                        w_sim_sum += sw * sim
                s_cf = min(1.0, max(0.0, w_sim_sum / total_seed_w)) if total_seed_w > 0.0 else 0.0

                w_c, w_cf, w_p = adaptive_weights(conf_c)
                h_score = round(min(1.0, max(0.0, w_c * s_sem_clamped + w_cf * s_cf + w_p * s_pop)), 6)
                hyb_scored.append((cid, h_score))
                pop_scored.append((cid, s_pop))
                breakdown_by_id[cid] = {
                    "s_sem": round(s_sem_clamped, 4),
                    "s_cf": round(s_cf, 4),
                    "s_pop": round(s_pop, 4),
                    "w_content": round(w_c, 3),
                    "w_cf": round(w_cf, 3),
                    "w_pop": round(w_p, 3),
                    "final": round(h_score, 4),
                }

            hyb_scored.sort(key=lambda x: (-x[1], x[0]))
            pop_scored.sort(key=lambda x: (-x[1], x[0]))

            hyb_pre_ids = [cid for cid, _ in hyb_scored]
            pop_pre_ids = [cid for cid, _ in pop_scored]
            hyb_post_top = _apply_mmr_to_ranked(hyb_scored, cat_by_id, embeddings_by_id, limit=len(hyb_scored))

            m_hyb_pre = _binary_metrics_at_rank(hyb_pre_ids, held_out)
            m_hyb_post = _binary_metrics_at_rank(hyb_post_top, held_out)
            m_pop = _binary_metrics_at_rank(pop_pre_ids, held_out)

            user_hyb_pre[uid].append(m_hyb_pre)
            user_hyb_post[uid].append(m_hyb_post)
            user_pop_pre[uid].append(m_pop)
            total_pairs_eval += 1

            if held_out in head_ws_ids:
                user_head_hyb[uid].append(m_hyb_pre["ndcg5"])
                user_head_pop[uid].append(m_pop["ndcg5"])
            else:
                user_tail_hyb[uid].append(m_hyb_pre["ndcg5"])
                user_tail_pop[uid].append(m_pop["ndcg5"])

            # Collect zero-PII miss records (NEVER include uid or email_hash!)
            if m_hyb_pre["rank"] > 5 or (m_hyb_pre["rank"] - m_pop["rank"]) >= 3:
                error_records.append(
                    {
                        "seed_titles": [cat_by_id[s].title for s in train_items if s in cat_by_id],
                        "held_out_title": cat_by_id[held_out].title,
                        "is_long_tail": held_out not in head_ws_ids,
                        "predicted_rank": int(m_hyb_pre["rank"]),
                        "popularity_rank": int(m_pop["rank"]),
                        "rank_delta_vs_pop": int(m_hyb_pre["rank"] - m_pop["rank"]),
                        "score_breakdown": breakdown_by_id[held_out],
                        "top_3_predicted_titles": [cat_by_id[cid].title for cid in hyb_pre_ids[:3]],
                    }
                )

    users_sorted = sorted(user_hyb_pre.keys())

    def _macro_list(bucket: dict[str, list[dict[str, float]]], key: str) -> list[float]:
        return [float(np.mean([row[key] for row in bucket[u]])) for u in users_sorted]

    hyb_pre_hr3 = _macro_list(user_hyb_pre, "hr3")
    hyb_pre_hr5 = _macro_list(user_hyb_pre, "hr5")
    hyb_pre_ndcg5 = _macro_list(user_hyb_pre, "ndcg5")
    hyb_pre_mrr = _macro_list(user_hyb_pre, "mrr")

    hyb_post_hr3 = _macro_list(user_hyb_post, "hr3")
    hyb_post_hr5 = _macro_list(user_hyb_post, "hr5")
    hyb_post_ndcg5 = _macro_list(user_hyb_post, "ndcg5")
    hyb_post_mrr = _macro_list(user_hyb_post, "mrr")

    pop_hr3 = _macro_list(user_pop_pre, "hr3")
    pop_hr5 = _macro_list(user_pop_pre, "hr5")
    pop_ndcg5 = _macro_list(user_pop_pre, "ndcg5")
    pop_mrr = _macro_list(user_pop_pre, "mrr")

    head_users = sorted(user_head_hyb.keys())
    tail_users = sorted(user_tail_hyb.keys())
    head_hyb_vals = [float(np.mean(user_head_hyb[u])) for u in head_users]
    head_pop_vals = [float(np.mean(user_head_pop[u])) for u in head_users]
    tail_hyb_vals = [float(np.mean(user_tail_hyb[u])) for u in tail_users]
    tail_pop_vals = [float(np.mean(user_tail_pop[u])) for u in tail_users]

    # Sort worst 15 misses (rank worst / delta worst first)
    worst_misses = sorted(
        error_records,
        key=lambda r: (-r["rank_delta_vs_pop"], -r["predicted_rank"], r["held_out_title"]),
    )[:15]

    slice_a = {
        "evaluated_users": len(users_sorted),
        "evaluated_user_item_pairs": total_pairs_eval,
        "head_top_5_titles": [cat_by_id[i].title for i in sorted(head_ws_ids)],
        "popularity_baseline": {
            "hr3": bootstrap_ci(pop_hr3, n_samples=n_bootstrap, seed=seed),
            "hr5": bootstrap_ci(pop_hr5, n_samples=n_bootstrap, seed=seed),
            "ndcg5": bootstrap_ci(pop_ndcg5, n_samples=n_bootstrap, seed=seed),
            "mrr": bootstrap_ci(pop_mrr, n_samples=n_bootstrap, seed=seed),
            "head_ndcg5": bootstrap_ci(head_pop_vals, n_samples=n_bootstrap, seed=seed),
            "long_tail_ndcg5": bootstrap_ci(tail_pop_vals, n_samples=n_bootstrap, seed=seed),
        },
        "hybrid_pre_mmr": {
            "hr3": bootstrap_ci(hyb_pre_hr3, n_samples=n_bootstrap, seed=seed),
            "hr5": bootstrap_ci(hyb_pre_hr5, n_samples=n_bootstrap, seed=seed),
            "ndcg5": bootstrap_ci(hyb_pre_ndcg5, n_samples=n_bootstrap, seed=seed),
            "mrr": bootstrap_ci(hyb_pre_mrr, n_samples=n_bootstrap, seed=seed),
            "head_ndcg5": bootstrap_ci(head_hyb_vals, n_samples=n_bootstrap, seed=seed),
            "long_tail_ndcg5": bootstrap_ci(tail_hyb_vals, n_samples=n_bootstrap, seed=seed),
            "p_value_ndcg5_vs_pop": paired_bootstrap_pvalue(hyb_pre_ndcg5, pop_ndcg5, n_samples=n_bootstrap, seed=seed),
            "p_value_hr5_vs_pop": paired_bootstrap_pvalue(hyb_pre_hr5, pop_hr5, n_samples=n_bootstrap, seed=seed),
        },
        "hybrid_post_mmr": {
            "hr3": bootstrap_ci(hyb_post_hr3, n_samples=n_bootstrap, seed=seed),
            "hr5": bootstrap_ci(hyb_post_hr5, n_samples=n_bootstrap, seed=seed),
            "ndcg5": bootstrap_ci(hyb_post_ndcg5, n_samples=n_bootstrap, seed=seed),
            "mrr": bootstrap_ci(hyb_post_mrr, n_samples=n_bootstrap, seed=seed),
            "p_value_ndcg5_vs_pop": paired_bootstrap_pvalue(hyb_post_ndcg5, pop_ndcg5, n_samples=n_bootstrap, seed=seed),
            "p_value_hr5_vs_pop": paired_bootstrap_pvalue(hyb_post_hr5, pop_hr5, n_samples=n_bootstrap, seed=seed),
        },
    }
    return slice_a, worst_misses


def _score_slice_b_zeroclick(
    catalog: list[CatalogItem],
    retriever: SemanticRetriever,
    embedder: SentenceTransformerEmbedder | None,
    interactions_df: pd.DataFrame,
    user_csv_path: Path,
    *,
    now: datetime,
    n_bootstrap: int = 1000,
    seed: int = 42,
    profile: str = "fast",
    bm25: Any | None = None,
    use_bm25: bool = False,
) -> dict[str, Any]:
    """Slice B: Zero-Click Profile Eval (User.csv attributes ONLY, no history)."""
    if not user_csv_path.exists() or embedder is None:
        return {"evaluated_users": 0, "skipped_reason": "missing User.csv or --no-embedder"}

    open_ws_ids = {
        i.item_id
        for i in catalog
        if i.vertical == Vertical.WORKSHOP
        and i.is_active
        and i.registration_status != RegistrationStatus.CLOSED
        and (i.seats_remaining is None or i.seats_remaining > 0)
        and not _is_expired_closed(i, now)
    }

    users_df = pd.read_csv(user_csv_path, dtype=str, keep_default_na=False)
    profile_by_uid: dict[str, dict[str, str]] = {}
    email_to_sid: dict[str, str] = {}
    for _, row in users_df.iterrows():
        sid = row.get("shaastra_id_hash", "").strip()
        eh = row.get("email_hash", "").strip()
        spec = row.get("specialization", "").strip()
        course = row.get("course", "").strip()
        prof = row.get("profession", "").strip()
        yog = row.get("yearOfGraduation", "").strip()
        if not sid:
            continue
        if eh:
            email_to_sid[eh] = sid
        if any((spec, course, prof, yog)):
            profile_by_uid[sid] = {
                "specialization": spec,
                "course": course,
                "profession": prof,
                "yearOfGraduation": yog,
                "class": row.get("class", "").strip(),
            }

    conf = interactions_df[
        (interactions_df["is_confirmed_ownership"] == True)  # noqa: E712
        & (interactions_df["source_table"].isin(["WorkshopPurchaseItem", "UnstopRegistration"]))
        & (interactions_df["item_id"].isin(open_ws_ids))
    ].copy()
    conf["resolved_uid"] = conf["user_id"].map(lambda u: email_to_sid.get(u, u))
    conf = conf.drop_duplicates(subset=["resolved_uid", "item_id"])

    # Global popularity counts over open workshops (subtract uid's own rows per user for LOO)
    cat_by_id = {i.item_id: i for i in catalog}
    pop_counts_global = Counter(conf["item_id"].astype(str))
    user_targets = conf.groupby("resolved_uid")["item_id"].apply(set).to_dict()

    hyb_hr5: list[float] = []
    hyb_ndcg5: list[float] = []
    hyb_rec5: list[float] = []
    hyb_mrr: list[float] = []
    pop_hr5: list[float] = []
    pop_ndcg5: list[float] = []
    pop_rec5: list[float] = []
    pop_mrr: list[float] = []

    for uid, targets in sorted(user_targets.items()):
        prof = profile_by_uid.get(uid)
        if not prof or not targets:
            continue
        role = map_user_class_to_role(prof["class"] or None)
        is_max = profile == "max"
        uvec, mode = retriever.build_user_vector(
            embedder=embedder,
            interests=(),
            role=role.value,
            specialization=prof["specialization"] or None,
            course=prof["course"] or None,
            profession=prof["profession"] or None,
            user_class=prof["class"] or None,
            year_of_graduation=prof["yearOfGraduation"] or None,
            interactions=(),
            use_query_prefix=is_max,
            use_normalized_profile=is_max,
        )
        if uvec is None or mode != "zero_click_profile":
            continue

        # Leave-one-user-out popularity counts & school guardrail
        loo_counts = {
            iid: max(0, pop_counts_global.get(iid, 0) - (1 if iid in targets else 0))
            for iid in open_ws_ids
        }
        max_pop = max(loo_counts.values(), default=1) or 1
        allowed_open = {
            iid
            for iid in open_ws_ids
            if not (
                role in {Role.COLLEGE_STUDENT, Role.INDUSTRY}
                and cat_by_id[iid].audience.value == "school"
            )
        }
        pop_order_loo = sorted(allowed_open, key=lambda iid: (-loo_counts.get(iid, 0), iid))
        loo_cf = CFArtifacts(
            cooccurrence={},
            item_stats={
                iid: {
                    "confirmed_unique_users": float(loo_counts.get(iid, 0)),
                    "trending_score": float(loo_counts.get(iid, 0) / max_pop),
                }
                for iid in open_ws_ids
            },
        )
        scorer = HybridScorer(loo_cf)

        # Hide all interactions & enforce basic audience guardrail
        hits = retriever.search(uvec, verticals={Vertical.WORKSHOP})
        filtered_hits = [(item, float(sem)) for item, sem in hits if item.item_id in allowed_open]
        if is_max and use_bm25 and bm25 is not None and filtered_hits:
            from src.etl.normalize_profile import normalize_user_profile
            from src.models.bm25_retriever import rrf_fuse, scores_to_ranks

            norm = normalize_user_profile(
                specialization=prof["specialization"] or None,
                course=prof["course"] or None,
                profession=prof["profession"] or None,
                user_class=prof["class"] or None,
                year_of_graduation=prof["yearOfGraduation"] or None,
            )
            q_text = " ".join(
                p for p in (norm.query_text, prof["specialization"], prof["course"], prof["profession"]) if p
            )
            cand_ids = [item.item_id for item, _ in filtered_hits]
            bm25_scores = bm25.score_query(q_text, cand_ids)
            if any(v > 0.0 for v in bm25_scores.values()):
                dense_scores = {item.item_id: sem for item, sem in filtered_hits}
                fused = rrf_fuse(
                    scores_to_ranks(dense_scores, drop_zero=False),
                    scores_to_ranks(bm25_scores, drop_zero=True),
                    k=60,
                )
                max_rrf = max(fused.values(), default=1.0) or 1.0
                filtered_hits = [
                    (item, 0.75 * max(0.0, sem) + 0.25 * (fused.get(item.item_id, 0.0) / max_rrf))
                    for item, sem in filtered_hits
                ]

        scored: list[tuple[str, float]] = []
        for item, sem in filtered_hits:
            h_score = scorer.score_item(item.item_id, semantic_score=sem, seed_item_weights={})
            scored.append((item.item_id, h_score))
        scored.sort(key=lambda x: (-x[1], x[0]))
        hyb_ranked = [iid for iid, _ in scored]

        mh = _set_metrics_at_5(hyb_ranked, targets)
        mp = _set_metrics_at_5(pop_order_loo, targets)
        hyb_hr5.append(mh["hr5"])
        hyb_ndcg5.append(mh["ndcg5"])
        hyb_rec5.append(mh["recall5"])
        hyb_mrr.append(mh["mrr"])
        pop_hr5.append(mp["hr5"])
        pop_ndcg5.append(mp["ndcg5"])
        pop_rec5.append(mp["recall5"])
        pop_mrr.append(mp["mrr"])

    return {
        "evaluated_users": len(hyb_hr5),
        "popularity_baseline": {
            "hr5": bootstrap_ci(pop_hr5, n_samples=n_bootstrap, seed=seed),
            "ndcg5": bootstrap_ci(pop_ndcg5, n_samples=n_bootstrap, seed=seed),
            "recall5": bootstrap_ci(pop_rec5, n_samples=n_bootstrap, seed=seed),
            "mrr": bootstrap_ci(pop_mrr, n_samples=n_bootstrap, seed=seed),
        },
        "hybrid_zeroclick": {
            "hr5": bootstrap_ci(hyb_hr5, n_samples=n_bootstrap, seed=seed),
            "ndcg5": bootstrap_ci(hyb_ndcg5, n_samples=n_bootstrap, seed=seed),
            "recall5": bootstrap_ci(hyb_rec5, n_samples=n_bootstrap, seed=seed),
            "mrr": bootstrap_ci(hyb_mrr, n_samples=n_bootstrap, seed=seed),
            "p_value_ndcg5_vs_pop": paired_bootstrap_pvalue(hyb_ndcg5, pop_ndcg5, n_samples=n_bootstrap, seed=seed),
            "p_value_hr5_vs_pop": paired_bootstrap_pvalue(hyb_hr5, pop_hr5, n_samples=n_bootstrap, seed=seed),
        },
    }


def _count_conflicts(
    recs: list[RecommendedItem],
    registered_ids: list[str],
    cat_by_id: dict[str, CatalogItem],
) -> int:
    confirmed = [
        (datetime.fromisoformat(s.start_iso), datetime.fromisoformat(s.end_iso))
        for rid in registered_ids
        if rid in cat_by_id
        for s in cat_by_id[rid].sessions
    ]
    conflicts = 0
    for rec in recs:
        for s in rec.available_sessions:
            ss = datetime.fromisoformat(s.start_iso)
            se = datetime.fromisoformat(s.end_iso)
            if any(intervals_overlap(ss, se, cs, ce) for cs, ce in confirmed):
                conflicts += 1
    return conflicts


def _score_slice_c_graded_personas(
    service: RecommendationService,
    personas_path: Path,
    *,
    now: datetime,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Slice C: Cross-Vertical Graded Benchmark over frozen graded_personas.json."""
    personas = json.loads(personas_path.read_text(encoding="utf-8"))
    cat_by_id = service.catalog_by_id

    ws_ndcg: list[float] = []
    ws_p3: list[float] = []
    ev_ndcg: list[float] = []
    ev_p3: list[float] = []
    ioh_ndcg: list[float] = []
    ioh_p3: list[float] = []

    recommended_ids: set[str] = set()
    strategy_counts: Counter[str] = Counter()
    total_conflicts = 0
    total_recs = 0
    leakage_count = 0

    for p in personas:
        req = HomeRecommendRequest.model_validate(p["request"])
        resp = service.recommend_home(req, now=now)
        strategy_counts[resp.strategy] += 1

        all_recs = resp.rails.workshops + resp.rails.events + resp.rails.ioh_labs
        total_recs += len(all_recs)
        total_conflicts += _count_conflicts(all_recs, req.registered_item_ids, cat_by_id)
        for rec in all_recs:
            recommended_ids.add(rec.item_id)
            ci = cat_by_id.get(rec.item_id)
            if ci is not None and (
                ci.registration_status == RegistrationStatus.CLOSED
                or not ci.is_active
                or _is_expired_closed(ci, now)
            ):
                leakage_count += 1

        ws_ids = [r.item_id for r in resp.rails.workshops]
        ev_ids = [r.item_id for r in resp.rails.events]
        ioh_ids = [r.item_id for r in resp.rails.ioh_labs]

        if p.get("workshop_grades"):
            ws_ndcg.append(_ndcg_at_k_graded(ws_ids, p["workshop_grades"], k=5))
            ws_p3.append(_precision_at_3_graded(ws_ids, p["workshop_grades"]))
        if p.get("event_grades"):
            ev_ndcg.append(_ndcg_at_k_graded(ev_ids, p["event_grades"], k=5))
            ev_p3.append(_precision_at_3_graded(ev_ids, p["event_grades"]))
        if p.get("ioh_grades"):
            ioh_ndcg.append(_ndcg_at_k_graded(ioh_ids, p["ioh_grades"], k=5))
            ioh_p3.append(_precision_at_3_graded(ioh_ids, p["ioh_grades"]))

    eligible_ids = {
        i.item_id
        for i in service.catalog
        if i.vertical in {Vertical.WORKSHOP, Vertical.EVENT, Vertical.IOH}
        and i.is_active
        and i.registration_status != RegistrationStatus.CLOSED
        and (i.seats_remaining is None or i.seats_remaining > 0)
        and not _is_expired_closed(i, now)
    }
    coverage = round(len(recommended_ids & eligible_ids) / len(eligible_ids), 4) if eligible_ids else 0.0
    conflict_rate = round(total_conflicts / total_recs, 4) if total_recs else 0.0

    assert conflict_rate == 0.0, f"Schedule conflict rate must be 0.0%, got {conflict_rate}"
    assert leakage_count == 0, f"Closed/expired leakage must be 0, got {leakage_count}"

    return {
        "persona_count": len(personas),
        "eligible_catalog_count": len(eligible_ids),
        "recommended_unique_items": len(recommended_ids & eligible_ids),
        "catalog_coverage": coverage,
        "schedule_conflict_rate": conflict_rate,
        "closed_or_expired_leakage": leakage_count,
        "strategy_counts": dict(strategy_counts),
        "workshops": {
            "ndcg5": bootstrap_ci(ws_ndcg, n_samples=n_bootstrap, seed=seed),
            "precision_at_3_ge2": bootstrap_ci(ws_p3, n_samples=n_bootstrap, seed=seed),
        },
        "events": {
            "ndcg5": bootstrap_ci(ev_ndcg, n_samples=n_bootstrap, seed=seed),
            "precision_at_3_ge2": bootstrap_ci(ev_p3, n_samples=n_bootstrap, seed=seed),
        },
        "ioh_labs": {
            "ndcg5": bootstrap_ci(ioh_ndcg, n_samples=n_bootstrap, seed=seed),
            "precision_at_3_ge2": bootstrap_ci(ioh_p3, n_samples=n_bootstrap, seed=seed),
        },
    }


def _golden_personas_summary(
    service: RecommendationService,
    *,
    now: datetime,
) -> list[dict[str, Any]]:
    def _find_id(substr: str) -> str | None:
        for item in service.catalog:
            if item.vertical == Vertical.WORKSHOP and substr.lower() in item.title.lower():
                return item.item_id
        return None

    golden: list[tuple[str, HomeRecommendRequest]] = [
        (
            "P1_ScheduleConflict_CS",
            HomeRecommendRequest(
                user_id="gp_p1",
                role=Role.COLLEGE_STUDENT,
                attending_days=["2027-01-06"],
                registered_item_ids=[x for x in [_find_id("ai voice agents")] if x],
                passport_tier_rank=1,
            ),
        ),
        (
            "P2_Outstation_Online",
            HomeRecommendRequest(
                user_id="gp_p2",
                role=Role.COLLEGE_STUDENT,
                attending_days=["2027-01-02", "2027-01-03"],
                registered_item_ids=[x for x in [_find_id("pcb design - 1")] if x],
                passport_tier_rank=1,
            ),
        ),
        (
            "P3_ZeroClick_Biotech",
            HomeRecommendRequest(
                user_id="gp_p3",
                role=Role.COLLEGE_STUDENT,
                specialization="BIOTECHNOLOGY",
                course="B.Tech",
            ),
        ),
        (
            "P4_Missing_Passport",
            HomeRecommendRequest(
                user_id="gp_p4",
                role=Role.COLLEGE_STUDENT,
                registered_item_ids=[x for x in [_find_id("quantum computing")] if x],
                passport_tier_rank=0,
                pending_passport_type=PassportType.SILVER,
            ),
        ),
        (
            "P5_Pending_Combo3",
            HomeRecommendRequest(
                user_id="gp_p5",
                role=Role.COLLEGE_STUDENT,
                passport_tier_rank=1,
                pending_workshop_ids=[x for x in [_find_id("generative ai"), _find_id("iot and arduino")] if x],
                cart_item_ids=[x for x in [_find_id("ev workshop")] if x],
            ),
        ),
        (
            "P6_IOH_School_Accessible",
            HomeRecommendRequest(
                user_id="gp_p6",
                role=Role.SCHOOL_STUDENT,
                registered_item_ids=[x for x in [_find_id("agentic ai")] if x],
                ioh_selected_slot=SelectedSlot.JAN3_FORENOON,
                is_person_with_disability=True,
            ),
        ),
        (
            "P7_Anon_ColdStart",
            HomeRecommendRequest(user_id="gp_p7", role=Role.GENERAL_PUBLIC),
        ),
    ]
    out: list[dict[str, Any]] = []
    for label, req in golden:
        resp = service.recommend_home(req, now=now)
        out.append(
            {
                "persona": label,
                "strategy": resp.strategy,
                "top_workshops": [r.title for r in resp.rails.workshops[:3]],
                "top_events": [r.title for r in resp.rails.events[:3]],
                "top_ioh": [r.title for r in resp.rails.ioh_labs[:3]],
                "upsells": [u.item_id for u in resp.rails.upsells],
            }
        )
    return out


def _append_ablation_log(log_path: Path, row: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    with log_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=ABLATION_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in ABLATION_COLUMNS})


def run_part2_evaluation(
    *,
    tag: str = "part1_baseline",
    profile: str = "fast",
    now_iso: str = DEFAULT_NOW_ISO,
    bootstrap_samples: int = 1000,
    seed: int = 42,
    use_embedder: bool = True,
    skip_log: bool = False,
    catalog_path: Path = settings.catalog_path,
    interactions_path: Path = settings.interactions_path,
    user_csv_path: Path = Path("data/anonymized/User.csv"),
    artifacts_dir: Path = settings.artifacts_dir,
    max_artifacts_dir: Path | None = None,
    personas_path: Path = GRADED_PERSONAS_PATH,
    report_path: Path = REPORT_OUT_PATH,
    ablation_log_path: Path = ABLATION_LOG_PATH,
    model_name: str | None = None,
    embedder_override: Any | None = None,
    retriever_override: SemanticRetriever | None = None,
    bm25_override: Any | None = None,
    use_bm25: bool = False,
    pooling_mode: str = "mean",
    pooling_tau: float = 0.1,
) -> dict[str, Any]:
    eval_now = datetime.fromisoformat(now_iso)
    if eval_now.tzinfo is None:
        eval_now = eval_now.replace(tzinfo=IST)

    catalog = load_catalog(catalog_path)
    idx_dir = (
        max_artifacts_dir
        if (profile == "max" and max_artifacts_dir is not None)
        else (artifacts_dir / "max" if profile == "max" else artifacts_dir)
    )
    retriever = (
        retriever_override
        if retriever_override is not None
        else SemanticRetriever.load(catalog, idx_dir)
    )
    cf = load_cf_artifacts(artifacts_dir)
    fb_path = idx_dir / "fallback_trending.json"
    if not fb_path.exists():
        fb_path = artifacts_dir / "fallback_trending.json"
    fallback = load_fallback_trending(fb_path)
    interactions_df = pd.read_parquet(interactions_path)

    bm25 = bm25_override
    if profile == "max" and bm25 is None and (idx_dir / "bm25_index.pkl").exists():
        from src.models.bm25_retriever import BM25Retriever

        bm25 = BM25Retriever.load(idx_dir / "bm25_index.pkl")

    embedder: Any | None = embedder_override
    if embedder is None and use_embedder:
        use_model = model_name or settings.embedding_model
        meta_path = idx_dir / "model_meta.json"
        if profile == "max" and model_name is None and meta_path.exists():
            use_model = json.loads(meta_path.read_text(encoding="utf-8")).get("model_name", use_model)
        embedder = SentenceTransformerEmbedder(
            model_name=use_model,
            device=resolve_device(),
            use_fp16_on_cuda=(profile == "max"),
            batch_size=16,
        )
        embedder.encode(["warmup"])

    service = RecommendationService(
        catalog=catalog,
        retriever=retriever,
        embedder=embedder,
        fallback_trending=fallback,
        cf_artifacts=cf,
        cache=MemoryCache(),
        retrieval_timeout_seconds=10.0,
        accuracy_profile=profile,
        bm25_retriever=bm25,
        use_bm25=use_bm25,
        pooling_mode=pooling_mode,
        pooling_tau=pooling_tau,
    )

    slice_a, worst_misses = _score_slice_a_all_items_loo(
        catalog,
        retriever,
        interactions_df,
        now=eval_now,
        n_bootstrap=bootstrap_samples,
        seed=seed,
        pooling_mode=(pooling_mode if profile == "max" else "mean"),
        pooling_tau=pooling_tau,
    )
    slice_b = _score_slice_b_zeroclick(
        catalog,
        retriever,
        embedder,
        interactions_df,
        user_csv_path,
        now=eval_now,
        n_bootstrap=bootstrap_samples,
        seed=seed,
        profile=profile,
        bm25=bm25,
        use_bm25=(use_bm25 if profile == "max" else False),
    )
    slice_c = _score_slice_c_graded_personas(
        service, personas_path, now=eval_now, n_bootstrap=bootstrap_samples, seed=seed
    )
    golden = _golden_personas_summary(service, now=eval_now)

    report = {
        "timestamp_iso": datetime.now(IST).isoformat(),
        "eval_now_iso": eval_now.isoformat(),
        "experiment_tag": tag,
        "profile": profile,
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "slice_a_warm_workshops_loo": slice_a,
        "slice_b_zero_click_profile": slice_b,
        "slice_c_graded_benchmark": slice_c,
        "slice_d_error_analysis": {
            "worst_15_misses": worst_misses,
            "golden_personas": golden,
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not skip_log:
        zc_h = slice_b.get("hybrid_zeroclick", {})
        log_row = {
            "timestamp_iso": report["timestamp_iso"],
            "experiment_tag": tag,
            "profile": profile,
            "warm_hr5_pre": slice_a["hybrid_pre_mmr"]["hr5"]["mean"],
            "warm_ndcg5_pre": slice_a["hybrid_pre_mmr"]["ndcg5"]["mean"],
            "warm_hr5_post": slice_a["hybrid_post_mmr"]["hr5"]["mean"],
            "warm_ndcg5_post": slice_a["hybrid_post_mmr"]["ndcg5"]["mean"],
            "warm_tail_ndcg5": slice_a["hybrid_pre_mmr"]["long_tail_ndcg5"]["mean"],
            "warm_mrr": slice_a["hybrid_pre_mmr"]["mrr"]["mean"],
            "zeroclick_hr5": zc_h.get("hr5", {}).get("mean", 0.0),
            "zeroclick_ndcg5": zc_h.get("ndcg5", {}).get("mean", 0.0),
            "graded_ws_ndcg5": slice_c["workshops"]["ndcg5"]["mean"],
            "graded_ev_ndcg5": slice_c["events"]["ndcg5"]["mean"],
            "graded_ioh_ndcg5": slice_c["ioh_labs"]["ndcg5"]["mean"],
            "coverage": slice_c["catalog_coverage"],
            "conflict_rate": slice_c["schedule_conflict_rate"],
            "leakage": slice_c["closed_or_expired_leakage"],
        }
        _append_ablation_log(ablation_log_path, log_row)

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Part 2 multi-slice evaluation harness.")
    parser.add_argument("--tag", default="part1_baseline")
    parser.add_argument("--profile", choices=["fast", "max"], default=settings.accuracy_profile)
    parser.add_argument("--now", default=DEFAULT_NOW_ISO)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-embedder", action="store_true")
    parser.add_argument("--skip-log", action="store_true")
    parser.add_argument("--max-artifacts-dir", type=Path, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--use-bm25", action="store_true")
    parser.add_argument("--pooling", choices=["mean", "max", "lse"], default="mean")
    parser.add_argument("--tau", type=float, default=0.1)
    args = parser.parse_args(argv)

    report = run_part2_evaluation(
        tag=args.tag,
        profile=args.profile,
        now_iso=args.now,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        use_embedder=not args.no_embedder,
        skip_log=args.skip_log,
        max_artifacts_dir=args.max_artifacts_dir,
        model_name=args.model,
        use_bm25=args.use_bm25,
        pooling_mode=args.pooling,
        pooling_tau=args.tau,
    )

    sa = report["slice_a_warm_workshops_loo"]
    sb = report["slice_b_zero_click_profile"]
    sc = report["slice_c_graded_benchmark"]
    sd = report["slice_d_error_analysis"]

    def _fmt(ci: dict[str, float]) -> str:
        return f"{ci['mean']:.4f} [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]"

    print(f"=== Part 2 Evaluation: tag={args.tag}, profile={args.profile} ===")
    print(f"Slice A (All-Items LOO, users={sa['evaluated_users']}, pairs={sa['evaluated_user_item_pairs']}):")
    print(f"  Pop  HR@3={_fmt(sa['popularity_baseline']['hr3'])}  HR@5={_fmt(sa['popularity_baseline']['hr5'])}  NDCG@5={_fmt(sa['popularity_baseline']['ndcg5'])}  MRR={_fmt(sa['popularity_baseline']['mrr'])}")
    print(f"  Pre  HR@3={_fmt(sa['hybrid_pre_mmr']['hr3'])}  HR@5={_fmt(sa['hybrid_pre_mmr']['hr5'])}  NDCG@5={_fmt(sa['hybrid_pre_mmr']['ndcg5'])}  MRR={_fmt(sa['hybrid_pre_mmr']['mrr'])}  (p_ndcg={sa['hybrid_pre_mmr']['p_value_ndcg5_vs_pop']})")
    print(f"  Post HR@3={_fmt(sa['hybrid_post_mmr']['hr3'])}  HR@5={_fmt(sa['hybrid_post_mmr']['hr5'])}  NDCG@5={_fmt(sa['hybrid_post_mmr']['ndcg5'])}  MRR={_fmt(sa['hybrid_post_mmr']['mrr'])}  (p_ndcg={sa['hybrid_post_mmr']['p_value_ndcg5_vs_pop']})")
    print(f"  Head NDCG@5: Hyb={_fmt(sa['hybrid_pre_mmr']['head_ndcg5'])} vs Pop={_fmt(sa['popularity_baseline']['head_ndcg5'])}")
    print(f"  Tail NDCG@5: Hyb={_fmt(sa['hybrid_pre_mmr']['long_tail_ndcg5'])} vs Pop={_fmt(sa['popularity_baseline']['long_tail_ndcg5'])}")
    if sb.get("evaluated_users", 0) > 0:
        print(f"Slice B (Zero-Click Profile, users={sb['evaluated_users']}):")
        print(f"  Pop  HR@5={_fmt(sb['popularity_baseline']['hr5'])}  NDCG@5={_fmt(sb['popularity_baseline']['ndcg5'])}  Recall@5={_fmt(sb['popularity_baseline']['recall5'])}  MRR={_fmt(sb['popularity_baseline']['mrr'])}")
        print(f"  Hyb  HR@5={_fmt(sb['hybrid_zeroclick']['hr5'])}  NDCG@5={_fmt(sb['hybrid_zeroclick']['ndcg5'])}  Recall@5={_fmt(sb['hybrid_zeroclick']['recall5'])}  MRR={_fmt(sb['hybrid_zeroclick']['mrr'])}  (p_ndcg={sb['hybrid_zeroclick']['p_value_ndcg5_vs_pop']})")
    print(f"Slice C (Graded Personas, n={sc['persona_count']}):")
    print(f"  Workshops: NDCG@5={_fmt(sc['workshops']['ndcg5'])}  P@3(>=2)={_fmt(sc['workshops']['precision_at_3_ge2'])}")
    print(f"  Events:    NDCG@5={_fmt(sc['events']['ndcg5'])}  P@3(>=2)={_fmt(sc['events']['precision_at_3_ge2'])}")
    print(f"  IOH Labs:  NDCG@5={_fmt(sc['ioh_labs']['ndcg5'])}  P@3(>=2)={_fmt(sc['ioh_labs']['precision_at_3_ge2'])}")
    print(f"  Coverage={sc['catalog_coverage']:.2%} ({sc['recommended_unique_items']}/{sc['eligible_catalog_count']}) | Conflict={sc['schedule_conflict_rate']:.2%} | Leakage={sc['closed_or_expired_leakage']} | Strategies={sc.get('strategy_counts', {})}")
    print("Slice D — Top 5 Worst Misses (zero PII):")
    for idx, miss in enumerate(sd["worst_15_misses"][:5], start=1):
        print(
            f"  {idx}. held_out={miss['held_out_title']!r} rank={miss['predicted_rank']} "
            f"(pop_rank={miss['popularity_rank']}) seeds={miss['seed_titles']} "
            f"scores={miss['score_breakdown']} top3={miss['top_3_predicted_titles']}"
        )
    print(f"Saved -> {REPORT_OUT_PATH}" + ("" if args.skip_log else f" and {ABLATION_LOG_PATH}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
