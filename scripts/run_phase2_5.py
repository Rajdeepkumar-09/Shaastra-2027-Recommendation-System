"""Phase 2.5 Full-Catalog Cross-Encoder Ablation Runner (`MODELING_AND_RANKING_SPEC.md`).

Steps:
  1. Re-saves `data/artifacts/max/cf_models.npz` with `dtype=str` (`allow_pickle=False`)
     using the cleaned Phase 2.4 matrix builder (`RECENCY_DECAY_LAMBDA_DAYS` + active PPMI).
  2. Runs & logs all requested experiments to `data/artifacts/ablation_log.csv`:
       - `p24_gated_priors`    : Phase 2.4 winner (`RP3beta`) with `w_prior` gated to zero-click only
       - `p25_ce_v2_m3_only`   : `BAAI/bge-reranker-v2-m3` replacing dense bi-encoder score
       - `p25_ce_v2_m3_blend`  : `v2-m3` blended with `bge-large` + BM25 + `RP3beta` + gated priors (tuned `w_ce`)
       - `p25_ce_large_blend`  : `BAAI/bge-reranker-large` blend (skipped cleanly if OOM/unavailable)
  3. Measures peak CUDA VRAM (MB) with `bge-large-en-v1.5` + `bge-reranker-v2-m3` loaded together,
     plus average per-request CE latency (ms) and persists `data/artifacts/max/ce_scores_cache.json`.
"""

from __future__ import annotations

import gc
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.evaluate_part2 import (
    ABLATION_LOG_PATH,
    DEFAULT_NOW_ISO,
    GRADED_PERSONAS_PATH,
    _append_ablation_log,
    _apply_mmr_to_ranked,
    _binary_metrics_at_rank,
    _compute_head_workshop_ids,
    _golden_personas_summary,
    _is_expired_closed,
    _score_slice_c_graded_personas,
    _set_metrics_at_5,
    bootstrap_ci,
    paired_bootstrap_pvalue,
)
from src.config import IST, RECENCY_DECAY_LAMBDA_DAYS, resolve_device, settings
from src.etl.enrich_catalog import load_enriched_catalog
from src.etl.normalize_profile import normalize_user_profile
from src.models.bm25_retriever import BM25Retriever, rrf_fuse, scores_to_ranks
from src.models.build_cf import (
    build_interaction_matrix,
    fit_ease,
    fit_ppmi,
    fit_rp3beta,
    fit_weighted_cosine,
    save_max_cf_models,
)
from src.models.build_index import load_catalog
from src.models.embedder import SentenceTransformerEmbedder
from src.models.priors import (
    DemographicPriors,
    build_user_norm_map,
    fit_demographic_priors,
    fit_priors_from_counts,
)
from src.models.reranker_ce import DEFAULT_CE_CACHE_PATH, DEFAULT_CE_MODEL, CrossEncoderReranker, build_user_card
from src.models.retriever import SemanticRetriever
from src.ranking.pipeline import RecommendationService
from src.ranking.scorer import (
    load_cf_artifacts,
    load_max_cf_artifacts,
    log1p_norm,
    score_calibrated_pool,
)
from src.schemas.catalog import CatalogItem
from src.schemas.common import RegistrationStatus, Role, Vertical, map_user_class_to_role
from src.services.cache import MemoryCache, load_fallback_trending

MAX_DIR = Path("data/artifacts/max")
OUT_JSON = Path("data/artifacts/phase2_5_ablation.json")


def _rebuild_clean_cf_models(
    interactions_df: pd.DataFrame,
    users_df: pd.DataFrame,
    ws_ids: set[str],
    eval_now: datetime,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, dict[str, Any]]:
    """Rebuild `cf_models.npz` with `dtype=str` (`allow_pickle=False`) using clean Phase 2.4 builders."""
    item_ids, user_ids, X_full, conf_cnt, tot_cnt, tr_raw = build_interaction_matrix(
        interactions_df, pending_weight=0.5, now=eval_now, allowed_item_ids=ws_ids
    )
    meta_path = MAX_DIR / "cf_models.npz"
    ease_lam, rp3_alpha, rp3_beta = 25.0, 1.0, 0.4
    if meta_path.exists():
        try:
            old = np.load(meta_path, allow_pickle=True)
            m = json.loads(str(old["meta_json"].tolist()[0]))
            ease_lam = float(m.get("ease_lambda", ease_lam))
            rp3_alpha = float(m.get("rp3_alpha", rp3_alpha))
            rp3_beta = float(m.get("rp3_beta", rp3_beta))
        except Exception:
            pass

    meta = {
        "ease_lambda": ease_lam,
        "rp3_alpha": rp3_alpha,
        "rp3_beta": rp3_beta,
        "ppmi_min_count": 2,
    }
    save_max_cf_models(
        meta_path,
        item_ids=item_ids,
        ease=fit_ease(X_full, reg_lambda=ease_lam),
        rp3beta=fit_rp3beta(X_full, alpha=rp3_alpha, beta=rp3_beta),
        ppmi=fit_ppmi(X_full, min_count=2),
        cosine=fit_weighted_cosine(X_full, smoothing=1.0),
        confirmed_counts=conf_cnt,
        total_counts=tot_cnt,
        trending_raw=tr_raw,
        meta=meta,
    )
    # Compute per-edge trend_contrib for exact LOO
    u_pos = {u: idx for idx, u in enumerate(user_ids)}
    i_pos = {i: idx for idx, i in enumerate(item_ids)}
    trend_contrib = np.zeros_like(X_full, dtype=np.float64)

    df_np = interactions_df[
        (interactions_df["source_table"] != "Passport") & (interactions_df["item_id"].isin(ws_ids))
    ].copy()
    df_np["weight"] = df_np["weight"].astype(float)
    df_np["is_confirmed_ownership"] = df_np["is_confirmed_ownership"].astype(bool)

    def _ts_epoch(raw: Any) -> float:
        s = str(raw or "").strip()
        if not s or s.lower() in {"nan", "null", "none", "nat"}:
            return float("-inf")
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            return (dt if dt.tzinfo is not None else dt.replace(tzinfo=IST)).timestamp()
        except ValueError:
            return float("-inf")

    df_np["_ts_sort"] = df_np["timestamp_iso"].map(_ts_epoch) if "timestamp_iso" in df_np.columns else float("-inf")
    df_np = df_np.sort_values(
        by=["user_id", "item_id", "weight", "is_confirmed_ownership", "_ts_sort"],
        ascending=[True, True, False, False, False],
    ).drop_duplicates(subset=["user_id", "item_id"], keep="first")

    now_ts = eval_now.timestamp()
    for _, row in df_np.iterrows():
        uid, iid = str(row["user_id"]), str(row["item_id"])
        if uid not in u_pos or iid not in i_pos:
            continue
        ts_val = float(row["_ts_sort"])
        age_days = max((now_ts - ts_val) / 86400.0, 0.0) if ts_val != float("-inf") else 0.0
        trend_contrib[u_pos[uid], i_pos[iid]] = float(row["weight"]) * math.exp(-RECENCY_DECAY_LAMBDA_DAYS * age_days)

    return item_ids, user_ids, X_full, trend_contrib, meta


def _eval_slice_a(
    catalog: list[CatalogItem],
    retriever: SemanticRetriever,
    enriched_by_id: dict[str, Any],
    item_ids: list[str],
    user_ids: list[str],
    X_full: np.ndarray,
    trend_contrib: np.ndarray,
    eval_pairs: list[tuple[str, str, list[str]]],
    open_ws_ids: set[str],
    head_ws_ids: set[str],
    *,
    rp3_alpha: float,
    rp3_beta: float,
    reranker: CrossEncoderReranker | None = None,
    ce_mode: str = "blend",
    w_ce: float = 0.35,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], list[float], list[float]]:
    cat_by_id = {i.item_id: i for i in catalog}
    embeddings_by_id = {item.item_id: retriever.embeddings[pos] for pos, item in enumerate(retriever.items)}
    u_pos = {u: idx for idx, u in enumerate(user_ids)}
    i_pos = {i: idx for idx, i in enumerate(item_ids)}
    all_open = sorted(open_ws_ids)

    u_pre: dict[str, list[dict[str, float]]] = defaultdict(list)
    u_post: dict[str, list[dict[str, float]]] = defaultdict(list)
    u_pop: dict[str, list[dict[str, float]]] = defaultdict(list)
    u_tail: dict[str, list[float]] = defaultdict(list)

    for uid, held_out, train_items in eval_pairs:
        ui, hi = u_pos[uid], i_pos[held_out]
        X_loo = X_full.copy()
        t_loo = trend_contrib.copy()
        X_loo[ui, hi] = 0.0
        t_loo[ui, hi] = 0.0

        W = fit_rp3beta(X_loo, alpha=rp3_alpha, beta=rp3_beta)
        tr_sum = t_loo.sum(axis=0)
        max_tr = float(tr_sum.max()) if tr_sum.size else 1.0

        seed_w = {iid: 10.0 for iid in train_items}
        cands = [iid for iid in all_open if iid not in seed_w]
        mi = retriever.score_candidates_multi_interest(seed_w, cands, tau=0.2)
        sem_list = [mi[cid]["sim_lse"] for cid in cands]

        valid_seeds = [(i_pos[sid], w) for sid, w in seed_w.items() if sid in i_pos]
        total_sw = sum(w for _, w in valid_seeds) or 1.0
        cf_vec = np.zeros(len(item_ids), dtype=np.float64)
        for sp, sw in valid_seeds:
            cf_vec += (sw / total_sw) * W[sp]
        cf_list = [float(cf_vec[i_pos[cid]]) if cid in i_pos else 0.0 for cid in cands]
        pop_list = [
            log1p_norm(float(tr_sum[i_pos[cid]]), max_tr) if cid in i_pos else 0.0 for cid in cands
        ]
        raw_pop_list = [float(tr_sum[i_pos[cid]] / max_tr) if (cid in i_pos and max_tr > 0) else 0.0 for cid in cands]

        if reranker is not None:
            seed_objs = [cat_by_id[s] for s in train_items if s in cat_by_id]
            user_card = build_user_card(seed_items=seed_objs, enriched_by_id=enriched_by_id)
            ce_raw, ce_cal = reranker.score_candidates(
                user_card, [cat_by_id[c] for c in cands], enriched_by_id
            )
            if ce_mode == "only":
                cal_map = score_calibrated_pool(
                    cands, [ce_raw[c] for c in cands], cf_scores=cf_list, pop_scores=pop_list, has_seeds=True
                )
            else:
                base_map = score_calibrated_pool(
                    cands, sem_list, cf_scores=cf_list, pop_scores=pop_list, has_seeds=True
                )
                cal_map = {
                    c: (1.0 - w_ce) * base_map[c] + w_ce * ce_cal[c] for c in cands
                }
        else:
            cal_map = score_calibrated_pool(
                cands, sem_list, cf_scores=cf_list, pop_scores=pop_list, has_seeds=True
            )

        hyb_scored = sorted(((c, cal_map[c]) for c in cands), key=lambda x: (-x[1], x[0]))
        pop_scored = sorted(((c, raw_pop_list[idx]) for idx, c in enumerate(cands)), key=lambda x: (-x[1], x[0]))
        hyb_post = _apply_mmr_to_ranked(hyb_scored, cat_by_id, embeddings_by_id, limit=len(hyb_scored))

        m_pre = _binary_metrics_at_rank([c for c, _ in hyb_scored], held_out)
        m_post = _binary_metrics_at_rank(hyb_post, held_out)
        m_p = _binary_metrics_at_rank([c for c, _ in pop_scored], held_out)
        u_pre[uid].append(m_pre)
        u_post[uid].append(m_post)
        u_pop[uid].append(m_p)
        if held_out not in head_ws_ids:
            u_tail[uid].append(m_pre["ndcg5"])

    users = sorted(u_pre.keys())
    pre_ndcg = [float(np.mean([r["ndcg5"] for r in u_pre[u]])) for u in users]
    pre_hr5 = [float(np.mean([r["hr5"] for r in u_pre[u]])) for u in users]
    pre_mrr = [float(np.mean([r["mrr"] for r in u_pre[u]])) for u in users]
    post_ndcg = [float(np.mean([r["ndcg5"] for r in u_post[u]])) for u in users]
    post_hr5 = [float(np.mean([r["hr5"] for r in u_post[u]])) for u in users]
    pop_ndcg = [float(np.mean([r["ndcg5"] for r in u_pop[u]])) for u in users]
    tail_ndcg = [float(np.mean(u_tail[u])) for u in sorted(u_tail.keys())]
    return (
        {
            "hr5_pre": bootstrap_ci(pre_hr5, n_samples=n_bootstrap, seed=seed),
            "ndcg5_pre": bootstrap_ci(pre_ndcg, n_samples=n_bootstrap, seed=seed),
            "hr5_post": bootstrap_ci(post_hr5, n_samples=n_bootstrap, seed=seed),
            "ndcg5_post": bootstrap_ci(post_ndcg, n_samples=n_bootstrap, seed=seed),
            "mrr_pre": bootstrap_ci(pre_mrr, n_samples=n_bootstrap, seed=seed),
            "tail_ndcg5": bootstrap_ci(tail_ndcg, n_samples=n_bootstrap, seed=seed),
            "p_ndcg_vs_pop": paired_bootstrap_pvalue(pre_ndcg, pop_ndcg, n_samples=n_bootstrap, seed=seed),
        },
        pre_ndcg,
        post_ndcg,
    )


def _eval_slice_b(
    catalog: list[CatalogItem],
    retriever: SemanticRetriever,
    embedder: SentenceTransformerEmbedder,
    bm25: BM25Retriever,
    enriched_by_id: dict[str, Any],
    interactions_df: pd.DataFrame,
    users_df: pd.DataFrame,
    *,
    now: datetime,
    reranker: CrossEncoderReranker | None = None,
    ce_mode: str = "blend",
    w_ce: float = 0.35,
    w_prior: float = 0.25,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], list[float]]:
    cat_by_id = {i.item_id: i for i in catalog}
    open_ws_ids = sorted(
        i.item_id
        for i in catalog
        if i.vertical == Vertical.WORKSHOP
        and i.is_active
        and i.registration_status != RegistrationStatus.CLOSED
        and (i.seats_remaining is None or i.seats_remaining > 0)
        and not _is_expired_closed(i, now)
    )
    open_ws_set = set(open_ws_ids)
    norm_by_sid, email_to_sid = build_user_norm_map(users_df)

    profile_by_uid: dict[str, dict[str, str]] = {}
    for _, row in users_df.iterrows():
        sid = str(row.get("shaastra_id_hash", "")).strip()
        spec = str(row.get("specialization", "")).strip()
        course = str(row.get("course", "")).strip()
        prof = str(row.get("profession", "")).strip()
        yog = str(row.get("yearOfGraduation", "")).strip()
        if sid and any((spec, course, prof, yog)):
            profile_by_uid[sid] = {
                "specialization": spec,
                "course": course,
                "profession": prof,
                "yearOfGraduation": yog,
                "class": str(row.get("class", "")).strip(),
                "schoolClass": str(row.get("schoolClass", "")).strip(),
            }

    conf = interactions_df[
        (interactions_df["is_confirmed_ownership"] == True)  # noqa: E712
        & (interactions_df["source_table"].isin(["WorkshopPurchaseItem", "UnstopRegistration"]))
        & (interactions_df["item_id"].isin(open_ws_set))
    ].copy()
    conf["resolved_uid"] = conf["user_id"].astype(str).map(lambda u: email_to_sid.get(u, u))
    conf = conf.drop_duplicates(subset=["resolved_uid", "item_id"])

    global_counts: Counter[str] = Counter()
    branch_counts: dict[str, Counter[str]] = defaultdict(Counter)
    bt_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for uid, iid in zip(conf["resolved_uid"].astype(str), conf["item_id"].astype(str)):
        global_counts[iid] += 1
        pair = norm_by_sid.get(uid)
        if pair is not None:
            b, t = pair
            branch_counts[b][iid] += 1
            bt_counts[f"{b}|{t}"][iid] += 1

    user_targets = conf.groupby("resolved_uid")["item_id"].apply(set).to_dict()
    hyb_hr5: list[float] = []
    hyb_ndcg5: list[float] = []
    pop_ndcg5: list[float] = []

    for uid, targets in sorted(user_targets.items()):
        prof = profile_by_uid.get(uid)
        if not prof or not targets:
            continue
        role = map_user_class_to_role(prof["class"] or None)
        uvec, mode = retriever.build_user_vector(
            embedder=embedder,
            interests=(),
            role=role.value,
            specialization=prof["specialization"] or None,
            course=prof["course"] or None,
            profession=prof["profession"] or None,
            user_class=prof["class"] or None,
            year_of_graduation=prof["yearOfGraduation"] or None,
            school_class=prof["schoolClass"] or None,
            interactions=(),
            use_query_prefix=True,
            use_normalized_profile=True,
        )
        if uvec is None or mode != "zero_click_profile":
            continue

        allowed = {
            iid
            for iid in open_ws_set
            if not (role in {Role.COLLEGE_STUDENT, Role.INDUSTRY} and cat_by_id[iid].audience.value == "school")
        }
        g_loo = {iid: max(0, global_counts.get(iid, 0) - (1 if iid in targets else 0)) for iid in open_ws_ids}
        max_pop = max(g_loo.values(), default=1) or 1
        pop_order = sorted(allowed, key=lambda iid: (-g_loo.get(iid, 0), iid))

        hits = [(item, float(s)) for item, s in retriever.search(uvec, verticals={Vertical.WORKSHOP}) if item.item_id in allowed]
        norm = normalize_user_profile(
            specialization=prof["specialization"] or None,
            course=prof["course"] or None,
            profession=prof["profession"] or None,
            user_class=prof["class"] or None,
            year_of_graduation=prof["yearOfGraduation"] or None,
            school_class=prof["schoolClass"] or None,
        )
        q_text = " ".join(p for p in (norm.query_text, prof["specialization"], prof["course"], prof["profession"]) if p)
        cids = [item.item_id for item, _ in hits]
        bm25_scores = bm25.score_query(q_text, cids)
        if any(v > 0.0 for v in bm25_scores.values()):
            fused = rrf_fuse(
                scores_to_ranks({item.item_id: s for item, s in hits}, drop_zero=False),
                scores_to_ranks(bm25_scores, drop_zero=True),
                k=60,
            )
            max_rrf = max(fused.values(), default=1.0) or 1.0
            hits = [
                (item, 0.75 * max(0.0, s) + 0.25 * (fused.get(item.item_id, 0.0) / max_rrf))
                for item, s in hits
            ]

        sems = [s for _, s in hits]
        pops = [log1p_norm(float(g_loo.get(cid, 0)), float(max_pop)) for cid in cids]

        b_loo = {k: dict(v) for k, v in branch_counts.items()}
        bt_loo = {k: dict(v) for k, v in bt_counts.items()}
        pair = norm_by_sid.get(uid)
        if pair is not None:
            b, t = pair
            bt_key = f"{b}|{t}"
            for iid in targets:
                if b in b_loo and iid in b_loo[b]:
                    b_loo[b][iid] = max(0, b_loo[b][iid] - 1)
                if bt_key in bt_loo and iid in bt_loo[bt_key]:
                    bt_loo[bt_key][iid] = max(0, bt_loo[bt_key][iid] - 1)
        priors_loo = fit_priors_from_counts(open_ws_ids, g_loo, b_loo, bt_loo, smoothing_m=10.0)
        prior_arr = [priors_loo.get_prior(cid, norm.primary_branch, norm.year_tier) for cid in cids]

        if reranker is not None:
            user_card = build_user_card(
                role=role.value,
                specialization=prof["specialization"] or None,
                course=prof["course"] or None,
                profession=prof["profession"] or None,
                user_class=prof["class"] or None,
                year_of_graduation=prof["yearOfGraduation"] or None,
                school_class=prof["schoolClass"] or None,
                enriched_by_id=enriched_by_id,
            )
            ce_raw, ce_cal = reranker.score_candidates(
                user_card, [cat_by_id[c] for c in cids], enriched_by_id
            )
            if ce_mode == "only":
                cal = score_calibrated_pool(
                    cids, [ce_raw[c] for c in cids], pop_scores=pops, prior_scores=prior_arr, has_seeds=False, w_prior=w_prior
                )
            else:
                base = score_calibrated_pool(
                    cids, sems, pop_scores=pops, prior_scores=prior_arr, has_seeds=False, w_prior=w_prior
                )
                cal = {c: (1.0 - w_ce) * base[c] + w_ce * ce_cal[c] for c in cids}
        else:
            cal = score_calibrated_pool(
                cids, sems, pop_scores=pops, prior_scores=prior_arr, has_seeds=False, w_prior=w_prior
            )

        ranked = sorted(cids, key=lambda c: (-cal[c], c))
        mh = _set_metrics_at_5(ranked, targets)
        mp = _set_metrics_at_5(pop_order, targets)
        hyb_hr5.append(mh["hr5"])
        hyb_ndcg5.append(mh["ndcg5"])
        pop_ndcg5.append(mp["ndcg5"])

    return (
        {
            "evaluated_users": len(hyb_hr5),
            "hr5": bootstrap_ci(hyb_hr5, n_samples=n_bootstrap, seed=seed),
            "ndcg5": bootstrap_ci(hyb_ndcg5, n_samples=n_bootstrap, seed=seed),
            "p_ndcg_vs_pop": paired_bootstrap_pvalue(hyb_ndcg5, pop_ndcg5, n_samples=n_bootstrap, seed=seed),
        },
        hyb_ndcg5,
    )


def _gpu_mem_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(float(torch.cuda.max_memory_allocated() / (1024 * 1024)), 1)
    except ImportError:
        pass
    return 0.0


def _clear_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def main() -> int:
    eval_now = datetime.fromisoformat(DEFAULT_NOW_ISO)
    catalog = load_catalog(settings.catalog_path)
    enriched_by_id = load_enriched_catalog(Path("data/processed/catalog_enriched.json"))
    retriever = SemanticRetriever.load(catalog, MAX_DIR)
    bm25 = BM25Retriever.load(MAX_DIR / "bm25_index.pkl")
    cf_fast = load_cf_artifacts(settings.artifacts_dir)
    fallback = load_fallback_trending(MAX_DIR / "fallback_trending.json")
    interactions_df = pd.read_parquet(settings.interactions_path)
    users_df = pd.read_csv("data/anonymized/User.csv", dtype=str, keep_default_na=False)
    device = resolve_device()

    ws_ids = {i.item_id for i in catalog if i.vertical == Vertical.WORKSHOP}
    open_ws_ids = {
        i.item_id
        for i in catalog
        if i.vertical == Vertical.WORKSHOP
        and i.is_active
        and i.registration_status != RegistrationStatus.CLOSED
        and (i.seats_remaining is None or i.seats_remaining > 0)
        and not _is_expired_closed(i, eval_now)
    }
    head_ws_ids = _compute_head_workshop_ids(interactions_df, open_ws_ids, top_n=5)

    item_ids, user_ids, X_full, trend_contrib, cf_meta = _rebuild_clean_cf_models(
        interactions_df, users_df, ws_ids, eval_now
    )
    max_cf = load_max_cf_artifacts(MAX_DIR)
    assert max_cf is not None, "cf_models.npz failed allow_pickle=False load!"
    priors_full = DemographicPriors.load(MAX_DIR / "demographic_priors.json")

    u_pos = {u: idx for idx, u in enumerate(user_ids)}
    i_pos = {i: idx for idx, i in enumerate(item_ids)}
    conf_only = interactions_df[
        (interactions_df["is_confirmed_ownership"] == True)  # noqa: E712
        & (interactions_df["source_table"].isin(["WorkshopPurchaseItem", "UnstopRegistration"]))
        & (interactions_df["item_id"].isin(ws_ids))
    ].drop_duplicates(subset=["user_id", "item_id"])
    user_baskets = conf_only.groupby("user_id")["item_id"].apply(lambda s: sorted(set(s))).to_dict()
    eval_pairs = [
        (uid, h, [x for x in basket if x != h])
        for uid, basket in sorted(user_baskets.items())
        if len(basket) >= 2 and uid in u_pos
        for h in basket
        if h in open_ws_ids and h in i_pos
    ]

    model_meta = json.loads((MAX_DIR / "model_meta.json").read_text(encoding="utf-8"))
    embedder = SentenceTransformerEmbedder(
        model_name=model_meta["model_name"], device=device, use_fp16_on_cuda=True, batch_size=16
    )
    embedder.encode_queries(["warmup"])

    def _log_run(tag: str, sa: dict[str, Any], sb: dict[str, Any], sc: dict[str, Any]) -> None:
        _append_ablation_log(
            ABLATION_LOG_PATH,
            {
                "timestamp_iso": datetime.now(IST).isoformat(),
                "experiment_tag": tag,
                "profile": "max",
                "warm_hr5_pre": sa["hr5_pre"]["mean"],
                "warm_ndcg5_pre": sa["ndcg5_pre"]["mean"],
                "warm_hr5_post": sa["hr5_post"]["mean"],
                "warm_ndcg5_post": sa["ndcg5_post"]["mean"],
                "warm_tail_ndcg5": sa["tail_ndcg5"]["mean"],
                "warm_mrr": sa["mrr_pre"]["mean"],
                "zeroclick_hr5": sb["hr5"]["mean"],
                "zeroclick_ndcg5": sb["ndcg5"]["mean"],
                "graded_ws_ndcg5": sc["workshops"]["ndcg5"]["mean"],
                "graded_ev_ndcg5": sc["events"]["ndcg5"]["mean"],
                "graded_ioh_ndcg5": sc["ioh_labs"]["ndcg5"]["mean"],
                "coverage": sc["catalog_coverage"],
                "conflict_rate": sc["schedule_conflict_rate"],
                "leakage": sc["closed_or_expired_leakage"],
            },
        )

    # 1. p24_gated_priors (baseline for Phase 2.5)
    print("=== 1. p24_gated_priors ===")
    sa_base, base_pre, _ = _eval_slice_a(
        catalog, retriever, enriched_by_id, item_ids, user_ids, X_full, trend_contrib,
        eval_pairs, open_ws_ids, head_ws_ids,
        rp3_alpha=cf_meta["rp3_alpha"], rp3_beta=cf_meta["rp3_beta"],
    )
    sb_base, sb_base_vec = _eval_slice_b(
        catalog, retriever, embedder, bm25, enriched_by_id, interactions_df, users_df, now=eval_now
    )
    svc_base = RecommendationService(
        catalog=catalog, retriever=retriever, embedder=embedder, fallback_trending=fallback,
        cf_artifacts=cf_fast, cache=MemoryCache(), retrieval_timeout_seconds=10.0,
        accuracy_profile="max", bm25_retriever=bm25, use_bm25=True, pooling_mode="lse",
        pooling_tau=0.2, max_cf_artifacts=max_cf, demographic_priors=priors_full,
        cf_model_name="rp3beta", use_calibration=True, w_prior=0.25,
    )
    sc_base = _score_slice_c_graded_personas(svc_base, GRADED_PERSONAS_PATH, now=eval_now)
    _log_run("p24_gated_priors", sa_base, sb_base, sc_base)
    results = [{"tag": "p24_gated_priors", "slice_a": sa_base, "slice_b": sb_base, "slice_c": sc_base}]

    # 2. Load BAAI/bge-reranker-v2-m3 alongside bge-large-en-v1.5 and measure VRAM + latency
    print("\n=== 2. Loading BAAI/bge-reranker-v2-m3 ===")
    ce_v2 = CrossEncoderReranker(
        DEFAULT_CE_MODEL, device=device, batch_size=16, max_length=512,
        cache_path=DEFAULT_CE_CACHE_PATH, use_fp16_on_cuda=True,
    )
    # Warm up CE weights + CUDA kernels before timing steady-state 30-item latency
    probe_items = [i for i in catalog if i.vertical == Vertical.WORKSHOP][:30]
    probe_card = build_user_card(role="college_student", specialization="Biotechnology", course="B.Tech")
    ce_v2._ensure_loaded()
    ce_v2.score_candidates("warmup query", probe_items[:1], enriched_by_id)
    ce_v2.cache_hits = ce_v2.cache_misses = 0
    t_start = time.perf_counter()
    ce_v2.score_candidates(probe_card, probe_items, enriched_by_id)
    ce_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    peak_vram_mb = _gpu_mem_mb()
    print(f"  Peak CUDA VRAM (bge-large + bge-reranker-v2-m3): {peak_vram_mb} MB | uncached 30-item latency: {ce_latency_ms} ms")

    # 2a. p25_ce_v2_m3_only
    print("\n=== 3. p25_ce_v2_m3_only ===")
    sa_only, only_pre, _ = _eval_slice_a(
        catalog, retriever, enriched_by_id, item_ids, user_ids, X_full, trend_contrib,
        eval_pairs, open_ws_ids, head_ws_ids,
        rp3_alpha=cf_meta["rp3_alpha"], rp3_beta=cf_meta["rp3_beta"],
        reranker=ce_v2, ce_mode="only",
    )
    sa_only["p_ndcg_vs_p24"] = paired_bootstrap_pvalue(only_pre, base_pre, n_samples=1000, seed=42)
    sb_only, sb_only_vec = _eval_slice_b(
        catalog, retriever, embedder, bm25, enriched_by_id, interactions_df, users_df,
        now=eval_now, reranker=ce_v2, ce_mode="only",
    )
    sb_only["p_ndcg_vs_p24"] = paired_bootstrap_pvalue(sb_only_vec, sb_base_vec, n_samples=1000, seed=42)
    svc_only = RecommendationService(
        catalog=catalog, retriever=retriever, embedder=embedder, fallback_trending=fallback,
        cf_artifacts=cf_fast, cache=MemoryCache(), retrieval_timeout_seconds=10.0,
        accuracy_profile="max", bm25_retriever=bm25, use_bm25=True, pooling_mode="lse",
        pooling_tau=0.2, max_cf_artifacts=max_cf, demographic_priors=priors_full,
        cf_model_name="rp3beta", use_calibration=True, w_prior=0.25,
        cross_encoder=ce_v2, enriched_by_id=enriched_by_id, use_cross_encoder=True, ce_mode="only",
    )
    sc_only = _score_slice_c_graded_personas(svc_only, GRADED_PERSONAS_PATH, now=eval_now)
    _log_run("p25_ce_v2_m3_only", sa_only, sb_only, sc_only)
    results.append({"tag": "p25_ce_v2_m3_only", "slice_a": sa_only, "slice_b": sb_only, "slice_c": sc_only})
    ce_v2.save_cache()

    # 2b. Tune w_ce for p25_ce_v2_m3_blend
    print("\n=== 4. Tuning w_ce for p25_ce_v2_m3_blend ===")
    best_w_ce, best_macro = 0.35, -1.0
    best_blend_tuple = None
    for w_ce in (0.20, 0.35, 0.50, 0.65):
        sa_b, b_pre, _ = _eval_slice_a(
            catalog, retriever, enriched_by_id, item_ids, user_ids, X_full, trend_contrib,
            eval_pairs, open_ws_ids, head_ws_ids,
            rp3_alpha=cf_meta["rp3_alpha"], rp3_beta=cf_meta["rp3_beta"],
            reranker=ce_v2, ce_mode="blend", w_ce=w_ce,
        )
        sb_b, sb_b_vec = _eval_slice_b(
            catalog, retriever, embedder, bm25, enriched_by_id, interactions_df, users_df,
            now=eval_now, reranker=ce_v2, ce_mode="blend", w_ce=w_ce,
        )
        svc_b = RecommendationService(
            catalog=catalog, retriever=retriever, embedder=embedder, fallback_trending=fallback,
            cf_artifacts=cf_fast, cache=MemoryCache(), retrieval_timeout_seconds=10.0,
            accuracy_profile="max", bm25_retriever=bm25, use_bm25=True, pooling_mode="lse",
            pooling_tau=0.2, max_cf_artifacts=max_cf, demographic_priors=priors_full,
            cf_model_name="rp3beta", use_calibration=True, w_prior=0.25,
            cross_encoder=ce_v2, enriched_by_id=enriched_by_id,
            use_cross_encoder=True, ce_mode="blend", w_ce=w_ce,
        )
        sc_b = _score_slice_c_graded_personas(svc_b, GRADED_PERSONAS_PATH, now=eval_now)
        macro = (
            sa_b["ndcg5_pre"]["mean"]
            + sb_b["ndcg5"]["mean"]
            + (sc_b["workshops"]["ndcg5"]["mean"] + sc_b["events"]["ndcg5"]["mean"] + sc_b["ioh_labs"]["ndcg5"]["mean"]) / 3.0
        ) / 3.0
        print(
            f"  w_ce={w_ce:.2f} -> macro={macro:.4f} | Warm={sa_b['ndcg5_pre']['mean']:.4f} "
            f"ZC={sb_b['ndcg5']['mean']:.4f} WS={sc_b['workshops']['ndcg5']['mean']:.4f} "
            f"EV={sc_b['events']['ndcg5']['mean']:.4f} IOH={sc_b['ioh_labs']['ndcg5']['mean']:.4f}"
        )
        if macro > best_macro:
            best_macro = macro
            best_w_ce = w_ce
            sa_b["p_ndcg_vs_p24"] = paired_bootstrap_pvalue(b_pre, base_pre, n_samples=1000, seed=42)
            sb_b["p_ndcg_vs_p24"] = paired_bootstrap_pvalue(sb_b_vec, sb_base_vec, n_samples=1000, seed=42)
            best_blend_tuple = (sa_b, sb_b, sc_b, svc_b)

    assert best_blend_tuple is not None
    sa_bl, sb_bl, sc_bl, svc_bl = best_blend_tuple
    _log_run("p25_ce_v2_m3_blend", sa_bl, sb_bl, sc_bl)
    results.append({"tag": "p25_ce_v2_m3_blend", "w_ce": best_w_ce, "slice_a": sa_bl, "slice_b": sb_bl, "slice_c": sc_bl})
    golden = _golden_personas_summary(svc_bl, now=eval_now)
    p3 = next((g for g in golden if g["persona"] == "P3_ZeroClick_Biotech"), None)
    ce_v2.save_cache()

    # Unload v2-m3 completely before optional bge-reranker-large check
    del ce_v2, svc_only, svc_bl, best_blend_tuple, svc_b
    _clear_gpu()

    # 3. Optional comparison: BAAI/bge-reranker-large
    print("\n=== 5. Optional BAAI/bge-reranker-large comparison ===")
    try:
        ce_lg = CrossEncoderReranker(
            "BAAI/bge-reranker-large", device=device, batch_size=16, max_length=512,
            cache_path=DEFAULT_CE_CACHE_PATH, use_fp16_on_cuda=True,
        )
        sa_lg, lg_pre, _ = _eval_slice_a(
            catalog, retriever, enriched_by_id, item_ids, user_ids, X_full, trend_contrib,
            eval_pairs, open_ws_ids, head_ws_ids,
            rp3_alpha=cf_meta["rp3_alpha"], rp3_beta=cf_meta["rp3_beta"],
            reranker=ce_lg, ce_mode="blend", w_ce=best_w_ce,
        )
        sa_lg["p_ndcg_vs_p24"] = paired_bootstrap_pvalue(lg_pre, base_pre, n_samples=1000, seed=42)
        sb_lg, sb_lg_vec = _eval_slice_b(
            catalog, retriever, embedder, bm25, enriched_by_id, interactions_df, users_df,
            now=eval_now, reranker=ce_lg, ce_mode="blend", w_ce=best_w_ce,
        )
        sb_lg["p_ndcg_vs_p24"] = paired_bootstrap_pvalue(sb_lg_vec, sb_base_vec, n_samples=1000, seed=42)
        svc_lg = RecommendationService(
            catalog=catalog, retriever=retriever, embedder=embedder, fallback_trending=fallback,
            cf_artifacts=cf_fast, cache=MemoryCache(), retrieval_timeout_seconds=10.0,
            accuracy_profile="max", bm25_retriever=bm25, use_bm25=True, pooling_mode="lse",
            pooling_tau=0.2, max_cf_artifacts=max_cf, demographic_priors=priors_full,
            cf_model_name="rp3beta", use_calibration=True, w_prior=0.25,
            cross_encoder=ce_lg, enriched_by_id=enriched_by_id,
            use_cross_encoder=True, ce_mode="blend", w_ce=best_w_ce,
        )
        sc_lg = _score_slice_c_graded_personas(svc_lg, GRADED_PERSONAS_PATH, now=eval_now)
        _log_run("p25_ce_large_blend", sa_lg, sb_lg, sc_lg)
        results.append({"tag": "p25_ce_large_blend", "w_ce": best_w_ce, "slice_a": sa_lg, "slice_b": sb_lg, "slice_c": sc_lg})
        ce_lg.save_cache()
        print(f"  p25_ce_large_blend VRAM peak: {_gpu_mem_mb()} MB")
    except Exception as exc:
        print(f"  [SKIP] BAAI/bge-reranker-large failed: {type(exc).__name__}: {exc}")

    OUT_JSON.write_text(
        json.dumps(
            {
                "peak_vram_mb_v2_m3": peak_vram_mb,
                "ce_uncached_30item_latency_ms": ce_latency_ms,
                "best_w_ce": best_w_ce,
                "results": results,
                "p3_zeroclick_biotech": p3,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Phase 2.5 Summary ===")
    for r in results:
        sa, sb, sc = r["slice_a"], r["slice_b"], r["slice_c"]
        print(
            f"  {r['tag']:20s} | Warm Pre={sa['ndcg5_pre']['mean']:.4f} [{sa['ndcg5_pre']['ci_low']:.4f},{sa['ndcg5_pre']['ci_high']:.4f}] "
            f"Post={sa['ndcg5_post']['mean']:.4f} Tail={sa['tail_ndcg5']['mean']:.4f} (p24={sa.get('p_ndcg_vs_p24', '-')}) | "
            f"ZC={sb['ndcg5']['mean']:.4f} (p24={sb.get('p_ndcg_vs_p24', '-')}) | "
            f"WS={sc['workshops']['ndcg5']['mean']:.4f} EV={sc['events']['ndcg5']['mean']:.4f} IOH={sc['ioh_labs']['ndcg5']['mean']:.4f} "
            f"Cov={sc['catalog_coverage']:.2%} Conf={sc['schedule_conflict_rate']:.2%} Leak={sc['closed_or_expired_leakage']}"
        )
    print(f"P3_ZeroClick_Biotech: {p3}")
    print(f"Saved -> {OUT_JSON}, {DEFAULT_CE_CACHE_PATH}, and {ABLATION_LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
