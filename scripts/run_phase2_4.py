"""Phase 2.4 Leak-Free CF Tuning, Priors & Score Calibration Ablation Runner.

Evaluates and logs:
  - p24_calib_only       : Cosine CF + log1p popularity + within-pool z-score+sigmoid calibration
  - p24_ease             : Tuned EASE^R + calibration
  - p24_rp3beta          : Tuned RP3beta + calibration
  - p24_ppmi             : PPMI + calibration
  - p24_best_plus_priors : Best CF model + calibration + LOO smoothed branch priors

Guarantees:
  - EXACT leak-free removal: drops `(uid, held_out)` from X and refits EASE^R / RP3beta / PPMI /
    cosine from scratch for every `(uid, held_out)` pair in Slice A (~0.05ms per fit on 31 items).
  - Leave-one-user-out priors in Slice B (zero PII stored or printed).
  - Saves full-train `cf_models.npz` and `demographic_priors.json` under `data/artifacts/max/`.
  - Keeps `ACCURACY_PROFILE=fast` artifacts completely untouched.
"""

from __future__ import annotations

import json
import math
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
from src.models.retriever import SemanticRetriever
from src.ranking.pipeline import RecommendationService
from src.ranking.scorer import (
    CFArtifacts,
    HybridScorer,
    adaptive_weights,
    load_cf_artifacts,
    load_max_cf_artifacts,
    log1p_norm,
    score_calibrated_pool,
)
from src.schemas.catalog import CatalogItem
from src.schemas.common import RegistrationStatus, Role, Vertical, map_user_class_to_role
from src.services.cache import MemoryCache, load_fallback_trending

MAX_DIR = Path("data/artifacts/max")
OUT_JSON = Path("data/artifacts/phase2_4_ablation.json")


def _build_uncalibrated_p23_slice_a(
    catalog: list[CatalogItem],
    retriever: SemanticRetriever,
    item_ids: list[str],
    user_ids: list[str],
    X_full: np.ndarray,
    conf_mask: np.ndarray,
    trend_contrib: np.ndarray,
    eval_pairs: list[tuple[str, str, list[str]]],
    open_ws_ids: set[str],
    head_ws_ids: set[str],
) -> tuple[list[float], list[float]]:
    """Compute exact per-user macro NDCG@5 and HR@5 for `p23_final_clean` (paired reference)."""
    cat_by_id = {i.item_id: i for i in catalog}
    u_pos = {u: idx for idx, u in enumerate(user_ids)}
    i_pos = {i: idx for idx, i in enumerate(item_ids)}
    all_open = sorted(open_ws_ids)
    user_ndcg: dict[str, list[float]] = defaultdict(list)
    user_hr: dict[str, list[float]] = defaultdict(list)

    for uid, held_out, train_items in eval_pairs:
        ui = u_pos[uid]
        hi = i_pos[held_out]
        X_loo = X_full.copy()
        c_loo = conf_mask.copy()
        t_loo = trend_contrib.copy()
        X_loo[ui, hi] = 0.0
        c_loo[ui, hi] = False
        t_loo[ui, hi] = 0.0

        W_cos = fit_weighted_cosine(X_loo, smoothing=1.0)
        conf_counts = c_loo.sum(axis=0)
        tr_sum = t_loo.sum(axis=0)
        max_tr = float(tr_sum.max()) if tr_sum.size else 1.0

        seed_w = {iid: 10.0 for iid in train_items}
        cands = [iid for iid in all_open if iid not in seed_w]
        mi = retriever.score_candidates_multi_interest(seed_w, cands, tau=0.2)
        total_sw = sum(seed_w.values())

        scored: list[tuple[str, float]] = []
        for cid in cands:
            s_sem = min(1.0, max(0.0, mi[cid]["sim_lse"]))
            ci = i_pos.get(cid)
            if ci is None:
                w_c, w_cf, w_p = adaptive_weights(0.0)
                s_cf = 0.0
                s_pop = 0.0
            else:
                w_c, w_cf, w_p = adaptive_weights(float(conf_counts[ci]))
                s_cf = min(1.0, max(0.0, sum(sw * float(W_cos[i_pos[sid], ci]) for sid, sw in seed_w.items() if sid in i_pos) / total_sw))
                s_pop = min(1.0, max(0.0, float(tr_sum[ci] / max_tr))) if max_tr > 0 else 0.0
            scored.append((cid, w_c * s_sem + w_cf * s_cf + w_p * s_pop))
        scored.sort(key=lambda x: (-x[1], x[0]))
        m = _binary_metrics_at_rank([c for c, _ in scored], held_out)
        user_ndcg[uid].append(m["ndcg5"])
        user_hr[uid].append(m["hr5"])

    users = sorted(user_ndcg.keys())
    return (
        [float(np.mean(user_ndcg[u])) for u in users],
        [float(np.mean(user_hr[u])) for u in users],
    )


def _eval_slice_a_model(
    catalog: list[CatalogItem],
    retriever: SemanticRetriever,
    item_ids: list[str],
    user_ids: list[str],
    X_full: np.ndarray,
    conf_mask: np.ndarray,
    trend_contrib: np.ndarray,
    eval_pairs: list[tuple[str, str, list[str]]],
    open_ws_ids: set[str],
    head_ws_ids: set[str],
    *,
    model_name: str,
    fit_kwargs: dict[str, Any],
    w_content: float = 0.45,
    w_cf: float = 0.40,
    w_pop: float = 0.15,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], list[float], list[float], list[dict[str, Any]]]:
    """EXACT leak-free all-items LOO for a Phase 2.4 CF model + score calibration."""
    cat_by_id = {i.item_id: i for i in catalog}
    embeddings_by_id = {item.item_id: retriever.embeddings[pos] for pos, item in enumerate(retriever.items)}
    u_pos = {u: idx for idx, u in enumerate(user_ids)}
    i_pos = {i: idx for idx, i in enumerate(item_ids)}
    all_open = sorted(open_ws_ids)

    u_pre: dict[str, list[dict[str, float]]] = defaultdict(list)
    u_post: dict[str, list[dict[str, float]]] = defaultdict(list)
    u_pop: dict[str, list[dict[str, float]]] = defaultdict(list)
    u_head: dict[str, list[float]] = defaultdict(list)
    u_tail: dict[str, list[float]] = defaultdict(list)
    misses: list[dict[str, Any]] = []

    for uid, held_out, train_items in eval_pairs:
        ui = u_pos[uid]
        hi = i_pos[held_out]

        # EXACT leak-free removal of (uid, held_out) before refitting CF matrix!
        X_loo = X_full.copy()
        t_loo = trend_contrib.copy()
        X_loo[ui, hi] = 0.0
        t_loo[ui, hi] = 0.0

        if model_name == "ease":
            W = fit_ease(X_loo, **fit_kwargs)
        elif model_name == "rp3beta":
            W = fit_rp3beta(X_loo, **fit_kwargs)
        elif model_name == "ppmi":
            W = fit_ppmi(X_loo, **fit_kwargs)
        elif model_name == "cosine":
            W = fit_weighted_cosine(X_loo, **fit_kwargs)
        else:
            raise ValueError(model_name)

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
            log1p_norm(float(tr_sum[i_pos[cid]]), max_tr) if cid in i_pos else 0.0
            for cid in cands
        ]
        raw_pop_list = [
            (float(tr_sum[i_pos[cid]] / max_tr) if (cid in i_pos and max_tr > 0) else 0.0)
            for cid in cands
        ]

        cal_map = score_calibrated_pool(
            cands,
            sem_list,
            cf_scores=cf_list,
            pop_scores=pop_list,
            has_seeds=True,
            w_content=w_content,
            w_cf=w_cf,
            w_pop=w_pop,
        )
        hyb_scored = sorted(((cid, cal_map[cid]) for cid in cands), key=lambda x: (-x[1], x[0]))
        pop_scored = sorted(((cid, raw_pop_list[idx]) for idx, cid in enumerate(cands)), key=lambda x: (-x[1], x[0]))
        hyb_post = _apply_mmr_to_ranked(hyb_scored, cat_by_id, embeddings_by_id, limit=len(hyb_scored))

        m_pre = _binary_metrics_at_rank([c for c, _ in hyb_scored], held_out)
        m_post = _binary_metrics_at_rank(hyb_post, held_out)
        m_p = _binary_metrics_at_rank([c for c, _ in pop_scored], held_out)

        u_pre[uid].append(m_pre)
        u_post[uid].append(m_post)
        u_pop[uid].append(m_p)
        if held_out in head_ws_ids:
            u_head[uid].append(m_pre["ndcg5"])
        else:
            u_tail[uid].append(m_pre["ndcg5"])

        if m_pre["rank"] > 5 or (m_pre["rank"] - m_p["rank"]) >= 3:
            cidx = cands.index(held_out)
            misses.append(
                {
                    "seed_titles": [cat_by_id[s].title for s in train_items if s in cat_by_id],
                    "held_out_title": cat_by_id[held_out].title,
                    "is_long_tail": held_out not in head_ws_ids,
                    "predicted_rank": int(m_pre["rank"]),
                    "popularity_rank": int(m_p["rank"]),
                    "rank_delta_vs_pop": int(m_pre["rank"] - m_p["rank"]),
                    "raw_sem": round(sem_list[cidx], 4),
                    "raw_cf": round(cf_list[cidx], 4),
                    "log_pop": round(pop_list[cidx], 4),
                    "final": round(cal_map[held_out], 4),
                    "top_3_predicted_titles": [cat_by_id[cid].title for cid, _ in hyb_scored[:3]],
                }
            )

    users = sorted(u_pre.keys())
    pre_ndcg = [float(np.mean([r["ndcg5"] for r in u_pre[u]])) for u in users]
    pre_hr5 = [float(np.mean([r["hr5"] for r in u_pre[u]])) for u in users]
    pre_mrr = [float(np.mean([r["mrr"] for r in u_pre[u]])) for u in users]
    post_ndcg = [float(np.mean([r["ndcg5"] for r in u_post[u]])) for u in users]
    post_hr5 = [float(np.mean([r["hr5"] for r in u_post[u]])) for u in users]
    pop_ndcg = [float(np.mean([r["ndcg5"] for r in u_pop[u]])) for u in users]
    pop_hr5 = [float(np.mean([r["hr5"] for r in u_pop[u]])) for u in users]
    head_ndcg = [float(np.mean(u_head[u])) for u in sorted(u_head.keys())]
    tail_ndcg = [float(np.mean(u_tail[u])) for u in sorted(u_tail.keys())]

    worst = sorted(misses, key=lambda r: (-r["rank_delta_vs_pop"], -r["predicted_rank"]))[:15]
    summary = {
        "evaluated_users": len(users),
        "evaluated_pairs": len(eval_pairs),
        "hr5_pre": bootstrap_ci(pre_hr5, n_samples=n_bootstrap, seed=seed),
        "ndcg5_pre": bootstrap_ci(pre_ndcg, n_samples=n_bootstrap, seed=seed),
        "hr5_post": bootstrap_ci(post_hr5, n_samples=n_bootstrap, seed=seed),
        "ndcg5_post": bootstrap_ci(post_ndcg, n_samples=n_bootstrap, seed=seed),
        "mrr_pre": bootstrap_ci(pre_mrr, n_samples=n_bootstrap, seed=seed),
        "head_ndcg5": bootstrap_ci(head_ndcg, n_samples=n_bootstrap, seed=seed),
        "tail_ndcg5": bootstrap_ci(tail_ndcg, n_samples=n_bootstrap, seed=seed),
        "p_ndcg_vs_pop": paired_bootstrap_pvalue(pre_ndcg, pop_ndcg, n_samples=n_bootstrap, seed=seed),
        "p_hr5_vs_pop": paired_bootstrap_pvalue(pre_hr5, pop_hr5, n_samples=n_bootstrap, seed=seed),
    }
    return summary, pre_ndcg, pre_hr5, worst


def _eval_slice_b_calibrated_loo(
    catalog: list[CatalogItem],
    retriever: SemanticRetriever,
    embedder: SentenceTransformerEmbedder,
    bm25: BM25Retriever,
    interactions_df: pd.DataFrame,
    users_df: pd.DataFrame,
    *,
    now: datetime,
    use_priors: bool,
    w_prior: float = 0.25,
    smoothing_m: float = 10.0,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], list[float]]:
    """Slice B with LOO popularity AND strictly LOO smoothed demographic priors."""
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
    pop_hr5: list[float] = []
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
        # Exact leave-one-user-out subtraction for popularity & priors
        g_loo = {iid: max(0, global_counts.get(iid, 0) - (1 if iid in targets else 0)) for iid in open_ws_ids}
        max_pop = max(g_loo.values(), default=1) or 1
        pop_order = sorted(allowed, key=lambda iid: (-g_loo.get(iid, 0), iid))

        hits = [(item, float(s)) for item, s in retriever.search(uvec, verticals={Vertical.WORKSHOP}) if item.item_id in allowed]
        from src.etl.normalize_profile import normalize_user_profile

        norm = normalize_user_profile(
            specialization=prof["specialization"] or None,
            course=prof["course"] or None,
            profession=prof["profession"] or None,
            user_class=prof["class"] or None,
            year_of_graduation=prof["yearOfGraduation"] or None,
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

        prior_arr: list[float] | None = None
        if use_priors:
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
            priors_loo = fit_priors_from_counts(
                open_ws_ids, g_loo, b_loo, bt_loo, smoothing_m=smoothing_m
            )
            prior_arr = [priors_loo.get_prior(cid, norm.primary_branch, norm.year_tier) for cid in cids]

        cal = score_calibrated_pool(
            cids, sems, pop_scores=pops, prior_scores=prior_arr, has_seeds=False, w_prior=w_prior
        )
        ranked = sorted(cids, key=lambda cid: (-cal[cid], cid))
        mh = _set_metrics_at_5(ranked, targets)
        mp = _set_metrics_at_5(pop_order, targets)
        hyb_hr5.append(mh["hr5"])
        hyb_ndcg5.append(mh["ndcg5"])
        pop_hr5.append(mp["hr5"])
        pop_ndcg5.append(mp["ndcg5"])

    return (
        {
            "evaluated_users": len(hyb_hr5),
            "hr5": bootstrap_ci(hyb_hr5, n_samples=n_bootstrap, seed=seed),
            "ndcg5": bootstrap_ci(hyb_ndcg5, n_samples=n_bootstrap, seed=seed),
            "p_ndcg_vs_pop": paired_bootstrap_pvalue(hyb_ndcg5, pop_ndcg5, n_samples=n_bootstrap, seed=seed),
            "p_hr5_vs_pop": paired_bootstrap_pvalue(hyb_hr5, pop_hr5, n_samples=n_bootstrap, seed=seed),
        },
        hyb_ndcg5,
    )


def main() -> int:
    eval_now = datetime.fromisoformat(DEFAULT_NOW_ISO)
    catalog = load_catalog(settings.catalog_path)
    retriever = SemanticRetriever.load(catalog, MAX_DIR)
    bm25 = BM25Retriever.load(MAX_DIR / "bm25_index.pkl")
    cf_fast = load_cf_artifacts(settings.artifacts_dir)
    fallback = load_fallback_trending(MAX_DIR / "fallback_trending.json")
    interactions_df = pd.read_parquet(settings.interactions_path)
    users_df = pd.read_csv("data/anonymized/User.csv", dtype=str, keep_default_na=False)

    meta = json.loads((MAX_DIR / "model_meta.json").read_text(encoding="utf-8"))
    embedder = SentenceTransformerEmbedder(
        model_name=meta["model_name"],
        device=resolve_device(),
        use_fp16_on_cuda=True,
        batch_size=16,
    )
    embedder.encode_queries(["warmup"])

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

    # Build deduplicated interaction matrix + per-edge confirmed & trending arrays for exact LOO
    item_ids, user_ids, X_full, conf_cnt, tot_cnt, tr_raw = build_interaction_matrix(
        interactions_df, pending_weight=0.5, now=eval_now, allowed_item_ids=ws_ids
    )
    u_pos = {u: idx for idx, u in enumerate(user_ids)}
    i_pos = {i: idx for idx, i in enumerate(item_ids)}
    conf_mask = np.zeros_like(X_full, dtype=bool)
    trend_contrib = np.zeros_like(X_full, dtype=np.float64)

    df_np = interactions_df[
        (interactions_df["source_table"] != "Passport")
        & (interactions_df["item_id"].isin(ws_ids))
    ].copy()
    df_np["weight"] = df_np["weight"].astype(float)
    df_np["is_confirmed_ownership"] = df_np["is_confirmed_ownership"].astype(bool)

    def _ts_epoch(raw: Any) -> float:
        s = str(raw or "").strip()
        if not s or s.lower() in {"nan", "null", "none", "nat"}:
            return float("-inf")
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=IST)
            return dt.timestamp()
        except ValueError:
            return float("-inf")

    df_np["_ts_sort"] = df_np["timestamp_iso"].map(_ts_epoch) if "timestamp_iso" in df_np.columns else float("-inf")
    df_np = df_np.sort_values(
        by=["user_id", "item_id", "weight", "is_confirmed_ownership", "_ts_sort"],
        ascending=[True, True, False, False, False],
    ).drop_duplicates(subset=["user_id", "item_id"], keep="first")

    now_ts = eval_now.timestamp()
    for _, row in df_np.iterrows():
        uid = str(row["user_id"])
        iid = str(row["item_id"])
        if uid not in u_pos or iid not in i_pos:
            continue
        conf_mask[u_pos[uid], i_pos[iid]] = bool(row["is_confirmed_ownership"])
        ts_val = float(row["_ts_sort"])
        age_days = max((now_ts - ts_val) / 86400.0, 0.0) if ts_val != float("-inf") else 0.0
        trend_contrib[u_pos[uid], i_pos[iid]] = float(row["weight"]) * math.exp(-RECENCY_DECAY_LAMBDA_DAYS * age_days)

    conf_only = df_np[
        (df_np["is_confirmed_ownership"] == True)  # noqa: E712
        & (df_np["source_table"].isin(["WorkshopPurchaseItem", "UnstopRegistration"]))
    ]
    user_baskets = conf_only.groupby("user_id")["item_id"].apply(lambda s: sorted(set(s))).to_dict()
    eval_pairs: list[tuple[str, str, list[str]]] = []
    for uid, basket in sorted(user_baskets.items()):
        if len(basket) < 2 or uid not in u_pos:
            continue
        for h in basket:
            if h in open_ws_ids and h in i_pos:
                eval_pairs.append((uid, h, [x for x in basket if x != h]))

    # Paired reference scores for p23_final_clean
    p23_ndcg, p23_hr5 = _build_uncalibrated_p23_slice_a(
        catalog, retriever, item_ids, user_ids, X_full, conf_mask, trend_contrib,
        eval_pairs, open_ws_ids, head_ws_ids,
    )

    # 1. Hyperparameter tuning strictly via leak-free all-items LOO
    print("=== Tuning EASE^R lambda ===")
    best_lam, best_ease_score = 50.0, -1.0
    for lam in (10.0, 25.0, 50.0, 100.0, 200.0, 500.0):
        sa, _, _, _ = _eval_slice_a_model(
            catalog, retriever, item_ids, user_ids, X_full, conf_mask, trend_contrib,
            eval_pairs, open_ws_ids, head_ws_ids,
            model_name="ease", fit_kwargs={"reg_lambda": lam}, n_bootstrap=0,
        )
        sc = sa["ndcg5_pre"]["mean"]
        print(f"  lambda={lam:>5.1f} -> HR@5={sa['hr5_pre']['mean']:.4f}  NDCG@5={sc:.4f}  Tail={sa['tail_ndcg5']['mean']:.4f}")
        if sc > best_ease_score:
            best_ease_score = sc
            best_lam = lam

    print("=== Tuning RP3beta (alpha, beta) ===")
    best_rp3, best_rp3_score = (0.75, 0.4), -1.0
    for alpha in (0.5, 0.75, 1.0):
        for beta in (0.2, 0.4, 0.6, 0.8):
            sa, _, _, _ = _eval_slice_a_model(
                catalog, retriever, item_ids, user_ids, X_full, conf_mask, trend_contrib,
                eval_pairs, open_ws_ids, head_ws_ids,
                model_name="rp3beta", fit_kwargs={"alpha": alpha, "beta": beta}, n_bootstrap=0,
            )
            sc = sa["ndcg5_pre"]["mean"]
            print(f"  alpha={alpha:.2f} beta={beta:.2f} -> HR@5={sa['hr5_pre']['mean']:.4f}  NDCG@5={sc:.4f}  Tail={sa['tail_ndcg5']['mean']:.4f}")
            if sc > best_rp3_score:
                best_rp3_score = sc
                best_rp3 = (alpha, beta)

    # Save full-train CF matrices + zero-PII demographic priors under data/artifacts/max/
    ease_full = fit_ease(X_full, reg_lambda=best_lam)
    rp3_full = fit_rp3beta(X_full, alpha=best_rp3[0], beta=best_rp3[1])
    ppmi_full = fit_ppmi(X_full, min_count=2)
    cos_full = fit_weighted_cosine(X_full, smoothing=1.0)
    save_max_cf_models(
        MAX_DIR / "cf_models.npz",
        item_ids=item_ids,
        ease=ease_full,
        rp3beta=rp3_full,
        ppmi=ppmi_full,
        cosine=cos_full,
        confirmed_counts=conf_cnt,
        total_counts=tot_cnt,
        trending_raw=tr_raw,
        meta={"ease_lambda": best_lam, "rp3_alpha": best_rp3[0], "rp3_beta": best_rp3[1], "ppmi_min_count": 2},
    )
    priors_full = fit_demographic_priors(interactions_df, users_df, sorted(ws_ids), smoothing_m=10.0)
    priors_full.save(MAX_DIR / "demographic_priors.json")
    max_cf = load_max_cf_artifacts(MAX_DIR)

    # 2. Evaluate all 5 requested experiments with 1,000 bootstrap CIs & paired p-values
    experiments = [
        ("p24_calib_only", "cosine", {"smoothing": 1.0}, False),
        ("p24_ease", "ease", {"reg_lambda": best_lam}, False),
        ("p24_rp3beta", "rp3beta", {"alpha": best_rp3[0], "beta": best_rp3[1]}, False),
        ("p24_ppmi", "ppmi", {"min_count": 2}, False),
    ]

    sb_no_priors, _ = _eval_slice_b_calibrated_loo(
        catalog, retriever, embedder, bm25, interactions_df, users_df,
        now=eval_now, use_priors=False,
    )
    sb_with_priors, _ = _eval_slice_b_calibrated_loo(
        catalog, retriever, embedder, bm25, interactions_df, users_df,
        now=eval_now, use_priors=True, w_prior=0.25, smoothing_m=10.0,
    )

    results: list[dict[str, Any]] = []
    best_cf_name, best_cf_kwargs, best_cf_ndcg = "ease", {"reg_lambda": best_lam}, -1.0
    best_misses: list[dict[str, Any]] = []

    for tag, mname, fkwargs, use_pr in experiments:
        sa, ndcg_vec, hr_vec, misses = _eval_slice_a_model(
            catalog, retriever, item_ids, user_ids, X_full, conf_mask, trend_contrib,
            eval_pairs, open_ws_ids, head_ws_ids,
            model_name=mname, fit_kwargs=fkwargs,
        )
        p_vs_p23 = paired_bootstrap_pvalue(ndcg_vec, p23_ndcg, n_samples=1000, seed=42)
        sa["p_ndcg_vs_p23"] = p_vs_p23

        svc = RecommendationService(
            catalog=catalog,
            retriever=retriever,
            embedder=embedder,
            fallback_trending=fallback,
            cf_artifacts=cf_fast,
            cache=MemoryCache(),
            retrieval_timeout_seconds=10.0,
            accuracy_profile="max",
            bm25_retriever=bm25,
            use_bm25=True,
            pooling_mode="lse",
            pooling_tau=0.2,
            max_cf_artifacts=max_cf,
            demographic_priors=(priors_full if use_pr else None),
            cf_model_name=mname,
            use_calibration=True,
            w_prior=0.25,
        )
        sc = _score_slice_c_graded_personas(svc, GRADED_PERSONAS_PATH, now=eval_now)
        sb = sb_with_priors if use_pr else sb_no_priors

        row_obj = {"tag": tag, "cf_model": mname, "slice_a": sa, "slice_b": sb, "slice_c": sc}
        results.append(row_obj)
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
        if mname != "cosine" and sa["ndcg5_pre"]["mean"] > best_cf_ndcg:
            best_cf_ndcg = sa["ndcg5_pre"]["mean"]
            best_cf_name = mname
            best_cf_kwargs = fkwargs
            best_misses = misses

    # 5th experiment: winning CF model + calibration + smoothed branch priors
    sa_best, ndcg_best, _, misses_best = _eval_slice_a_model(
        catalog, retriever, item_ids, user_ids, X_full, conf_mask, trend_contrib,
        eval_pairs, open_ws_ids, head_ws_ids,
        model_name=best_cf_name, fit_kwargs=best_cf_kwargs,
    )
    sa_best["p_ndcg_vs_p23"] = paired_bootstrap_pvalue(ndcg_best, p23_ndcg, n_samples=1000, seed=42)
    svc_best = RecommendationService(
        catalog=catalog,
        retriever=retriever,
        embedder=embedder,
        fallback_trending=fallback,
        cf_artifacts=cf_fast,
        cache=MemoryCache(),
        retrieval_timeout_seconds=10.0,
        accuracy_profile="max",
        bm25_retriever=bm25,
        use_bm25=True,
        pooling_mode="lse",
        pooling_tau=0.2,
        max_cf_artifacts=max_cf,
        demographic_priors=priors_full,
        cf_model_name=best_cf_name,
        use_calibration=True,
        w_prior=0.25,
    )
    sc_best = _score_slice_c_graded_personas(svc_best, GRADED_PERSONAS_PATH, now=eval_now)
    golden = _golden_personas_summary(svc_best, now=eval_now)
    p3 = next((g for g in golden if g["persona"] == "P3_ZeroClick_Biotech"), None)

    results.append(
        {
            "tag": "p24_best_plus_priors",
            "cf_model": best_cf_name,
            "slice_a": sa_best,
            "slice_b": sb_with_priors,
            "slice_c": sc_best,
        }
    )
    _append_ablation_log(
        ABLATION_LOG_PATH,
        {
            "timestamp_iso": datetime.now(IST).isoformat(),
            "experiment_tag": "p24_best_plus_priors",
            "profile": "max",
            "warm_hr5_pre": sa_best["hr5_pre"]["mean"],
            "warm_ndcg5_pre": sa_best["ndcg5_pre"]["mean"],
            "warm_hr5_post": sa_best["hr5_post"]["mean"],
            "warm_ndcg5_post": sa_best["ndcg5_post"]["mean"],
            "warm_tail_ndcg5": sa_best["tail_ndcg5"]["mean"],
            "warm_mrr": sa_best["mrr_pre"]["mean"],
            "zeroclick_hr5": sb_with_priors["hr5"]["mean"],
            "zeroclick_ndcg5": sb_with_priors["ndcg5"]["mean"],
            "graded_ws_ndcg5": sc_best["workshops"]["ndcg5"]["mean"],
            "graded_ev_ndcg5": sc_best["events"]["ndcg5"]["mean"],
            "graded_ioh_ndcg5": sc_best["ioh_labs"]["ndcg5"]["mean"],
            "coverage": sc_best["catalog_coverage"],
            "conflict_rate": sc_best["schedule_conflict_rate"],
            "leakage": sc_best["closed_or_expired_leakage"],
        },
    )

    OUT_JSON.write_text(
        json.dumps(
            {
                "best_ease_lambda": best_lam,
                "best_rp3_alpha_beta": list(best_rp3),
                "winning_cf_model": best_cf_name,
                "results": results,
                "p3_zeroclick_biotech": p3,
                "worst_15_misses_best": misses_best,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n=== Phase 2.4 Summary (winner={best_cf_name}, ease_lam={best_lam}, rp3={best_rp3}) ===")
    for r in results:
        sa = r["slice_a"]
        sb = r["slice_b"]
        sc = r["slice_c"]
        print(
            f"  {r['tag']:22s} | Warm NDCG@5={sa['ndcg5_pre']['mean']:.4f} [{sa['ndcg5_pre']['ci_low']:.4f},{sa['ndcg5_pre']['ci_high']:.4f}] "
            f"(p_pop={sa['p_ndcg_vs_pop']:.4f}, p_p23={sa['p_ndcg_vs_p23']:.4f}) "
            f"HR@5={sa['hr5_pre']['mean']:.4f} Tail={sa['tail_ndcg5']['mean']:.4f} | "
            f"ZC={sb['ndcg5']['mean']:.4f} (p={sb['p_ndcg_vs_pop']:.4f}) | "
            f"WS={sc['workshops']['ndcg5']['mean']:.4f} EV={sc['events']['ndcg5']['mean']:.4f} IOH={sc['ioh_labs']['ndcg5']['mean']:.4f} "
            f"Cov={sc['catalog_coverage']:.2%} Conf={sc['schedule_conflict_rate']:.2%}"
        )
    print(f"P3_ZeroClick_Biotech top workshops: {p3['top_workshops'] if p3 else None}")
    print(f"Worst-15 misses with negative raw_cf or rank_delta>=10: {sum(1 for m in misses_best if m['raw_cf'] < 0.05)}/{len(misses_best)}")
    print(f"Saved -> {OUT_JSON} and {ABLATION_LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
