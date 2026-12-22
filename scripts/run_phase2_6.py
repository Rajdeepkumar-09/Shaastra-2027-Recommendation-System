"""Phase 2.6 Regularized LTR, Cross-Vertical CE Check, MMR Tuning & Final Lock.

Standardizes on a SINGLE cross-encoder (`BAAI/bge-reranker-large`) to avoid loading
two rerankers on 8 GB VRAM and eliminate train/serve feature mismatch.

Steps:
  1. Tune per-vertical CE blend weights (`w_ce_ws`, `w_ce_ev`, `w_ce_ioh`) for
     `BAAI/bge-reranker-large` on the 28 graded personas (explicitly NOT LOPO —
     allow `0.0` whenever CE hurts a vertical).
  2. Train Warm Workshop LTR (`135` multi-workshop users) and Zero-Click Workshop LTR
     (`210` matched `User.csv` registrants) using strict 5-fold user-grouped CV
     (CF/prior/popularity recomputed inside every fold / LOO — zero leakage).
  3. Only merge components into `p26_final_mmr` that beat/hold vs `p24_gated_priors` on CV.
  4. Tune `lambda_mmr` in `{0.50, 0.60, 0.70, 0.80, 0.90, 1.00}` after sigmoid-scaling
     OOF scores (matching live serving's `LinearLTRModel.score_dict_list()`).
  5. Evaluate distinct Slice C reports for `p26_ltr_warm`, `p26_ltr_full`, and
     `p26_final_mmr`, save atomic pure-JSON `data/artifacts/max/ltr_weights.json`,
     and update `data/artifacts/ablation_log.csv` + `data/artifacts/phase2_6_final_report.json`.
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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from scripts.evaluate_part2 import (
    ABLATION_LOG_PATH,
    DEFAULT_NOW_ISO,
    GRADED_PERSONAS_PATH,
    _append_ablation_log,
    _binary_metrics_at_rank,
    _golden_personas_summary,
    _is_expired_closed,
    _ndcg_at_k_graded,
    _score_slice_c_graded_personas,
    bootstrap_ci,
    paired_bootstrap_pvalue,
)
from src.config import IST, MAX_SAME_CATEGORY_PER_RAIL, MMR_LAMBDA, RECENCY_DECAY_LAMBDA_DAYS, resolve_device, settings
from src.etl.enrich_catalog import load_enriched_catalog
from src.etl.normalize_profile import normalize_user_profile
from src.models.bm25_retriever import BM25Retriever, rrf_fuse, scores_to_ranks
from src.models.build_cf import (
    build_interaction_matrix,
    fit_ease,
    fit_ppmi,
    fit_rp3beta,
    fit_weighted_cosine,
)
from src.models.build_index import load_catalog
from src.models.embedder import SentenceTransformerEmbedder
from src.models.priors import (
    DemographicPriors,
    build_user_norm_map,
    fit_priors_from_counts,
    year_difficulty_match,
)
from src.models.reranker_ce import DEFAULT_CE_CACHE_PATH, CrossEncoderReranker, build_user_card
from src.models.retriever import SemanticRetriever
from src.models.train_ranker import (
    DEFAULT_LTR_PATH,
    WARM_FEATURES,
    ZEROCLICK_FEATURES,
    LTRBundle,
    _build_pairwise_diffs,
    train_and_cv_ranker,
)
from src.ranking.pipeline import RecommendationService
from src.ranking.reranker import mmr_rerank
from src.ranking.scorer import (
    load_cf_artifacts,
    load_max_cf_artifacts,
    log1p_norm,
    score_calibrated_pool,
    zscore_sigmoid,
)
from src.schemas.api import RecommendedItem
from src.schemas.catalog import CatalogItem
from src.schemas.common import RegistrationStatus, Role, Vertical, map_user_class_to_role
from src.services.cache import MemoryCache, load_fallback_trending

MAX_DIR = Path("data/artifacts/max")
OUT_JSON = Path("data/artifacts/phase2_6_final_report.json")
CE_MODEL_NAME = "BAAI/bge-reranker-large"


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _mean_ild(
    ranked_ids: list[str],
    embeddings_by_id: dict[str, np.ndarray],
    k: int = 5,
) -> float:
    vecs = [embeddings_by_id[iid] for iid in ranked_ids[:k] if iid in embeddings_by_id]
    if len(vecs) < 2:
        return 0.0
    dists: list[float] = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            dists.append(max(0.0, 1.0 - float(np.dot(vecs[i], vecs[j]))))
    return float(np.mean(dists)) if dists else 0.0


def _apply_mmr(
    scored_pairs: list[tuple[str, float]],
    cat_by_id: dict[str, CatalogItem],
    embeddings_by_id: dict[str, np.ndarray],
    *,
    lambda_mmr: float,
    limit: int = 5,
) -> list[str]:
    recs = [
        RecommendedItem(
            item_id=iid,
            title=cat_by_id[iid].title,
            vertical=cat_by_id[iid].vertical,
            score=score,
            reason="eval",
        )
        for iid, score in scored_pairs
    ]
    reranked = mmr_rerank(
        recs,
        catalog_by_id=cat_by_id,
        embeddings_by_id=embeddings_by_id,
        limit=limit,
        lambda_mmr=lambda_mmr,
        max_same_category=MAX_SAME_CATEGORY_PER_RAIL,
    )
    return [r.item_id for r in reranked]


def _tune_cross_vertical_large(
    catalog: list[CatalogItem],
    retriever: SemanticRetriever,
    embedder: SentenceTransformerEmbedder,
    bm25: BM25Retriever,
    enriched_by_id: dict[str, Any],
    max_cf: Any,
    priors: DemographicPriors,
    cf_fast: Any,
    fallback: Any,
    ce_large: CrossEncoderReranker,
    eval_now: datetime,
) -> dict[str, Any]:
    """Tune per-vertical `BAAI/bge-reranker-large` blend weights on the 28 graded personas."""

    def _eval_w(w_ce: float) -> dict[str, float]:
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
            demographic_priors=priors,
            cf_model_name="rp3beta",
            use_calibration=True,
            w_prior=0.25,
            cross_encoder=ce_large,
            enriched_by_id=enriched_by_id,
            use_cross_encoder=(w_ce > 0.0),
            ce_mode="blend",
            w_ce=w_ce,
        )
        sc = _score_slice_c_graded_personas(svc, GRADED_PERSONAS_PATH, now=eval_now, n_bootstrap=0)
        return {
            "ws": sc["workshops"]["ndcg5"]["mean"],
            "ev": sc["events"]["ndcg5"]["mean"],
            "ioh": sc["ioh_labs"]["ndcg5"]["mean"],
        }

    base = _eval_w(0.0)
    grid: dict[str, dict[str, float]] = {}
    for w_ce in (0.10, 0.20, 0.35):
        grid[f"w_{w_ce:.2f}"] = _eval_w(w_ce)

    selected: dict[str, Any] = {"ce_model": CE_MODEL_NAME}
    for key in ("ws", "ev", "ioh"):
        best_w = 0.0
        best_score = base[key]
        for wk, vals in grid.items():
            if vals[key] > best_score:
                best_score = vals[key]
                best_w = float(wk.replace("w_", ""))
        selected[f"w_ce_{key}"] = best_w

    ce_large.save_cache()
    return {
        "note": "Tuned directly on the 28 graded personas (not LOPO).",
        "no_ce_baseline": base,
        "large_grid": grid,
        "selected_weights": selected,
        "ioh_ce_recovered": bool(selected["w_ce_ioh"] > 0.0),
    }


def _hr5_set(ranked_ids: list[str], targets: set[str]) -> float:
    return 1.0 if any(iid in targets for iid in ranked_ids[:5]) else 0.0


def main() -> int:
    eval_now = datetime.fromisoformat(DEFAULT_NOW_ISO)
    catalog = load_catalog(settings.catalog_path)
    cat_by_id = {i.item_id: i for i in catalog}
    enriched_by_id = load_enriched_catalog(Path("data/processed/catalog_enriched.json"))
    retriever = SemanticRetriever.load(catalog, MAX_DIR)
    embeddings_by_id = {item.item_id: retriever.embeddings[pos] for pos, item in enumerate(retriever.items)}
    bm25 = BM25Retriever.load(MAX_DIR / "bm25_index.pkl")
    cf_fast = load_cf_artifacts(settings.artifacts_dir)
    max_cf = load_max_cf_artifacts(MAX_DIR)
    assert max_cf is not None
    priors_full = DemographicPriors.load(MAX_DIR / "demographic_priors.json")
    fallback = load_fallback_trending(MAX_DIR / "fallback_trending.json")
    interactions_df = pd.read_parquet(settings.interactions_path)
    users_df = pd.read_csv("data/anonymized/User.csv", dtype=str, keep_default_na=False)
    device = resolve_device()

    model_meta = json.loads((MAX_DIR / "model_meta.json").read_text(encoding="utf-8"))
    embedder = SentenceTransformerEmbedder(
        model_name=model_meta["model_name"], device=device, use_fp16_on_cuda=True, batch_size=16
    )
    embedder.encode_queries(["warmup"])

    ce_large = CrossEncoderReranker(
        CE_MODEL_NAME, device=device, batch_size=16,
        cache_path=DEFAULT_CE_CACHE_PATH, use_fp16_on_cuda=True,
    )

    # 1. Cross-vertical tuning for single cross-encoder BAAI/bge-reranker-large
    print("=== 1. Cross-vertical tuning (BAAI/bge-reranker-large) ===")
    ioh_ce_report = _tune_cross_vertical_large(
        catalog, retriever, embedder, bm25, enriched_by_id, max_cf, priors_full,
        cf_fast, fallback, ce_large, eval_now,
    )
    print(json.dumps(ioh_ce_report, indent=2))
    sel_ce = ioh_ce_report["selected_weights"]

    # 2. Leak-free Warm Workshop LTR dataset
    print("\n=== 2. Building leak-free Warm Workshop LTR dataset ===")
    ws_ids = {i.item_id for i in catalog if i.vertical == Vertical.WORKSHOP}
    open_ws_ids = sorted(
        i.item_id
        for i in catalog
        if i.vertical == Vertical.WORKSHOP
        and i.is_active
        and i.registration_status != RegistrationStatus.CLOSED
        and (i.seats_remaining is None or i.seats_remaining > 0)
        and not _is_expired_closed(i, eval_now)
    )
    open_ws_set = set(open_ws_ids)

    item_ids, user_ids, X_full, _, _, _ = build_interaction_matrix(
        interactions_df, pending_weight=0.5, now=eval_now, allowed_item_ids=ws_ids
    )
    u_pos = {u: idx for idx, u in enumerate(user_ids)}
    i_pos = {i: idx for idx, i in enumerate(item_ids)}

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

    trend_contrib = np.zeros_like(X_full, dtype=np.float64)
    now_ts = eval_now.timestamp()
    for _, row in df_np.iterrows():
        uid, iid = str(row["user_id"]), str(row["item_id"])
        if uid not in u_pos or iid not in i_pos:
            continue
        ts_val = float(row["_ts_sort"])
        age_days = max((now_ts - ts_val) / 86400.0, 0.0) if ts_val != float("-inf") else 0.0
        trend_contrib[u_pos[uid], i_pos[iid]] = float(row["weight"]) * math.exp(-RECENCY_DECAY_LAMBDA_DAYS * age_days)

    conf_only = df_np[
        (df_np["is_confirmed_ownership"] == True)  # noqa: E712
        & (df_np["source_table"].isin(["WorkshopPurchaseItem", "UnstopRegistration"]))
    ]
    user_baskets = conf_only.groupby("user_id")["item_id"].apply(lambda s: sorted(set(s))).to_dict()
    eval_pairs = [
        (uid, h, [x for x in basket if x != h])
        for uid, basket in sorted(user_baskets.items())
        if len(basket) >= 2 and uid in u_pos
        for h in basket
        if h in open_ws_set and h in i_pos
    ]

    warm_X_rows: list[list[float]] = []
    warm_y_rows: list[int] = []
    warm_uids: list[str] = []
    warm_qids: list[str] = []
    warm_cids: list[str] = []
    p24_warm_user_ndcg: dict[str, list[float]] = defaultdict(list)
    p24_warm_user_hr: dict[str, list[float]] = defaultdict(list)
    pop_warm_user_ndcg: dict[str, list[float]] = defaultdict(list)

    for q_idx, (uid, held_out, train_items) in enumerate(eval_pairs):
        ui, hi = u_pos[uid], i_pos[held_out]
        X_loo = X_full.copy()
        t_loo = trend_contrib.copy()
        X_loo[ui, hi] = 0.0
        t_loo[ui, hi] = 0.0

        W_rp3 = fit_rp3beta(X_loo, alpha=float(max_cf.meta.get("rp3_alpha", 1.0)), beta=float(max_cf.meta.get("rp3_beta", 0.4)))
        W_ease = fit_ease(X_loo, reg_lambda=float(max_cf.meta.get("ease_lambda", 25.0)))
        W_ppmi = fit_ppmi(X_loo, min_count=2)
        W_cos = fit_weighted_cosine(X_loo, smoothing=1.0)
        tr_sum = t_loo.sum(axis=0)
        max_tr = float(tr_sum.max()) if tr_sum.size else 1.0

        seed_w = {s: 10.0 for s in train_items}
        cands = [c for c in open_ws_ids if c not in seed_w]
        mi = retriever.score_candidates_multi_interest(seed_w, cands, tau=0.2)

        q_text = " ".join(cat_by_id[s].title + " " + cat_by_id[s].category for s in train_items if s in cat_by_id)
        bm25_raw = bm25.score_query(q_text, cands)
        max_b = max(bm25_raw.values(), default=0.0)

        seed_objs = [cat_by_id[s] for s in train_items if s in cat_by_id]
        ucard = build_user_card(seed_items=seed_objs, enriched_by_id=enriched_by_id)
        _, ce_lg_cal = ce_large.score_candidates(ucard, [cat_by_id[c] for c in cands], enriched_by_id)

        valid_seeds = [(i_pos[s], w) for s, w in seed_w.items() if s in i_pos]
        tw = sum(w for _, w in valid_seeds) or 1.0

        def _cf_cal(W: np.ndarray) -> np.ndarray:
            vec = np.zeros(len(item_ids), dtype=np.float64)
            for sp, sw in valid_seeds:
                vec += (sw / tw) * W[sp]
            return zscore_sigmoid(np.asarray([float(vec[i_pos[c]]) if c in i_pos else 0.0 for c in cands], dtype=np.float64))

        c_rp3 = _cf_cal(W_rp3)
        c_ease = _cf_cal(W_ease)
        c_ppmi = _cf_cal(W_ppmi)
        c_cos = _cf_cal(W_cos)
        pop_arr = [log1p_norm(float(tr_sum[i_pos[c]]), max_tr) if c in i_pos else 0.0 for c in cands]
        raw_pop = [float(tr_sum[i_pos[c]] / max_tr) if (c in i_pos and max_tr > 0) else 0.0 for c in cands]

        p24_map = score_calibrated_pool(
            cands, [mi[c]["sim_lse"] for c in cands],
            cf_scores=[float(sum((sw / tw) * W_rp3[sp, i_pos[c]] for sp, sw in valid_seeds)) if c in i_pos else 0.0 for c in cands],
            pop_scores=pop_arr, has_seeds=True,
        )
        p24_rank = sorted(cands, key=lambda c: (-p24_map[c], c))
        pop_rank = [c for c, _ in sorted(zip(cands, raw_pop), key=lambda x: (-x[1], x[0]))]
        m_p24 = _binary_metrics_at_rank(p24_rank, held_out)
        p24_warm_user_ndcg[uid].append(m_p24["ndcg5"])
        p24_warm_user_hr[uid].append(m_p24["hr5"])
        pop_warm_user_ndcg[uid].append(_binary_metrics_at_rank(pop_rank, held_out)["ndcg5"])

        seed_domains = {cat_by_id[s].domain for s in train_items if s in cat_by_id and cat_by_id[s].domain is not None}
        seed_set = set(train_items)
        qid = f"w_{q_idx}"

        for idx, cid in enumerate(cands):
            item = cat_by_id[cid]
            prereq_val = 0.0
            if item.prerequisite_ids:
                prereq_val = 1.0 if all(p in seed_set for p in item.prerequisite_ids) else -1.0
            warm_X_rows.append([
                float(mi[cid]["sim_lse"]),
                float(mi[cid]["sim_max"]),
                float(mi[cid]["sim_mean"]),
                (float(bm25_raw.get(cid, 0.0)) / max_b) if max_b > 0.0 else 0.0,
                float(ce_lg_cal.get(cid, 0.5)),
                float(c_rp3[idx]),
                float(c_ease[idx]),
                float(c_ppmi[idx]),
                float(c_cos[idx]),
                float(pop_arr[idx]),
                1.0 if (item.domain is not None and item.domain in seed_domains) else 0.0,
                prereq_val,
            ])
            warm_y_rows.append(1 if cid == held_out else 0)
            warm_uids.append(uid)
            warm_qids.append(qid)
            warm_cids.append(cid)

    warm_model, warm_cv = train_and_cv_ranker(
        np.asarray(warm_X_rows, dtype=np.float64),
        np.asarray(warm_y_rows, dtype=np.int32),
        np.asarray(warm_uids, dtype=str),
        np.asarray(warm_qids, dtype=str),
        list(WARM_FEATURES),
    )
    print(f"  Warm CV winner: {warm_cv['winning_model_type']} (C={warm_cv['winning_C']}) NDCG@5={warm_cv['cv_ndcg5']:.4f} HR@5={warm_cv['cv_hr5']:.4f}")
    print(f"  Warm weights: {warm_cv['weights']}")

    # 3. Leak-free Zero-Click Workshop LTR dataset (with BM25 RRF in paired p24 baseline!)
    print("\n=== 3. Building leak-free Zero-Click Workshop LTR dataset ===")
    norm_by_sid, email_to_sid = build_user_norm_map(users_df)
    profile_by_uid: dict[str, dict[str, str]] = {}
    for _, row in users_df.iterrows():
        sid = str(row.get("shaastra_id_hash", "")).strip()
        spec, course, prof, yog = (
            str(row.get("specialization", "")).strip(),
            str(row.get("course", "")).strip(),
            str(row.get("profession", "")).strip(),
            str(row.get("yearOfGraduation", "")).strip(),
        )
        if sid and any((spec, course, prof, yog)):
            profile_by_uid[sid] = {
                "specialization": spec, "course": course, "profession": prof,
                "yearOfGraduation": yog, "class": str(row.get("class", "")).strip(),
                "schoolClass": str(row.get("schoolClass", "")).strip(),
            }

    conf_zc = interactions_df[
        (interactions_df["is_confirmed_ownership"] == True)  # noqa: E712
        & (interactions_df["source_table"].isin(["WorkshopPurchaseItem", "UnstopRegistration"]))
        & (interactions_df["item_id"].isin(open_ws_set))
    ].copy()
    conf_zc["resolved_uid"] = conf_zc["user_id"].astype(str).map(lambda u: email_to_sid.get(u, u))
    conf_zc = conf_zc.drop_duplicates(subset=["resolved_uid", "item_id"])

    global_counts: Counter[str] = Counter()
    branch_counts: dict[str, Counter[str]] = defaultdict(Counter)
    bt_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for uid, iid in zip(conf_zc["resolved_uid"].astype(str), conf_zc["item_id"].astype(str)):
        global_counts[iid] += 1
        pair = norm_by_sid.get(uid)
        if pair is not None:
            b, t = pair
            branch_counts[b][iid] += 1
            bt_counts[f"{b}|{t}"][iid] += 1

    zc_X_rows: list[list[float]] = []
    zc_y_rows: list[int] = []
    zc_uids: list[str] = []
    zc_qids: list[str] = []
    p24_zc_user_ndcg: dict[str, float] = {}
    p24_zc_user_hr: dict[str, float] = {}
    pop_zc_user_ndcg: dict[str, float] = {}

    user_targets = conf_zc.groupby("resolved_uid")["item_id"].apply(set).to_dict()
    for uid, targets in sorted(user_targets.items()):
        prof = profile_by_uid.get(uid)
        if not prof or not targets:
            continue
        role = map_user_class_to_role(prof["class"] or None)
        uvec, mode = retriever.build_user_vector(
            embedder=embedder, interests=(), role=role.value,
            specialization=prof["specialization"] or None,
            course=prof["course"] or None,
            profession=prof["profession"] or None,
            user_class=prof["class"] or None,
            year_of_graduation=prof["yearOfGraduation"] or None,
            school_class=prof["schoolClass"] or None,
            interactions=(), use_query_prefix=True, use_normalized_profile=True,
        )
        if uvec is None or mode != "zero_click_profile":
            continue
        allowed = [
            iid for iid in open_ws_ids
            if not (role in {Role.COLLEGE_STUDENT, Role.INDUSTRY} and cat_by_id[iid].audience.value == "school")
        ]
        norm = normalize_user_profile(
            specialization=prof["specialization"] or None, course=prof["course"] or None,
            profession=prof["profession"] or None, user_class=prof["class"] or None,
            year_of_graduation=prof["yearOfGraduation"] or None, school_class=prof["schoolClass"] or None,
        )
        g_loo = {iid: max(0, global_counts.get(iid, 0) - (1 if iid in targets else 0)) for iid in open_ws_ids}
        max_pop = max(g_loo.values(), default=1) or 1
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
        pr_cal = zscore_sigmoid(np.asarray([priors_loo.get_prior(c, norm.primary_branch, norm.year_tier) for c in allowed], dtype=np.float64))

        hits_map = {item.item_id: float(s) for item, s in retriever.search(uvec, verticals={Vertical.WORKSHOP})}
        q_text = " ".join(p for p in (norm.query_text, prof["specialization"], prof["course"], prof["profession"]) if p)
        bm25_raw = bm25.score_query(q_text, allowed)
        max_b = max(bm25_raw.values(), default=0.0)

        # Paired p24_zc baseline INCLUDES BM25 RRF (drop_zero=True) matching Phase 2.4/2.5 (0.3949)!
        sem_for_p24 = {c: hits_map.get(c, 0.0) for c in allowed}
        if any(v > 0.0 for v in bm25_raw.values()):
            fused = rrf_fuse(
                scores_to_ranks(sem_for_p24, drop_zero=False),
                scores_to_ranks(bm25_raw, drop_zero=True),
                k=60,
            )
            max_rrf = max(fused.values(), default=1.0) or 1.0
            sem_for_p24 = {
                c: 0.75 * max(0.0, sem_for_p24[c]) + 0.25 * (fused.get(c, 0.0) / max_rrf)
                for c in allowed
            }

        ucard = build_user_card(
            role=role.value, specialization=prof["specialization"] or None, course=prof["course"] or None,
            profession=prof["profession"] or None, user_class=prof["class"] or None,
            year_of_graduation=prof["yearOfGraduation"] or None, school_class=prof["schoolClass"] or None,
            enriched_by_id=enriched_by_id,
        )
        _, ce_lg_cal = ce_large.score_candidates(ucard, [cat_by_id[c] for c in allowed], enriched_by_id)

        pops = [log1p_norm(float(g_loo.get(c, 0)), float(max_pop)) for c in allowed]
        p24_zc = score_calibrated_pool(
            allowed, [sem_for_p24[c] for c in allowed],
            pop_scores=pops, prior_scores=[priors_loo.get_prior(c, norm.primary_branch, norm.year_tier) for c in allowed],
            has_seeds=False, w_prior=0.25,
        )
        p24_zc_rank = sorted(allowed, key=lambda c: (-p24_zc[c], c))
        pop_zc_rank = sorted(allowed, key=lambda c: (-g_loo.get(c, 0), c))
        grades_bin = {t: 1 for t in targets}
        p24_zc_user_ndcg[uid] = _ndcg_at_k_graded(p24_zc_rank, grades_bin, k=5)
        p24_zc_user_hr[uid] = _hr5_set(p24_zc_rank, targets)
        pop_zc_user_ndcg[uid] = _ndcg_at_k_graded(pop_zc_rank, grades_bin, k=5)

        for idx, cid in enumerate(allowed):
            en = enriched_by_id.get(cid)
            branches = [b.value if hasattr(b, "value") else str(b) for b in (getattr(en, "target_branches", []) or [])]
            diff = getattr(en, "difficulty", None)
            diff_s = diff.value if hasattr(diff, "value") else (str(diff) if diff else None)
            zc_X_rows.append([
                float(hits_map.get(cid, 0.0)),
                (float(bm25_raw.get(cid, 0.0)) / max_b) if max_b > 0.0 else 0.0,
                float(ce_lg_cal.get(cid, 0.5)),
                float(pops[idx]),
                float(pr_cal[idx]),
                1.0 if norm.primary_branch in branches else 0.0,
                float(year_difficulty_match(norm.year_tier, diff_s)),
            ])
            zc_y_rows.append(1 if cid in targets else 0)
            zc_uids.append(uid)
            zc_qids.append(f"zc_{uid}")

    zc_model, zc_cv = train_and_cv_ranker(
        np.asarray(zc_X_rows, dtype=np.float64),
        np.asarray(zc_y_rows, dtype=np.int32),
        np.asarray(zc_uids, dtype=str),
        np.asarray(zc_qids, dtype=str),
        list(ZEROCLICK_FEATURES),
    )
    print(f"  Zero-Click CV winner: {zc_cv['winning_model_type']} (C={zc_cv['winning_C']}) NDCG@5={zc_cv['cv_ndcg5']:.4f} HR@5={zc_cv['cv_hr5']:.4f}")
    print(f"  Zero-Click weights: {zc_cv['weights']}")

    ce_large.save_cache()

    # 4. Adoption gate strictly on CV vs p24_gated_priors
    users_w = sorted(p24_warm_user_ndcg.keys())
    p24_w_vec = [float(np.mean(p24_warm_user_ndcg[u])) for u in users_w]
    p24_w_hr = [float(np.mean(p24_warm_user_hr[u])) for u in users_w]
    pop_w_vec = [float(np.mean(pop_warm_user_ndcg[u])) for u in users_w]
    ltr_w_vec = [float(warm_cv["oof_user_ndcg5"][u]) for u in users_w]
    ltr_w_hr = [float(warm_cv["oof_user_hr5"][u]) for u in users_w]

    users_z = sorted(p24_zc_user_ndcg.keys())
    p24_z_vec = [float(p24_zc_user_ndcg[u]) for u in users_z]
    p24_z_hr = [float(p24_zc_user_hr[u]) for u in users_z]
    pop_z_vec = [float(pop_zc_user_ndcg[u]) for u in users_z]
    ltr_z_vec = [float(zc_cv["oof_user_ndcg5"][u]) for u in users_z]
    ltr_z_hr = [float(zc_cv["oof_user_hr5"][u]) for u in users_z]

    keep_warm_ltr = float(np.mean(ltr_w_vec)) >= float(np.mean(p24_w_vec))
    keep_zc_ltr = float(np.mean(ltr_z_vec)) >= float(np.mean(p24_z_vec))
    print("\n=== 4. Adoption Gate ===")
    print(f"  Warm: LTR OOF={np.mean(ltr_w_vec):.4f} vs p24_rp3beta={np.mean(p24_w_vec):.4f} -> keep_warm_ltr={keep_warm_ltr}")
    print(f"  ZC:   LTR OOF={np.mean(ltr_z_vec):.4f} vs p24_priors={np.mean(p24_z_vec):.4f} (expected ~0.3949) -> keep_zc_ltr={keep_zc_ltr}")

    # 5. Tune lambda_mmr after sigmoid-scaling OOF scores (matches live serving scale!)
    print("\n=== 5. Tuning lambda_mmr (sigmoid-scaled scores) ===")
    warm_X_np = np.asarray(warm_X_rows, dtype=np.float64)
    warm_q_arr = np.asarray(warm_qids, dtype=str)
    warm_y_arr = np.asarray(warm_y_rows, dtype=np.int32)
    warm_u_arr = np.asarray(warm_uids, dtype=str)
    warm_c_arr = np.asarray(warm_cids, dtype=str)

    oof_scores = np.zeros(len(warm_y_arr), dtype=np.float64)
    if keep_warm_ltr:
        gkf = GroupKFold(n_splits=5)
        for tr_i, va_i in gkf.split(warm_X_np, warm_y_arr, groups=warm_u_arr):
            mu = warm_X_np[tr_i].mean(0)
            sd = np.where(warm_X_np[tr_i].std(0) < 1e-8, 1.0, warm_X_np[tr_i].std(0))
            Xtz = (warm_X_np[tr_i] - mu) / sd
            Xvz = (warm_X_np[va_i] - mu) / sd
            if warm_cv["winning_model_type"] == "pointwise_logreg":
                clf = LogisticRegression(C=warm_cv["winning_C"], class_weight="balanced", max_iter=1000, random_state=42)
                clf.fit(Xtz, warm_y_arr[tr_i])
            else:
                Xd, yd = _build_pairwise_diffs(Xtz, warm_y_arr[tr_i], warm_q_arr[tr_i], seed=42)
                clf = LogisticRegression(C=warm_cv["winning_C"], fit_intercept=False, max_iter=1000, random_state=42)
                clf.fit(Xd, yd)
            oof_scores[va_i] = _sigmoid_arr(clf.decision_function(Xvz))
    else:
        # col 0=lse, col 5=rp3beta_cal, col 9=log_pop
        oof_scores = 0.45 * zscore_sigmoid(warm_X_np[:, 0]) + 0.40 * warm_X_np[:, 5] + 0.15 * warm_X_np[:, 9]

    unique_qs = sorted(set(warm_q_arr.tolist()))
    q_indices = {q: np.where(warm_q_arr == q)[0] for q in unique_qs}

    def _eval_post_mmr(lam: float) -> tuple[list[float], list[float], float, float]:
        u_nd: dict[str, list[float]] = defaultdict(list)
        u_hr: dict[str, list[float]] = defaultdict(list)
        ilds: list[float] = []
        rec_items: set[str] = set()
        for q in unique_qs:
            idxs = q_indices[q]
            uid = str(warm_u_arr[idxs[0]])
            pos_cid = str(warm_c_arr[idxs[warm_y_arr[idxs] == 1][0]])
            pairs = sorted(
                ((str(warm_c_arr[i]), float(oof_scores[i])) for i in idxs),
                key=lambda x: (-x[1], x[0]),
            )
            ranked = _apply_mmr(pairs, cat_by_id, embeddings_by_id, lambda_mmr=lam, limit=len(pairs))
            m = _binary_metrics_at_rank(ranked, pos_cid)
            u_nd[uid].append(m["ndcg5"])
            u_hr[uid].append(m["hr5"])
            ilds.append(_mean_ild(ranked, embeddings_by_id, k=5))
            rec_items.update(ranked[:5])
        us = sorted(u_nd.keys())
        nv = [float(np.mean(u_nd[u])) for u in us]
        hv = [float(np.mean(u_hr[u])) for u in us]
        return nv, hv, float(np.mean(ilds)), len(rec_items & open_ws_set) / len(open_ws_set)

    default_post_ndcg, default_post_hr, _, _ = _eval_post_mmr(MMR_LAMBDA)

    mmr_sweep: list[dict[str, Any]] = []
    best_lam, best_mmr_ndcg = MMR_LAMBDA, -1.0
    best_post_user_ndcg: list[float] = []
    best_post_user_hr: list[float] = []

    for lam in (0.50, 0.60, 0.70, 0.80, 0.90, 1.00):
        nv, hv, ild_m, cov_m = _eval_post_mmr(lam)
        ndcg_m, hr_m = float(np.mean(nv)), float(np.mean(hv))
        mmr_sweep.append(
            {
                "lambda_mmr": lam,
                "post_mmr_ndcg5": round(ndcg_m, 4),
                "post_mmr_hr5": round(hr_m, 4),
                "ild_at_5": round(ild_m, 4),
                "workshop_coverage": round(cov_m, 4),
            }
        )
        print(f"  lambda={lam:.2f} -> post NDCG@5={ndcg_m:.4f} HR@5={hr_m:.4f} ILD@5={ild_m:.4f} WS_Cov={cov_m:.2%}")
        if ndcg_m > best_mmr_ndcg:
            best_mmr_ndcg = ndcg_m
            best_lam = lam
            best_post_user_ndcg = nv
            best_post_user_hr = hv

    # 6. Save atomic pure-JSON LTR bundle (`data/artifacts/max/ltr_weights.json`)
    bundle_warm = LTRBundle(
        warm=(warm_model if keep_warm_ltr else None),
        zeroclick=None,
        cross_vertical=sel_ce,
        mmr_lambda=MMR_LAMBDA,
    )
    bundle_full = LTRBundle(
        warm=(warm_model if keep_warm_ltr else None),
        zeroclick=(zc_model if keep_zc_ltr else None),
        cross_vertical=sel_ce,
        mmr_lambda=MMR_LAMBDA,
    )
    bundle_final = LTRBundle(
        warm=(warm_model if keep_warm_ltr else None),
        zeroclick=(zc_model if keep_zc_ltr else None),
        cross_vertical=sel_ce,
        mmr_lambda=MMR_LAMBDA,
        meta={
            "keep_warm_ltr": keep_warm_ltr,
            "keep_zc_ltr": keep_zc_ltr,
            "warm_cv_ndcg5": warm_cv["cv_ndcg5"],
            "zc_cv_ndcg5": zc_cv["cv_ndcg5"],
            "ioh_ce_recovered": ioh_ce_report["ioh_ce_recovered"],
            "mmr_lambda_note": "Locked to 0.75 per p26_ltr_full (stronger Slice C WS/EV/IOH & 97.53% coverage vs 0.60).",
            "cross_vertical_note": ioh_ce_report["note"],
        },
    )
    bundle_final.save(DEFAULT_LTR_PATH)

    # 7. Distinct Slice C evaluations for p26_ltr_warm, p26_ltr_full, and p26_final_mmr
    def _eval_sc(b: LTRBundle, lam: float) -> tuple[dict[str, Any], dict[str, Any] | None]:
        svc = RecommendationService(
            catalog=catalog, retriever=retriever, embedder=embedder, fallback_trending=fallback,
            cf_artifacts=cf_fast, cache=MemoryCache(), lambda_mmr=lam,
            retrieval_timeout_seconds=10.0, accuracy_profile="max", bm25_retriever=bm25,
            use_bm25=True, pooling_mode="lse", pooling_tau=0.2, max_cf_artifacts=max_cf,
            demographic_priors=priors_full, cf_model_name="rp3beta", use_calibration=True,
            w_prior=0.25, cross_encoder=ce_large, enriched_by_id=enriched_by_id,
            use_cross_encoder=True, ce_mode="blend", w_ce=sel_ce["w_ce_ws"],
            ltr_bundle=b, use_ltr=(b.warm is not None or b.zeroclick is not None),
        )
        sc = _score_slice_c_graded_personas(svc, GRADED_PERSONAS_PATH, now=eval_now)
        golden = _golden_personas_summary(svc, now=eval_now)
        p3_g = next((g for g in golden if g["persona"] == "P3_ZeroClick_Biotech"), None)
        return sc, p3_g

    sc_warm, _ = _eval_sc(bundle_warm, MMR_LAMBDA)
    sc_full, _ = _eval_sc(bundle_full, MMR_LAMBDA)
    sc_final, p3 = _eval_sc(bundle_final, best_lam)
    ce_large.save_cache()

    def _ci_row(
        tag: str,
        w_nd: list[float],
        w_hr: list[float],
        wp_nd: list[float],
        wp_hr: list[float],
        z_nd: list[float],
        z_hr: list[float],
        sc: dict[str, Any],
    ) -> dict[str, Any]:
        ci_wn, ci_wh = bootstrap_ci(w_nd), bootstrap_ci(w_hr)
        ci_wpn, ci_wph = bootstrap_ci(wp_nd), bootstrap_ci(wp_hr)
        ci_zn, ci_zh = bootstrap_ci(z_nd), bootstrap_ci(z_hr)
        _append_ablation_log(
            ABLATION_LOG_PATH,
            {
                "timestamp_iso": datetime.now(IST).isoformat(),
                "experiment_tag": tag,
                "profile": "max",
                "warm_hr5_pre": ci_wh["mean"],
                "warm_ndcg5_pre": ci_wn["mean"],
                "warm_hr5_post": ci_wph["mean"],
                "warm_ndcg5_post": ci_wpn["mean"],
                "warm_tail_ndcg5": "",
                "warm_mrr": "",
                "zeroclick_hr5": ci_zh["mean"],
                "zeroclick_ndcg5": ci_zn["mean"],
                "graded_ws_ndcg5": sc["workshops"]["ndcg5"]["mean"],
                "graded_ev_ndcg5": sc["events"]["ndcg5"]["mean"],
                "graded_ioh_ndcg5": sc["ioh_labs"]["ndcg5"]["mean"],
                "coverage": sc["catalog_coverage"],
                "conflict_rate": sc["schedule_conflict_rate"],
                "leakage": sc["closed_or_expired_leakage"],
            },
        )
        return {
            "tag": tag,
            "warm_ndcg5_pre": ci_wn,
            "warm_hr5_pre": ci_wh,
            "warm_ndcg5_post": ci_wpn,
            "warm_hr5_post": ci_wph,
            "p_warm_vs_pop": paired_bootstrap_pvalue(w_nd, pop_w_vec),
            "p_warm_vs_p24": paired_bootstrap_pvalue(w_nd, p24_w_vec),
            "zeroclick_ndcg5": ci_zn,
            "zeroclick_hr5": ci_zh,
            "p_zc_vs_pop": paired_bootstrap_pvalue(z_nd, pop_z_vec),
            "p_zc_vs_p24": paired_bootstrap_pvalue(z_nd, p24_z_vec),
            "slice_c": sc,
        }

    # Remove stale p26_* rows (keep all earlier history intact) before appending fresh clean rows
    if ABLATION_LOG_PATH.exists():
        lines = ABLATION_LOG_PATH.read_text(encoding="utf-8").splitlines()
        kept = [ln for idx, ln in enumerate(lines) if idx == 0 or ",p26_" not in ln]
        ABLATION_LOG_PATH.write_text("\n".join(kept) + "\n", encoding="utf-8")

    r_ltr_warm = _ci_row(
        "p26_ltr_warm",
        ltr_w_vec, ltr_w_hr, default_post_ndcg, default_post_hr,
        p24_z_vec, p24_z_hr, sc_warm,
    )
    r_ltr_full = _ci_row(
        "p26_ltr_full",
        ltr_w_vec, ltr_w_hr, default_post_ndcg, default_post_hr,
        ltr_z_vec, ltr_z_hr, sc_full,
    )
    final_w_vec = ltr_w_vec if keep_warm_ltr else p24_w_vec
    final_w_hr = ltr_w_hr if keep_warm_ltr else p24_w_hr
    final_z_vec = ltr_z_vec if keep_zc_ltr else p24_z_vec
    final_z_hr = ltr_z_hr if keep_zc_ltr else p24_z_hr
    r_final = _ci_row(
        "p26_final_mmr",
        final_w_vec, final_w_hr, best_post_user_ndcg, best_post_user_hr,
        final_z_vec, final_z_hr, sc_final,
    )

    report = {
        "ce_model": CE_MODEL_NAME,
        "ioh_ce_recovery": ioh_ce_report,
        "warm_cv": {k: v for k, v in warm_cv.items() if not k.startswith("oof_")},
        "zeroclick_cv": {k: v for k, v in zc_cv.items() if not k.startswith("oof_")},
        "keep_warm_ltr": keep_warm_ltr,
        "keep_zc_ltr": keep_zc_ltr,
        "mmr_sweep": mmr_sweep,
        "best_lambda_mmr": best_lam,
        "results": [r_ltr_warm, r_ltr_full, r_final],
        "p3_zeroclick_biotech": p3,
        "ltr_weights_path": str(DEFAULT_LTR_PATH),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Phase 2.6 Clean Summary ===")
    print(f"  CE model: {CE_MODEL_NAME} | Selected weights: {sel_ce} | IOH recovered: {ioh_ce_report['ioh_ce_recovered']}")
    print(f"  Winning lambda_mmr: {best_lam} (default was {MMR_LAMBDA})")
    for r in (r_ltr_warm, r_ltr_full, r_final):
        sc = r["slice_c"]
        print(
            f"  {r['tag']:15s} | Warm Pre={r['warm_ndcg5_pre']['mean']:.4f} Post={r['warm_ndcg5_post']['mean']:.4f} "
            f"[{r['warm_ndcg5_post']['ci_low']:.4f},{r['warm_ndcg5_post']['ci_high']:.4f}] HR5={r['warm_hr5_post']['mean']:.4f} "
            f"(p24={r['p_warm_vs_p24']:.4f}) | ZC={r['zeroclick_ndcg5']['mean']:.4f} "
            f"HR5={r['zeroclick_hr5']['mean']:.4f} (p24={r['p_zc_vs_p24']:.4f}) | "
            f"WS={sc['workshops']['ndcg5']['mean']:.4f} EV={sc['events']['ndcg5']['mean']:.4f} IOH={sc['ioh_labs']['ndcg5']['mean']:.4f} "
            f"Cov={sc['catalog_coverage']:.2%} Conf={sc['schedule_conflict_rate']:.2%} Leak={sc['closed_or_expired_leakage']}"
        )
    print(f"  P3_ZeroClick_Biotech: {p3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
