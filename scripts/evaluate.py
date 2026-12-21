"""Offline evaluation script generating `data/artifacts/eval_report.json` (zero PII).

Evaluates:
1. Catalog coverage across golden personas (% of active, open, non-expired non-passport items).
2. Schedule conflict rate across all personas (asserts 0.0%).
3. Closed / expired Round-1 leakage count (asserts 0).
4. Per-persona top recommendations table (title, vertical, score, tags, passport upsell).
5. Top 10 co-occurring workshop pairs from `cooccurrence.json`.
6. Leave-one-out holdout HitRate@5 and NDCG@5 on confirmed multi-workshop baskets
   (rebuilding CF on the training split WITHOUT leaking the held-out item) for
   Hybrid vs Popularity baseline.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import IST, resolve_device, settings
from src.models.build_cf import compute_cf_and_stats
from src.models.build_index import load_catalog
from src.models.embedder import SentenceTransformerEmbedder
from src.models.retriever import SemanticRetriever
from src.ranking.constraints import intervals_overlap
from src.ranking.pipeline import RecommendationService
from src.ranking.scorer import CFArtifacts, HybridScorer, load_cf_artifacts
from src.schemas.api import HomeRecommendRequest, ItineraryRecommendRequest
from src.schemas.catalog import CatalogItem
from src.schemas.common import PassportType, RegistrationStatus, Role, SelectedSlot, Vertical
from src.services.cache import MemoryCache, load_fallback_trending


def _is_expired_closed(item: CatalogItem, now: datetime) -> bool:
    if item.registration_deadline_iso is None:
        return False
    dl = datetime.fromisoformat(item.registration_deadline_iso)
    if dl.tzinfo is None:
        dl = dl.replace(tzinfo=IST)
    return dl <= now and not item.spectator_open


def _count_conflicts(
    recs: list[Any],
    registered_ids: list[str],
    catalog_by_id: dict[str, CatalogItem],
) -> int:
    confirmed = []
    for rid in registered_ids:
        item = catalog_by_id.get(rid)
        if item is None:
            continue
        for s in item.sessions:
            confirmed.append((datetime.fromisoformat(s.start_iso), datetime.fromisoformat(s.end_iso)))
    conflicts = 0
    for rec in recs:
        for s in rec.available_sessions:
            s_st = datetime.fromisoformat(s.start_iso)
            s_en = datetime.fromisoformat(s.end_iso)
            if any(intervals_overlap(s_st, s_en, c_st, c_en) for c_st, c_en in confirmed):
                conflicts += 1
    return conflicts


def _run_leave_one_out_holdout(
    catalog: list[CatalogItem],
    retriever: SemanticRetriever,
    interactions_path: Path,
    *,
    now: datetime,
    k: int = 5,
) -> dict[str, Any]:
    """Leave-one-out holdout on confirmed multi-workshop baskets (no leakage)."""
    if not interactions_path.exists():
        return {"evaluated_baskets": 0, "hybrid_hit_rate_at_5": 0.0, "hybrid_ndcg_at_5": 0.0}

    df = pd.read_parquet(interactions_path)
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

    # Filter confirmed workshop interactions and deduplicate per (user_id, item_id)
    conf = df[
        (df["is_confirmed_ownership"] == True)  # noqa: E712
        & (df["source_table"].isin(["WorkshopPurchaseItem", "UnstopRegistration"]))
        & (df["item_id"].isin(ws_ids))
    ].drop_duplicates(subset=["user_id", "item_id"])

    # Baskets with >= 2 confirmed workshops where at least 1 is currently open/active
    user_baskets = conf.groupby("user_id")["item_id"].apply(lambda s: sorted(set(s))).to_dict()
    eval_cases: list[tuple[str, str, list[str]]] = []
    for uid, items in sorted(user_baskets.items()):
        if len(items) < 2:
            continue
        # Hold out the lexicographically last open workshop for deterministic evaluation
        open_in_basket = [iid for iid in items if iid in open_ws_ids]
        if not open_in_basket:
            continue
        held_out = open_in_basket[-1]
        train_items = [iid for iid in items if iid != held_out]
        if train_items:
            eval_cases.append((uid, held_out, train_items))

    if not eval_cases:
        return {"evaluated_baskets": 0, "hybrid_hit_rate_at_5": 0.0, "hybrid_ndcg_at_5": 0.0}

    # Remove all held-out (uid, item_id) edges in a single leak-free training frame?
    # Better: strictly true LOO per basket! On ~135 baskets and 31 workshops this runs in <1s.
    base_non_passport = df[df["source_table"] != "Passport"].copy()
    # Precompute index positions for fast semantic dot products
    ws_candidates = sorted(open_ws_ids)
    pos_map = retriever.item_id_to_pos
    emb_matrix = retriever.embeddings

    hybrid_hits = 0
    hybrid_ndcg = 0.0
    pop_hits = 0
    pop_ndcg = 0.0

    for uid, held_out, train_items in eval_cases:
        mask_drop = (base_non_passport["user_id"] == uid) & (base_non_passport["item_id"] == held_out)
        train_df = base_non_passport[~mask_drop]
        cooccur, item_stats, _ = compute_cf_and_stats(train_df, now=now)
        cf = CFArtifacts(cooccurrence=cooccur, item_stats=item_stats)
        scorer = HybridScorer(cf)

        # Build user vector from training items only
        valid_pos = [pos_map[iid] for iid in train_items if iid in pos_map]
        if not valid_pos:
            continue
        uvec = emb_matrix[valid_pos].mean(axis=0)
        norm = float((uvec ** 2).sum() ** 0.5)
        if norm > 0:
            uvec = uvec / norm

        seed_weights = {iid: 10.0 for iid in train_items}
        cands = [iid for iid in ws_candidates if iid not in seed_weights]

        # Hybrid ranking
        hybrid_scored = []
        pop_scored = []
        for cid in cands:
            sem = float(emb_matrix[pos_map[cid]] @ uvec) if cid in pos_map else 0.0
            h_score = scorer.score_item(cid, semantic_score=sem, seed_item_weights=seed_weights)
            hybrid_scored.append((cid, h_score))
            pop_scored.append((cid, cf.trending_score(cid)))

        hybrid_scored.sort(key=lambda x: (-x[1], x[0]))
        pop_scored.sort(key=lambda x: (-x[1], x[0]))

        h_top = [cid for cid, _ in hybrid_scored[:k]]
        p_top = [cid for cid, _ in pop_scored[:k]]

        if held_out in h_top:
            hybrid_hits += 1
            rank = h_top.index(held_out) + 1
            hybrid_ndcg += 1.0 / math.log2(rank + 1)

        if held_out in p_top:
            pop_hits += 1
            rank = p_top.index(held_out) + 1
            pop_ndcg += 1.0 / math.log2(rank + 1)

    n = len(eval_cases)
    return {
        "evaluated_baskets": n,
        "k": k,
        "hybrid_hit_rate_at_5": round(hybrid_hits / n, 4),
        "hybrid_ndcg_at_5": round(hybrid_ndcg / n, 4),
        "popularity_hit_rate_at_5": round(pop_hits / n, 4),
        "popularity_ndcg_at_5": round(pop_ndcg / n, 4),
    }


def run_evaluation(
    *,
    catalog_path: Path = settings.catalog_path,
    interactions_path: Path = settings.interactions_path,
    artifacts_dir: Path = settings.artifacts_dir,
    use_embedder: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    eval_now = now or datetime(2026, 12, 19, 22, 50, tzinfo=IST)
    catalog = load_catalog(catalog_path)
    cat_by_id = {i.item_id: i for i in catalog}
    retriever = SemanticRetriever.load(catalog, artifacts_dir)
    cf = load_cf_artifacts(artifacts_dir)
    fallback = load_fallback_trending(artifacts_dir / "fallback_trending.json")
    cache = MemoryCache()

    embedder = None
    if use_embedder:
        embedder = SentenceTransformerEmbedder(
            model_name=settings.embedding_model,
            device=resolve_device(),
        )
        embedder.encode(["warmup"])

    service = RecommendationService(
        catalog=catalog,
        retriever=retriever,
        embedder=embedder,
        fallback_trending=fallback,
        cf_artifacts=cf,
        cache=cache,
    )

    # Pick real catalog anchor IDs safely (no PII)
    def _find_id(substr: str, vertical: Vertical | None = None) -> str | None:
        for item in catalog:
            if vertical and item.vertical != vertical:
                continue
            if substr.lower() in item.title.lower():
                return item.item_id
        return None

    ai_voice_id = _find_id("ai voice agents", Vertical.WORKSHOP)
    quantum_id = _find_id("quantum computing", Vertical.WORKSHOP)
    genai_id = _find_id("generative ai", Vertical.WORKSHOP)
    iot_id = _find_id("iot and arduino", Vertical.WORKSHOP)
    ev_id = _find_id("ev workshop", Vertical.WORKSHOP)
    agentic_id = _find_id("agentic ai", Vertical.WORKSHOP)
    pcb1_id = _find_id("pcb design - 1", Vertical.WORKSHOP)

    personas: list[tuple[str, HomeRecommendRequest]] = [
        (
            "P1_ScheduleConflict_CS",
            HomeRecommendRequest(
                user_id="eval_p1",
                role=Role.COLLEGE_STUDENT,
                attending_days=["2027-01-06"],
                registered_item_ids=[x for x in [ai_voice_id] if x],
                passport_tier_rank=1,
            ),
        ),
        (
            "P2_Outstation_Online",
            HomeRecommendRequest(
                user_id="eval_p2",
                role=Role.COLLEGE_STUDENT,
                attending_days=["2027-01-02", "2027-01-03"],
                registered_item_ids=[x for x in [pcb1_id] if x],
                passport_tier_rank=1,
            ),
        ),
        (
            "P3_ZeroClick_Biotech",
            HomeRecommendRequest(
                user_id="eval_p3",
                role=Role.COLLEGE_STUDENT,
                specialization="BIOTECHNOLOGY",
                course="B.Tech",
            ),
        ),
        (
            "P4_Missing_Passport",
            HomeRecommendRequest(
                user_id="eval_p4",
                role=Role.COLLEGE_STUDENT,
                registered_item_ids=[x for x in [quantum_id] if x],
                passport_tier_rank=0,
                pending_passport_type=PassportType.SILVER,
            ),
        ),
        (
            "P5_Pending_Combo3",
            HomeRecommendRequest(
                user_id="eval_p5",
                role=Role.COLLEGE_STUDENT,
                passport_tier_rank=1,
                pending_workshop_ids=[x for x in [genai_id, iot_id] if x],
                cart_item_ids=[x for x in [ev_id] if x],
            ),
        ),
        (
            "P6_IOH_School_Accessible",
            HomeRecommendRequest(
                user_id="eval_p6",
                role=Role.SCHOOL_STUDENT,
                registered_item_ids=[x for x in [agentic_id] if x],
                ioh_selected_slot=SelectedSlot.JAN3_FORENOON,
                is_person_with_disability=True,
                top_k_per_rail=5,
            ),
        ),
        (
            "P7_Anon_ColdStart",
            HomeRecommendRequest(
                user_id="eval_p7",
                role=Role.GENERAL_PUBLIC,
                top_k_per_rail=5,
            ),
        ),
    ]

    recommended_ids: set[str] = set()
    total_conflicts = 0
    total_recs_checked = 0
    leakage_count = 0
    persona_reports: list[dict[str, Any]] = []

    for label, req in personas:
        resp = service.recommend_home(req, now=eval_now)
        all_content = resp.rails.workshops + resp.rails.events + resp.rails.ioh_labs
        total_recs_checked += len(all_content)
        total_conflicts += _count_conflicts(all_content, req.registered_item_ids, cat_by_id)
        for rec in all_content:
            recommended_ids.add(rec.item_id)
            item = cat_by_id.get(rec.item_id)
            if item is not None:
                if item.registration_status == RegistrationStatus.CLOSED or not item.is_active:
                    leakage_count += 1
                elif _is_expired_closed(item, eval_now):
                    leakage_count += 1

        # Also check itinerary on Jan 5 has zero IOH labs
        if label == "P6_IOH_School_Accessible":
            it5 = service.recommend_itinerary(
                ItineraryRecommendRequest(**req.model_dump(), active_day="2027-01-05"),
                now=eval_now,
            )
            assert all(r.vertical != Vertical.IOH for r in it5), "IOH leaked into Jan 5 itinerary"

        persona_reports.append(
            {
                "persona": label,
                "strategy": resp.strategy,
                "top_workshops": [
                    {"title": r.title, "score": r.score, "tags": r.tags}
                    for r in resp.rails.workshops[:3]
                ],
                "top_events": [
                    {"title": r.title, "score": r.score, "tags": r.tags}
                    for r in resp.rails.events[:3]
                ],
                "top_ioh": [
                    {"title": r.title, "score": r.score, "tags": r.tags}
                    for r in resp.rails.ioh_labs[:3]
                ],
                "upsells": [
                    {"item_id": u.item_id, "title": u.title, "reason": u.reason}
                    for u in resp.rails.upsells
                ],
            }
        )

    eligible_catalog = [
        i
        for i in catalog
        if i.vertical in {Vertical.WORKSHOP, Vertical.EVENT, Vertical.IOH}
        and i.is_active
        and i.registration_status != RegistrationStatus.CLOSED
        and (i.seats_remaining is None or i.seats_remaining > 0)
        and not _is_expired_closed(i, eval_now)
    ]
    coverage = (
        round(len(recommended_ids & {i.item_id for i in eligible_catalog}) / len(eligible_catalog), 4)
        if eligible_catalog
        else 0.0
    )
    conflict_rate = round(total_conflicts / total_recs_checked, 4) if total_recs_checked else 0.0

    # Top 10 co-occurring pairs
    top_pairs: list[dict[str, Any]] = []
    if cf is not None:
        seen_pairs: set[tuple[str, str]] = set()
        raw_pairs = []
        for a, nbrs in cf.cooccurrence.items():
            for b, info in nbrs.items():
                key = (min(a, b), max(a, b))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                raw_pairs.append(
                    {
                        "item_a": cat_by_id[key[0]].title if key[0] in cat_by_id else key[0],
                        "item_b": cat_by_id[key[1]].title if key[1] in cat_by_id else key[1],
                        "count": int(info.get("count", 0)),
                        "sim": round(float(info.get("sim", 0.0)), 4),
                    }
                )
        top_pairs = sorted(raw_pairs, key=lambda r: (-r["count"], -r["sim"]))[:10]

    holdout = _run_leave_one_out_holdout(catalog, retriever, interactions_path, now=eval_now, k=5)

    assert conflict_rate == 0.0, f"Schedule conflict rate must be 0.0%, got {conflict_rate}"
    assert leakage_count == 0, f"Closed/expired leakage must be 0, got {leakage_count}"

    report: dict[str, Any] = {
        "evaluated_at_iso": eval_now.isoformat(),
        "eligible_catalog_count": len(eligible_catalog),
        "recommended_unique_items": len(recommended_ids),
        "catalog_coverage": coverage,
        "schedule_conflict_rate": conflict_rate,
        "closed_or_expired_leakage_count": leakage_count,
        "holdout_evaluation": holdout,
        "top_10_cooccurring_pairs": top_pairs,
        "personas": persona_reports,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run offline evaluation & write eval_report.json.")
    parser.add_argument(
        "--no-embedder",
        action="store_true",
        help="Skip loading SentenceTransformer model (fast CI mode).",
    )
    args = parser.parse_args(argv)

    report = run_evaluation(use_embedder=not args.no_embedder)
    out_path = settings.artifacts_dir / "eval_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Eval report saved -> {out_path}")
    print(f"  eligible_catalog_count: {report['eligible_catalog_count']}")
    print(f"  catalog_coverage: {report['catalog_coverage']:.2%} ({report['recommended_unique_items']}/{report['eligible_catalog_count']})")
    print(f"  schedule_conflict_rate: {report['schedule_conflict_rate']:.2%}")
    print(f"  closed_or_expired_leakage_count: {report['closed_or_expired_leakage_count']}")
    ho = report["holdout_evaluation"]
    print(
        f"  LOO Holdout (n={ho['evaluated_baskets']}): "
        f"Hybrid HitRate@5={ho['hybrid_hit_rate_at_5']:.4f}, NDCG@5={ho['hybrid_ndcg_at_5']:.4f} | "
        f"Pop HitRate@5={ho.get('popularity_hit_rate_at_5', 0.0):.4f}, NDCG@5={ho.get('popularity_ndcg_at_5', 0.0):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
