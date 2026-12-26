"""Phase-4 hybrid recommendation pipeline:

Stage 1: FAISS semantic retrieval (or trending fallback)
Stage 2: Smooth adaptive hybrid scoring (Semantic + Weighted Cosine CF + Time-decayed Trending)
Stage 3: Hard constraints, IOH crowd/slot/accessibility routing, proximity, MMR & upsell
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Iterable

import numpy as np

from src.config import (
    ACCESSIBILITY_BOOST,
    IOH_SLOT_BOOST,
    MAX_SAME_CATEGORY_PER_RAIL,
    MMR_LAMBDA,
)
from src.models.embedder import TextEmbedder
from src.models.retriever import InteractionSignal, SemanticRetriever
from src.ranking.constraints import (
    build_confirmed_intervals,
    build_unknown_batch_intervals,
    evaluate_item,
)
from src.ranking.reranker import (
    compute_proximity_multiplier,
    get_ioh_crowd_multiplier,
    is_accessible_friendly_lab,
    mmr_rerank,
    session_overlaps_slot,
    slot_window_datetimes,
)
from src.ranking.scorer import CFArtifacts, HybridScorer
from src.ranking.upsell import build_upsell_rail
from src.schemas.api import (
    HomeRecommendRequest,
    HomeRecommendResponse,
    ItineraryRecommendRequest,
    RecommendationRails,
    RecommendedItem,
)
from src.schemas.catalog import CatalogItem
from src.schemas.common import Role, SessionMode, Vertical

RETRIEVAL_TIMEOUT_SECONDS = 0.150


def _make_reason(item: CatalogItem, signal_mode: str, req: HomeRecommendRequest) -> str:
    if signal_mode == "onboarding_chips" and req.interests:
        return f"Matches your interest in {', '.join(req.interests[:2])}"
    if signal_mode == "zero_click_profile":
        detail = req.specialization or req.course or req.profession or "your profile"
        return f"Matches your {detail} background"
    if signal_mode == "interaction_vector":
        return "Matches workshops & topics you explored"
    return "Popular at Shaastra 2027"


def _build_item_tags(item: CatalogItem, extra_tags: Iterable[str] = ()) -> list[str]:
    """Ensure every response item carries clean, non-empty normalized tags."""
    tags: list[str] = []
    primary = (
        item.domain.value
        if item.domain is not None
        else item.show_category.value
        if item.show_category is not None
        else item.ioh_metadata.department
        if (item.ioh_metadata is not None and item.ioh_metadata.department)
        else item.category
    )
    if primary and primary.strip():
        tags.append(primary.strip())
    if item.is_online:
        tags.append("Online")
    for t in extra_tags:
        if t and t.strip() and t not in tags:
            tags.append(t.strip())
    return tags


class RecommendationService:
    """In-memory 3-stage hybrid recommender with graceful degradation."""

    def __init__(
        self,
        catalog: list[CatalogItem],
        retriever: SemanticRetriever | None,
        embedder: TextEmbedder | None,
        fallback_trending: dict[str, list[dict[str, object]]] | None = None,
        *,
        cf_artifacts: CFArtifacts | None = None,
        cache: Any | None = None,
        lambda_mmr: float = MMR_LAMBDA,
        max_same_category: int = MAX_SAME_CATEGORY_PER_RAIL,
        retrieval_timeout_seconds: float = RETRIEVAL_TIMEOUT_SECONDS,
        accuracy_profile: str = "fast",
        bm25_retriever: Any | None = None,
        use_bm25: bool = False,
        pooling_mode: str = "mean",
        pooling_tau: float = 0.1,
        max_cf_artifacts: Any | None = None,
        demographic_priors: Any | None = None,
        cf_model_name: str = "ease",
        use_calibration: bool = False,
        w_prior: float = 0.25,
        cross_encoder: Any | None = None,
        enriched_by_id: dict[str, Any] | None = None,
        use_cross_encoder: bool = False,
        ce_mode: str = "blend",
        w_ce: float = 0.35,
        ltr_bundle: Any | None = None,
        use_ltr: bool = False,
    ) -> None:
        self.catalog = catalog
        self.catalog_by_id: dict[str, CatalogItem] = {item.item_id: item for item in catalog}
        self.retriever = retriever
        self.embedder = embedder
        self.fallback_trending = fallback_trending or {}
        self.cf_artifacts = cf_artifacts
        self.scorer = HybridScorer(cf_artifacts)
        self.cache = cache
        self.lambda_mmr = lambda_mmr
        self.max_same_category = max_same_category
        self.retrieval_timeout_seconds = retrieval_timeout_seconds
        self.accuracy_profile = accuracy_profile
        self.bm25_retriever = bm25_retriever
        self.use_bm25 = use_bm25
        self.pooling_mode = pooling_mode
        self.pooling_tau = pooling_tau
        self.max_cf_artifacts = max_cf_artifacts
        self.demographic_priors = demographic_priors
        self.cf_model_name = cf_model_name
        self.use_calibration = use_calibration
        self.w_prior = w_prior
        self.cross_encoder = cross_encoder
        self.enriched_by_id = enriched_by_id
        self.use_cross_encoder = use_cross_encoder
        self.ce_mode = ce_mode
        self.w_ce = w_ce
        self.ltr_bundle = ltr_bundle
        self.use_ltr = use_ltr

        # Precompute once at init instead of rebuilding 3x per /home request
        self._embeddings_by_id: dict[str, np.ndarray] | None = (
            {
                item.item_id: retriever.embeddings[pos]
                for pos, item in enumerate(retriever.items)
            }
            if retriever is not None
            else None
        )
        self._fallback_score_map: dict[str, float] = {}
        for rail_entries in self.fallback_trending.values():
            for entry in rail_entries:
                iid = str(entry.get("item_id", ""))
                if iid:
                    self._fallback_score_map[iid] = min(1.0, max(0.0, float(entry.get("score", 0.5))))

        # Pre-build static fallback template once at init for O(1) event-loop-safe returns
        self._static_fallback_rails = RecommendationRails(
            workshops=self._build_static_rail(Vertical.WORKSHOP),
            events=self._build_static_rail(Vertical.EVENT),
            ioh_labs=self._build_static_rail(Vertical.IOH),
            upsells=[],
        )

    def _build_static_rail(self, vertical: Vertical) -> list[RecommendedItem]:
        rail_items: list[RecommendedItem] = []
        for item, score in self._fallback_candidates(vertical):
            if not item.is_active or item.registration_status.value == "CLOSED":
                continue
            if item.seats_remaining is not None and item.seats_remaining == 0:
                continue
            rail_items.append(
                RecommendedItem(
                    item_id=item.item_id,
                    title=item.title,
                    vertical=item.vertical,
                    score=round(score, 4),
                    reason="Popular at Shaastra 2027",
                    available_sessions=list(item.sessions),
                    tags=_build_item_tags(item),
                )
            )
        return rail_items

    @property
    def cf_loaded(self) -> bool:
        return (self.cf_artifacts is not None) or (self.max_cf_artifacts is not None)

    def _fallback_candidates(self, vertical: Vertical) -> list[tuple[CatalogItem, float]]:
        rail_map = {
            Vertical.WORKSHOP: "workshops",
            Vertical.EVENT: "events",
            Vertical.IOH: "ioh_labs",
        }
        rail_key = rail_map.get(vertical, "")
        entries = self.fallback_trending.get(rail_key, [])
        pairs: list[tuple[CatalogItem, float]] = []
        seen: set[str] = set()
        for entry in entries:
            iid = str(entry.get("item_id", ""))
            item = self.catalog_by_id.get(iid)
            if item is not None and item.vertical == vertical:
                pairs.append((item, min(1.0, max(0.0, float(entry.get("score", 0.5))))))
                seen.add(iid)
        for item in self.catalog:
            if item.vertical == vertical and item.item_id not in seen:
                pairs.append((item, 0.5))
        return pairs

    def _synthesize_interactions(
        self,
        req: HomeRecommendRequest,
        explicit_interactions: Iterable[InteractionSignal],
        clean_cart: list[str],
        clean_pending: list[str],
    ) -> list[InteractionSignal]:
        provided = list(explicit_interactions)
        if provided:
            return provided
        signals: list[InteractionSignal] = []
        for iid in req.registered_item_ids:
            signals.append(InteractionSignal(item_id=iid, weight=10.0, hours_ago=0.0))
        for iid in dict.fromkeys(clean_cart + clean_pending):
            signals.append(InteractionSignal(item_id=iid, weight=5.0, hours_ago=0.0))
        return signals

    def _compute_user_vec(
        self,
        req: HomeRecommendRequest,
        interactions: Iterable[InteractionSignal] = (),
    ) -> tuple[object | None, str]:
        if self.retriever is None:
            return None, "fallback_trending"
        is_max = self.accuracy_profile == "max"
        try:
            return self.retriever.build_user_vector(
                embedder=self.embedder,
                interests=req.interests,
                role=req.role.value,
                specialization=req.specialization,
                course=req.course,
                profession=req.profession,
                interactions=interactions,
                use_query_prefix=is_max,
                use_normalized_profile=is_max,
            )
        except Exception:
            return None, "fallback_error"

    def _build_bm25_query(self, req: HomeRecommendRequest, signal_mode: str) -> str:
        from src.etl.normalize_profile import normalize_user_profile

        role_to_class = {
            "school_student": "SCHOOL",
            "industry": "PROFESSIONAL",
            "college_student": "COLLEGE",
            "general_public": None,
        }
        parts: list[str] = []
        if signal_mode == "interaction_vector":
            seen_ids: set[str] = set()
            for iid in list(req.registered_item_ids) + list(req.cart_item_ids) + list(req.pending_workshop_ids):
                if iid in seen_ids or iid.startswith("passport-"):
                    continue
                seen_ids.add(iid)
                item = self.catalog_by_id.get(iid)
                if item is not None:
                    parts.append(item.title)
                    parts.append(item.category)
        else:
            norm = normalize_user_profile(
                specialization=req.specialization,
                course=req.course,
                profession=req.profession,
                user_class=role_to_class.get(req.role.value),
                interests=req.interests,
            )
            if norm.query_text:
                parts.append(norm.query_text)
        if req.interests:
            parts.extend(req.interests)
        for val in (req.specialization, req.course, req.profession):
            if val and val.strip():
                parts.append(val.strip())
        return " ".join(parts).strip()

    def _retrieve_ranked_for_vertical(
        self,
        vertical: Vertical,
        req: HomeRecommendRequest,
        *,
        user_vec_cache: tuple[object | None, str],
        seed_weights: dict[str, float] | None = None,
    ) -> tuple[list[tuple[CatalogItem, float]], str]:
        user_vec, signal_mode = user_vec_cache
        if self.retriever is None or user_vec is None:
            return self._fallback_candidates(vertical), signal_mode

        t0 = time.perf_counter()
        try:
            hits = self.retriever.search(user_vec, verticals={vertical})

            # Apply multi-interest pooling FIRST (only on active interaction_vector with indexed seeds)
            if (
                self.accuracy_profile == "max"
                and signal_mode == "interaction_vector"
                and self.pooling_mode in {"max", "lse"}
                and seed_weights
                and any(sid in self.retriever.item_id_to_pos for sid, w in seed_weights.items() if w > 0.0)
            ):
                mi_scores = self.retriever.score_candidates_multi_interest(
                    seed_weights,
                    [item.item_id for item, _ in hits],
                    tau=self.pooling_tau,
                )
                mi_key = "sim_max" if self.pooling_mode == "max" else "sim_lse"
                hits = [(item, float(mi_scores[item.item_id][mi_key])) for item, _ in hits]
                hits.sort(key=lambda x: (-x[1], x[0].item_id))

            # Apply BM25 RRF fusion ON TOP of pooled dense scores (dropping zero-BM25 docs from ranks!)
            if (
                self.accuracy_profile == "max"
                and self.use_bm25
                and self.bm25_retriever is not None
                and hits
            ):
                from src.models.bm25_retriever import rrf_fuse, scores_to_ranks

                q_text = self._build_bm25_query(req, signal_mode)
                cand_ids = [item.item_id for item, _ in hits]
                bm25_scores = self.bm25_retriever.score_query(q_text, cand_ids)
                if any(v > 0.0 for v in bm25_scores.values()):
                    dense_scores = {item.item_id: float(s) for item, s in hits}
                    bm25_ranks = scores_to_ranks(bm25_scores, drop_zero=True)
                    fused = rrf_fuse(
                        scores_to_ranks(dense_scores, drop_zero=False),
                        bm25_ranks,
                        k=60,
                    )
                    max_rrf = max(fused.values(), default=1.0) or 1.0
                    hits = [
                        (
                            item,
                            0.75 * max(0.0, float(s)) + 0.25 * (fused.get(item.item_id, 0.0) / max_rrf),
                        )
                        for item, s in hits
                    ]
                    hits.sort(key=lambda x: (-x[1], x[0].item_id))

            if (time.perf_counter() - t0) > self.retrieval_timeout_seconds:
                return self._fallback_candidates(vertical), "fallback_timeout"
            return hits, signal_mode
        except Exception:
            return self._fallback_candidates(vertical), "fallback_error"

    def _score_filter_and_rerank(
        self,
        candidates: list[tuple[CatalogItem, float]],
        req: HomeRecommendRequest,
        *,
        signal_mode: str,
        confirmed_intervals: list[tuple[datetime, datetime]],
        seed_weights: dict[str, float],
        active_day: str | None = None,
        limit: int | None = None,
        apply_mmr: bool = True,
        now: datetime | None = None,
        user_vec: np.ndarray | None = None,
    ) -> list[RecommendedItem]:
        reg_set = set(req.registered_item_ids)
        cart_pending_set = (set(req.cart_item_ids) | set(req.pending_workshop_ids)) - reg_set
        attending_set = set(req.attending_days) if req.attending_days else None
        anchor_items = [
            self.catalog_by_id[iid]
            for iid in req.registered_item_ids
            if iid in self.catalog_by_id
        ]
        use_hybrid = signal_mode in {
            "interaction_vector",
            "onboarding_chips",
            "zero_click_profile",
        }
        slot_window = (
            slot_window_datetimes(req.ioh_selected_slot)
            if req.ioh_selected_slot is not None
            else None
        )
        slot_iso_date = slot_window[0].date().isoformat() if slot_window is not None else None

        soft_intervals = (
            build_unknown_batch_intervals(
                req.registered_item_ids,
                self.catalog_by_id,
                req.selected_session_labels,
            )
            if req.allow_unknown_batch_soft_warning
            else None
        )

        # Evaluate hard filters first so calibration operates strictly over eligible candidates
        eligible_rows: list[tuple[CatalogItem, float, Any]] = []
        for item, raw_score in candidates:
            res = evaluate_item(
                item,
                role=req.role,
                registered_item_ids=reg_set,
                cart_or_pending_ids=cart_pending_set,
                confirmed_intervals=confirmed_intervals,
                catalog_by_id=self.catalog_by_id,
                attending_days=attending_set,
                active_day=active_day,
                now=now,
                soft_warning_intervals=soft_intervals,
            )
            if not res.allowed:
                continue
            eligible_rows.append((item, float(raw_score), res))

        calibrated_scores: dict[str, float] | None = None
        if use_hybrid and self.accuracy_profile == "max" and self.use_calibration and eligible_rows:
            from src.etl.normalize_profile import normalize_user_profile
            from src.ranking.scorer import log1p_norm, score_calibrated_pool

            cids = [item.item_id for item, _, _ in eligible_rows]
            sems = [raw_s for _, raw_s, _ in eligible_rows]
            has_seeds = bool(
                {k: v for k, v in seed_weights.items() if v > 0.0 and k not in set(cids)}
            ) or bool(seed_weights)
            if self.max_cf_artifacts is not None:
                cf_arr = self.max_cf_artifacts.score_seeds(
                    cids, seed_weights, model_name=self.cf_model_name
                ).tolist()
                pop_arr = self.max_cf_artifacts.log_pop_scores(cids).tolist()
            else:
                cf_arr = (
                    [self.scorer.cf.cf_score_for_user(cid, seed_weights) for cid in cids]
                    if self.scorer.cf is not None
                    else None
                )
                if self.scorer.cf is not None:
                    raw_pops = [
                        float(self.scorer.cf.item_stats.get(cid, {}).get("trending_score", 0.0))
                        for cid in cids
                    ]
                    max_p = max(raw_pops, default=1.0)
                    pop_arr = [log1p_norm(p, max_p) for p in raw_pops]
                else:
                    pop_arr = [0.0 for _ in cids]

            prior_arr: list[float] | None = None
            if (
                self.demographic_priors is not None
                and not has_seeds
                and signal_mode == "zero_click_profile"
                and eligible_rows[0][0].vertical == Vertical.WORKSHOP
            ):
                role_to_class = {
                    "school_student": "SCHOOL",
                    "industry": "PROFESSIONAL",
                    "college_student": "COLLEGE",
                    "general_public": None,
                }
                norm = normalize_user_profile(
                    specialization=req.specialization,
                    course=req.course,
                    profession=req.profession,
                    user_class=role_to_class.get(req.role.value),
                )
                prior_arr = [
                    self.demographic_priors.get_prior(cid, norm.primary_branch, norm.year_tier)
                    for cid in cids
                ]
            calibrated_scores = score_calibrated_pool(
                cids,
                sems,
                cf_scores=cf_arr,
                pop_scores=pop_arr,
                prior_scores=prior_arr,
                has_seeds=bool(seed_weights),
                w_prior=self.w_prior,
            )

        # Phase 2.5 Full-Catalog Cross-Encoder Reranking (profile="max" only)
        cand_items = [item for item, _, _ in eligible_rows]
        cids = [item.item_id for item in cand_items]
        ce_cal: dict[str, float] = {}

        if (
            use_hybrid
            and self.accuracy_profile == "max"
            and self.use_cross_encoder
            and self.cross_encoder is not None
            and eligible_rows
        ):
            from src.models.reranker_ce import build_user_card
            from src.ranking.scorer import score_calibrated_pool

            seed_item_objs = [
                self.catalog_by_id[sid]
                for sid in seed_weights
                if sid in self.catalog_by_id
            ]
            user_card = build_user_card(
                role=req.role.value,
                specialization=req.specialization,
                course=req.course,
                profession=req.profession,
                interests=req.interests,
                seed_items=seed_item_objs,
                enriched_by_id=self.enriched_by_id,
                is_person_with_disability=req.is_person_with_disability,
            )
            vert = cand_items[0].vertical
            w_ce_clamped = min(1.0, max(0.0, float(self.w_ce)))
            if self.ltr_bundle is not None and getattr(self.ltr_bundle, "cross_vertical", None):
                cv_cfg = self.ltr_bundle.cross_vertical
                if vert == Vertical.IOH and "w_ce_ioh" in cv_cfg:
                    w_ce_clamped = min(1.0, max(0.0, float(cv_cfg["w_ce_ioh"])))
                elif vert == Vertical.EVENT and "w_ce_ev" in cv_cfg:
                    w_ce_clamped = min(1.0, max(0.0, float(cv_cfg["w_ce_ev"])))
                elif vert == Vertical.WORKSHOP and "w_ce_ws" in cv_cfg:
                    w_ce_clamped = min(1.0, max(0.0, float(cv_cfg["w_ce_ws"])))

            ltr_active_for_ws = bool(
                self.use_ltr
                and self.ltr_bundle is not None
                and vert == Vertical.WORKSHOP
                and (
                    (self.ltr_bundle.warm is not None and seed_weights and signal_mode == "interaction_vector")
                    or (self.ltr_bundle.zeroclick is not None and signal_mode == "zero_click_profile")
                )
            )
            # Skip cross-encoder inference when vertical weight is 0.0 and LTR is inactive
            if self.ce_mode != "only" and w_ce_clamped == 0.0 and not ltr_active_for_ws:
                ce_raw, ce_cal = {}, {cid: 0.5 for cid in cids}
            else:
                ce_raw, ce_cal = self.cross_encoder.score_candidates(
                    user_card, cand_items, self.enriched_by_id
                )
            if self.ce_mode == "only":
                ce_list = [ce_raw[cid] for cid in cids]
                # Replace dense semantic score with raw CE logits inside calibration
                if self.max_cf_artifacts is not None:
                    cf_arr = self.max_cf_artifacts.score_seeds(
                        cids, seed_weights, model_name=self.cf_model_name
                    ).tolist()
                    pop_arr = self.max_cf_artifacts.log_pop_scores(cids).tolist()
                else:
                    cf_arr = None
                    pop_arr = [0.0 for _ in cids]
                prior_arr_ce: list[float] | None = None
                if (
                    self.demographic_priors is not None
                    and not seed_weights
                    and signal_mode == "zero_click_profile"
                    and cand_items[0].vertical == Vertical.WORKSHOP
                ):
                    from src.etl.normalize_profile import normalize_user_profile

                    role_to_class = {
                        "school_student": "SCHOOL",
                        "industry": "PROFESSIONAL",
                        "college_student": "COLLEGE",
                        "general_public": None,
                    }
                    norm = normalize_user_profile(
                        specialization=req.specialization,
                        course=req.course,
                        profession=req.profession,
                        user_class=role_to_class.get(req.role.value),
                    )
                    prior_arr_ce = [
                        self.demographic_priors.get_prior(cid, norm.primary_branch, norm.year_tier)
                        for cid in cids
                    ]
                calibrated_scores = score_calibrated_pool(
                    cids,
                    ce_list,
                    cf_scores=cf_arr,
                    pop_scores=pop_arr,
                    prior_scores=prior_arr_ce,
                    has_seeds=bool(seed_weights),
                    w_prior=self.w_prior,
                )
            else:
                # Blend calibrated CE score smoothly on top of Phase 2.4 calibrated scores
                base_map = calibrated_scores if calibrated_scores is not None else {
                    item.item_id: self.scorer.score_item(
                        item.item_id,
                        semantic_score=raw_s,
                        seed_item_weights=seed_weights,
                        fallback_trending_score=self._fallback_score_map.get(item.item_id),
                    )
                    for item, raw_s, _ in eligible_rows
                }
                calibrated_scores = {
                    cid: round((1.0 - w_ce_clamped) * base_map[cid] + w_ce_clamped * ce_cal[cid], 6)
                    for cid in cids
                }

        # Optional linear LTR override for workshop vertical (runs even if CE is disabled/failed)
        if (
            use_hybrid
            and self.accuracy_profile == "max"
            and self.use_ltr
            and self.ltr_bundle is not None
            and eligible_rows
            and cand_items[0].vertical == Vertical.WORKSHOP
        ):
            ltr_model = (
                self.ltr_bundle.warm
                if (seed_weights and signal_mode == "interaction_vector")
                else (
                    self.ltr_bundle.zeroclick
                    if signal_mode == "zero_click_profile"
                    else None
                )
            )
            if ltr_model is not None:
                from src.etl.normalize_profile import normalize_user_profile
                from src.models.priors import year_difficulty_match
                from src.ranking.scorer import zscore_sigmoid

                bm25_raw = (
                    self.bm25_retriever.score_query(self._build_bm25_query(req, signal_mode), cids)
                    if self.bm25_retriever is not None
                    else {}
                )
                max_b = max(bm25_raw.values(), default=0.0)
                sem_raw_map = {item.item_id: raw_s for item, raw_s, _ in eligible_rows}
                # Compute raw (pre-BM25-blend) dense cosine scores when user_vec is available
                raw_dense_map: dict[str, float] = {}
                if user_vec is not None and self._embeddings_by_id is not None:
                    q_arr = np.asarray(user_vec, dtype=np.float32)
                    q_norm = float(np.linalg.norm(q_arr))
                    if q_norm > 0.0:
                        q_unit = q_arr / q_norm
                        for cid in cids:
                            vec = self._embeddings_by_id.get(cid)
                            if vec is not None:
                                raw_dense_map[cid] = float(np.dot(vec, q_unit))

                mi_scores = (
                    self.retriever.score_candidates_multi_interest(seed_weights, cids, tau=self.pooling_tau)
                    if (self.retriever is not None and seed_weights)
                    else {}
                )
                cf_cal_map: dict[str, np.ndarray] = {}
                if self.max_cf_artifacts is not None and seed_weights:
                    for cm in ("rp3beta", "ease", "ppmi", "cosine"):
                        cf_cal_map[cm] = zscore_sigmoid(
                            self.max_cf_artifacts.score_seeds(cids, seed_weights, model_name=cm)
                        )
                pop_list = (
                    self.max_cf_artifacts.log_pop_scores(cids).tolist()
                    if self.max_cf_artifacts is not None
                    else [0.0 for _ in cids]
                )
                role_to_class = {
                    "school_student": "SCHOOL",
                    "industry": "PROFESSIONAL",
                    "college_student": "COLLEGE",
                    "general_public": None,
                }
                norm = normalize_user_profile(
                    specialization=req.specialization,
                    course=req.course,
                    profession=req.profession,
                    user_class=role_to_class.get(req.role.value),
                )
                pr_cal = (
                    zscore_sigmoid(
                        np.asarray(
                            [self.demographic_priors.get_prior(cid, norm.primary_branch, norm.year_tier) for cid in cids],
                            dtype=np.float64,
                        )
                    )
                    if self.demographic_priors is not None
                    else np.full(len(cids), 0.5)
                )
                seed_domains = {
                    self.catalog_by_id[s].domain
                    for s in seed_weights
                    if s in self.catalog_by_id and self.catalog_by_id[s].domain is not None
                }
                feat_dicts: list[dict[str, float]] = []
                for idx, item in enumerate(cand_items):
                    cid = item.item_id
                    en = self.enriched_by_id.get(cid) if self.enriched_by_id else None
                    branches = [
                        b.value if hasattr(b, "value") else str(b)
                        for b in (getattr(en, "target_branches", []) or [])
                    ]
                    diff = getattr(en, "difficulty", None)
                    diff_s = diff.value if hasattr(diff, "value") else (str(diff) if diff else None)
                    prereq_val = 0.0
                    if item.prerequisite_ids:
                        prereq_val = 1.0 if all(p in (reg_set | cart_pending_set) for p in item.prerequisite_ids) else -1.0
                    dense_fallback = raw_dense_map.get(cid, sem_raw_map.get(cid, 0.0))
                    feat_dicts.append(
                        {
                            "sim_dense_lse": float(mi_scores.get(cid, {}).get("sim_lse", dense_fallback)),
                            "sim_dense_max": float(mi_scores.get(cid, {}).get("sim_max", dense_fallback)),
                            "sim_dense_mean": float(mi_scores.get(cid, {}).get("sim_mean", dense_fallback)),
                            "sim_bm25_norm": (float(bm25_raw.get(cid, 0.0)) / max_b) if max_b > 0.0 else 0.0,
                            "ce_large_cal": float(ce_cal.get(cid, 0.5)),
                            "cf_rp3beta_cal": float(cf_cal_map["rp3beta"][idx]) if "rp3beta" in cf_cal_map else 0.5,
                            "cf_ease_cal": float(cf_cal_map["ease"][idx]) if "ease" in cf_cal_map else 0.5,
                            "cf_ppmi_cal": float(cf_cal_map["ppmi"][idx]) if "ppmi" in cf_cal_map else 0.5,
                            "cf_cosine_cal": float(cf_cal_map["cosine"][idx]) if "cosine" in cf_cal_map else 0.5,
                            "log_pop": float(pop_list[idx]),
                            "branch_prior_cal": float(pr_cal[idx]),
                            "branch_match": 1.0 if norm.primary_branch in branches else 0.0,
                            "year_difficulty_match": float(year_difficulty_match(norm.year_tier, diff_s)),
                            "same_domain_as_seed": 1.0 if (item.domain is not None and item.domain in seed_domains) else 0.0,
                            "is_prereq_next": prereq_val,
                        }
                    )
                ltr_scores = ltr_model.score_dict_list(feat_dicts)
                calibrated_scores = {cid: round(s, 6) for cid, s in zip(cids, ltr_scores)}

        items_out: list[RecommendedItem] = []
        for item, raw_score, res in eligible_rows:
            eff_sem = float(raw_score)
            if calibrated_scores is not None and item.item_id in calibrated_scores:
                base_score = calibrated_scores[item.item_id]
            elif use_hybrid:
                base_score = self.scorer.score_item(
                    item.item_id,
                    semantic_score=eff_sem,
                    seed_item_weights=seed_weights,
                    fallback_trending_score=self._fallback_score_map.get(item.item_id),
                )
            else:
                base_score = eff_sem

            multiplier = res.score_multiplier
            extra_tags = list(res.tags)
            sessions_for_item = res.available_sessions

            if item.vertical == Vertical.IOH:
                crowd_mult, _crowd_level = get_ioh_crowd_multiplier(item, self.cache)
                multiplier *= crowd_mult

                if req.ioh_selected_slot is not None:
                    matching_sessions = [
                        s for s in sessions_for_item if session_overlaps_slot(s, req.ioh_selected_slot)
                    ]
                    if matching_sessions:
                        multiplier *= IOH_SLOT_BOOST
                        sessions_for_item = matching_sessions
                    elif active_day is not None and slot_iso_date == active_day:
                        continue

                if req.is_person_with_disability and is_accessible_friendly_lab(item):
                    multiplier *= ACCESSIBILITY_BOOST
                    extra_tags.append("Accessible")

            prox_mult, is_nearby = compute_proximity_multiplier(
                item, sessions_for_item, anchor_items
            )
            multiplier *= prox_mult
            if is_nearby:
                extra_tags.append("Nearby")

            final_score = round(base_score * multiplier, 4)
            reason = _make_reason(item, signal_mode, req)
            if "Watch Live (Spectator)" in extra_tags:
                reason = "Offline showcase open for spectators"

            items_out.append(
                RecommendedItem(
                    item_id=item.item_id,
                    title=item.title,
                    vertical=item.vertical,
                    score=final_score,
                    reason=reason,
                    available_sessions=sessions_for_item,
                    tags=_build_item_tags(item, extra_tags),
                )
            )

        items_out.sort(key=lambda r: (-r.score, r.title))
        if apply_mmr and limit is not None:
            return mmr_rerank(
                items_out,
                catalog_by_id=self.catalog_by_id,
                embeddings_by_id=self._embeddings_by_id,
                limit=limit,
                lambda_mmr=self.lambda_mmr,
                max_same_category=self.max_same_category,
            )
        return items_out[:limit] if limit is not None else items_out

    def build_fallback_home_response(
        self,
        req: HomeRecommendRequest,
        *,
        strategy: str = "fallback_trending",
        now: datetime | None = None,
    ) -> HomeRecommendResponse:
        """Return the pre-built static fallback response in O(1) with zero filtering/MMR."""
        _ = now
        k = req.top_k_per_rail
        return HomeRecommendResponse(
            user_id=req.user_id,
            strategy=strategy,
            rails=RecommendationRails(
                workshops=self._static_fallback_rails.workshops[:k],
                events=self._static_fallback_rails.events[:k],
                ioh_labs=self._static_fallback_rails.ioh_labs[:k],
                upsells=[],
            ),
        )

    def _build_constrained_baseline_response(
        self,
        req: HomeRecommendRequest,
        *,
        strategy: str = "baseline_trending",
        now: datetime | None = None,
    ) -> HomeRecommendResponse:
        """Constraint-filtered popularity baseline used for A/B routing and cold-start."""
        reg_set = set(req.registered_item_ids)
        clean_cart = [iid for iid in req.cart_item_ids if iid not in reg_set]
        clean_pending = [iid for iid in req.pending_workshop_ids if iid not in reg_set]
        hard_reg_ids = req.registered_item_ids
        if req.allow_unknown_batch_soft_warning:
            hard_reg_ids = [
                iid
                for iid in req.registered_item_ids
                if not (
                    (it := self.catalog_by_id.get(iid)) is not None
                    and it.session_mode == SessionMode.CHOOSE_ONE
                    and not req.selected_session_labels.get(iid, "").strip()
                )
            ]
        confirmed_intervals = build_confirmed_intervals(
            hard_reg_ids,
            self.catalog_by_id,
            req.selected_session_labels,
        )
        rails = {}
        for vertical, rail_key in (
            (Vertical.WORKSHOP, "workshops"),
            (Vertical.EVENT, "events"),
            (Vertical.IOH, "ioh_labs"),
        ):
            rails[rail_key] = self._score_filter_and_rerank(
                self._fallback_candidates(vertical),
                req,
                signal_mode=strategy,
                confirmed_intervals=confirmed_intervals,
                seed_weights={},
                limit=req.top_k_per_rail,
                apply_mmr=False,
                now=now,
            )
        upsells = build_upsell_rail(
            passport_tier_rank=req.passport_tier_rank,
            pending_passport_type=req.pending_passport_type,
            registered_item_ids=req.registered_item_ids,
            cart_item_ids=clean_cart,
            pending_workshop_ids=clean_pending,
            catalog_by_id=self.catalog_by_id,
            viewed_item_ids=req.viewed_item_ids,
            bookmarked_item_ids=req.bookmarked_item_ids,
        )
        return HomeRecommendResponse(
            user_id=req.user_id,
            strategy=strategy,
            rails=RecommendationRails(
                workshops=rails["workshops"],
                events=rails["events"],
                ioh_labs=rails["ioh_labs"],
                upsells=upsells,
            ),
        )

    def recommend_home(
        self,
        req: HomeRecommendRequest,
        *,
        interactions: Iterable[InteractionSignal] = (),
        now: datetime | None = None,
        force_baseline: bool = False,
    ) -> HomeRecommendResponse:
        if force_baseline:
            return self._build_constrained_baseline_response(
                req, strategy="baseline_trending", now=now
            )

        reg_set = set(req.registered_item_ids)
        clean_cart = [iid for iid in req.cart_item_ids if iid not in reg_set]
        clean_pending = [iid for iid in req.pending_workshop_ids if iid not in reg_set]
        hard_reg_ids = req.registered_item_ids
        if req.allow_unknown_batch_soft_warning:
            hard_reg_ids = [
                iid
                for iid in req.registered_item_ids
                if not (
                    (it := self.catalog_by_id.get(iid)) is not None
                    and it.session_mode == SessionMode.CHOOSE_ONE
                    and not req.selected_session_labels.get(iid, "").strip()
                )
            ]
        confirmed_intervals = build_confirmed_intervals(
            hard_reg_ids,
            self.catalog_by_id,
            req.selected_session_labels,
        )
        seed_weights = self.scorer.build_seed_weights(
            req.registered_item_ids,
            clean_cart + clean_pending,
        )
        synth_interactions = self._synthesize_interactions(
            req, interactions, clean_cart, clean_pending
        )

        t0 = time.perf_counter()
        user_vec_cache = self._compute_user_vec(req, synth_interactions)
        if (time.perf_counter() - t0) > self.retrieval_timeout_seconds:
            user_vec_cache = (None, "fallback_timeout")

        ws_cands, ws_mode = self._retrieve_ranked_for_vertical(
            Vertical.WORKSHOP, req, user_vec_cache=user_vec_cache, seed_weights=seed_weights
        )
        ev_cands, ev_mode = self._retrieve_ranked_for_vertical(
            Vertical.EVENT, req, user_vec_cache=user_vec_cache, seed_weights=seed_weights
        )
        ioh_cands, ioh_mode = self._retrieve_ranked_for_vertical(
            Vertical.IOH, req, user_vec_cache=user_vec_cache, seed_weights=seed_weights
        )

        workshops = self._score_filter_and_rerank(
            ws_cands,
            req,
            signal_mode=ws_mode,
            confirmed_intervals=confirmed_intervals,
            seed_weights=seed_weights,
            limit=req.top_k_per_rail,
            now=now,
            user_vec=user_vec_cache[0],
        )
        events = self._score_filter_and_rerank(
            ev_cands,
            req,
            signal_mode=ev_mode,
            confirmed_intervals=confirmed_intervals,
            seed_weights=seed_weights,
            limit=req.top_k_per_rail,
            now=now,
        )
        ioh_labs = self._score_filter_and_rerank(
            ioh_cands,
            req,
            signal_mode=ioh_mode,
            confirmed_intervals=confirmed_intervals,
            seed_weights=seed_weights,
            limit=req.top_k_per_rail,
            now=now,
        )
        upsells = build_upsell_rail(
            passport_tier_rank=req.passport_tier_rank,
            pending_passport_type=req.pending_passport_type,
            registered_item_ids=req.registered_item_ids,
            cart_item_ids=clean_cart,
            pending_workshop_ids=clean_pending,
            catalog_by_id=self.catalog_by_id,
            viewed_item_ids=req.viewed_item_ids,
            bookmarked_item_ids=req.bookmarked_item_ids,
        )

        is_semantic = ws_mode in {
            "interaction_vector",
            "onboarding_chips",
            "zero_click_profile",
        }
        strategy = (
            "hybrid_v1"
            if (is_semantic and self.cf_loaded)
            else "semantic_v1"
            if is_semantic
            else ws_mode
        )
        return HomeRecommendResponse(
            user_id=req.user_id,
            strategy=strategy,
            rails=RecommendationRails(
                workshops=workshops,
                events=events,
                ioh_labs=ioh_labs,
                upsells=upsells,
            ),
        )

    def recommend_similar(
        self,
        item_id: str,
        *,
        role: str = "general_public",
        registered_item_ids: list[str] | None = None,
        passport_tier_rank: int = 0,
        now: datetime | None = None,
    ) -> list[RecommendedItem]:
        """Return up to 4 cross-vertical items pairing well with `item_id`."""
        anchor = self.catalog_by_id.get(item_id)
        if anchor is None:
            raise KeyError(item_id)

        role_enum = Role(role) if role in {r.value for r in Role} else Role.GENERAL_PUBLIC
        reg_ids = list(registered_item_ids or [])
        confirmed_intervals = build_confirmed_intervals(reg_ids, self.catalog_by_id)
        reg_set = set(reg_ids)
        seed_weights = {item_id: 10.0}

        req = HomeRecommendRequest(
            user_id="similar_lookup",
            role=role_enum,
            registered_item_ids=reg_ids,
            passport_tier_rank=passport_tier_rank,
        )

        def _pick_vertical(target_v: Vertical, quota: int) -> list[RecommendedItem]:
            if self.retriever is not None and item_id in self.retriever.item_id_to_pos:
                cands = self.retriever.similar_to_item(item_id, verticals={target_v})
                mode = "interaction_vector"
            else:
                cands = [
                    (i, s) for i, s in self._fallback_candidates(target_v) if i.item_id != item_id
                ]
                mode = "fallback_trending"
            picked = self._score_filter_and_rerank(
                cands,
                req,
                signal_mode=mode,
                confirmed_intervals=confirmed_intervals,
                seed_weights=seed_weights,
                limit=quota,
                apply_mmr=False,
                now=now,
            )
            for p in picked:
                p.reason = f"Pairs well with {anchor.title}"
            return picked

        results: list[RecommendedItem] = []
        target_ev = Vertical.WORKSHOP if anchor.vertical == Vertical.EVENT else Vertical.EVENT
        results.extend(_pick_vertical(target_ev, 1))
        results.extend(_pick_vertical(Vertical.IOH, 2))

        upsells = build_upsell_rail(
            passport_tier_rank=passport_tier_rank,
            pending_passport_type=None,
            registered_item_ids=list(reg_set | {item_id}),
            cart_item_ids=[],
            pending_workshop_ids=[],
            catalog_by_id=self.catalog_by_id,
        )
        if upsells:
            results.append(upsells[0])

        return results[:4]

    def recommend_itinerary(
        self,
        req: ItineraryRecommendRequest,
        *,
        interactions: Iterable[InteractionSignal] = (),
        now: datetime | None = None,
    ) -> list[RecommendedItem]:
        """Return chronologically sorted, conflict-free recommendations for `active_day`.

        For `SessionMode.ALL_REQUIRED` items, ALL sessions in `available_sessions`
        must be free, ALL are marked occupied, and ALL are returned on the card.
        """
        reg_set = set(req.registered_item_ids)
        clean_cart = [iid for iid in req.cart_item_ids if iid not in reg_set]
        clean_pending = [iid for iid in req.pending_workshop_ids if iid not in reg_set]
        hard_reg_ids = req.registered_item_ids
        if req.allow_unknown_batch_soft_warning:
            hard_reg_ids = [
                iid
                for iid in req.registered_item_ids
                if not (
                    (it := self.catalog_by_id.get(iid)) is not None
                    and it.session_mode == SessionMode.CHOOSE_ONE
                    and not req.selected_session_labels.get(iid, "").strip()
                )
            ]
        confirmed_intervals = build_confirmed_intervals(
            hard_reg_ids,
            self.catalog_by_id,
            req.selected_session_labels,
        )
        seed_weights = self.scorer.build_seed_weights(
            req.registered_item_ids,
            clean_cart + clean_pending,
        )
        synth_interactions = self._synthesize_interactions(
            req, interactions, clean_cart, clean_pending
        )
        user_vec_cache = self._compute_user_vec(req, synth_interactions)

        all_items: list[RecommendedItem] = []
        for vertical in (Vertical.WORKSHOP, Vertical.EVENT, Vertical.IOH):
            cands, mode = self._retrieve_ranked_for_vertical(
                vertical,
                req,
                user_vec_cache=user_vec_cache,
                seed_weights=seed_weights,
            )
            all_items.extend(
                self._score_filter_and_rerank(
                    cands,
                    req,
                    signal_mode=mode,
                    confirmed_intervals=confirmed_intervals,
                    seed_weights=seed_weights,
                    active_day=req.active_day,
                    limit=req.top_k_per_rail,
                    apply_mmr=False,
                    now=now,
                    user_vec=user_vec_cache[0],
                )
            )

        all_items.sort(key=lambda r: (-r.score, r.title))
        selected: list[RecommendedItem] = []
        occupied = list(confirmed_intervals)

        for cand in all_items:
            if not cand.available_sessions:
                continue
            cat_item = self.catalog_by_id.get(cand.item_id)
            mode = cat_item.session_mode if cat_item is not None else SessionMode.ALL_REQUIRED

            if mode == SessionMode.ALL_REQUIRED:
                sess_intervals = [
                    (datetime.fromisoformat(s.start_iso), datetime.fromisoformat(s.end_iso))
                    for s in cand.available_sessions
                ]
                has_conflict = any(
                    s_dt < oe and os_ < e_dt
                    for (s_dt, e_dt) in sess_intervals
                    for (os_, oe) in occupied
                )
                if has_conflict:
                    continue
                occupied.extend(sess_intervals)
                chosen_sessions = sorted(cand.available_sessions, key=lambda s: s.start_iso)
                selected.append(cand.model_copy(update={"available_sessions": chosen_sessions}))
            else:
                chosen_session = None
                for sess in cand.available_sessions:
                    s_dt = datetime.fromisoformat(sess.start_iso)
                    e_dt = datetime.fromisoformat(sess.end_iso)
                    if not any(s_dt < oe and os_ < e_dt for os_, oe in occupied):
                        chosen_session = sess
                        break
                if chosen_session is None:
                    continue
                occupied.append(
                    (
                        datetime.fromisoformat(chosen_session.start_iso),
                        datetime.fromisoformat(chosen_session.end_iso),
                    )
                )
                selected.append(cand.model_copy(update={"available_sessions": [chosen_session]}))

        selected.sort(key=lambda r: r.available_sessions[0].start_iso)
        return selected


Phase2RecommendationService = RecommendationService
