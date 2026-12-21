"""Stage-3 live routing & diversity re-ranker.

Covers:
- Live IOH crowd multipliers (cache override -> catalog fallback)
- IOHReg selectedSlot overlap matching (`forenoon`: 09:00-13:00, `afternoon`: 13:00-17:30)
- Accessibility routing (`is_person_with_disability=True`)
- Campus zone proximity boost & off_campus penalty (strictly neutral 1.0x for
  `unknown` or `coordinates: None` zones such as `kv_grounds_zone`)
- MMR diversity re-ranking with configurable `lambda_mmr` and category cap
"""

from __future__ import annotations

import math
from datetime import datetime, time
from typing import Any

import numpy as np

from src.config import (
    CROWD_MULTIPLIERS,
    IOH_SLOT_WINDOWS,
    IST,
    MAX_SAME_CATEGORY_PER_RAIL,
    MMR_LAMBDA,
    PROXIMITY_GAP_MINUTES,
    PROXIMITY_NEARBY_METERS,
    PROXIMITY_OFF_CAMPUS_PENALTY,
    PROXIMITY_SAME_ZONE_BOOST,
)
from src.schemas.api import RecommendedItem
from src.schemas.catalog import CatalogItem, Coordinates, Session
from src.schemas.common import CrowdLevel, SelectedSlot, Vertical


def haversine_meters(a: Coordinates, b: Coordinates) -> float:
    """Great-circle distance in meters between two WGS84 coordinates."""
    r = 6_371_000.0
    phi1 = math.radians(a.lat)
    phi2 = math.radians(b.lat)
    dphi = math.radians(b.lat - a.lat)
    dlam = math.radians(b.lng - a.lng)
    h = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    )
    return 2.0 * r * math.asin(min(1.0, math.sqrt(h)))


def get_ioh_crowd_multiplier(item: CatalogItem, cache: Any | None = None) -> tuple[float, str]:
    """Return `(multiplier, normalized_crowd_level)` checking live cache overrides first."""
    level_str: str | None = None
    if cache is not None:
        raw_override = cache.get(f"ioh_crowd:{item.item_id}")
        if raw_override is not None:
            level_str = str(raw_override).strip().lower().replace(" ", "_")

    if not level_str and item.ioh_metadata is not None:
        level_str = item.ioh_metadata.crowd_level.value
    if not level_str:
        level_str = CrowdLevel.MODERATE.value

    mult = CROWD_MULTIPLIERS.get(level_str, 1.00)
    return mult, level_str


def slot_window_datetimes(selected_slot: SelectedSlot | str) -> tuple[datetime, datetime] | None:
    """Map `selectedSlot` (`2jan_forenoon`..`4jan_afternoon`) to IST `(start, end)` window."""
    key = selected_slot.value if isinstance(selected_slot, SelectedSlot) else str(selected_slot).strip().lower()
    spec = IOH_SLOT_WINDOWS.get(key)
    if spec is None:
        return None
    iso_date, start_hhmm, end_hhmm = spec
    d = datetime.fromisoformat(iso_date).date()
    sh, sm = (int(x) for x in start_hhmm.split(":"))
    eh, em = (int(x) for x in end_hhmm.split(":"))
    return (
        datetime.combine(d, time(sh, sm), tzinfo=IST),
        datetime.combine(d, time(eh, em), tzinfo=IST),
    )


def session_overlaps_slot(session: Session, selected_slot: SelectedSlot | str) -> bool:
    """Return True iff `session` strictly overlaps the IST half-day slot window.

    Example: 11:00-13:00 overlaps `forenoon` (09:00-13:00);
    13:00-17:00 and 14:00-16:00 do NOT overlap `forenoon`.
    """
    window = slot_window_datetimes(selected_slot)
    if window is None:
        return False
    w_start, w_end = window
    s_start = datetime.fromisoformat(session.start_iso)
    s_end = datetime.fromisoformat(session.end_iso)
    if s_start.tzinfo is None:
        s_start = s_start.replace(tzinfo=IST)
    if s_end.tzinfo is None:
        s_end = s_end.replace(tzinfo=IST)
    return s_start < w_end and w_start < s_end


def is_accessible_friendly_lab(item: CatalogItem) -> bool:
    """Identify accessible / ARC / ground-floor labs for accessibility routing."""
    if item.vertical != Vertical.IOH:
        return False
    haystack = " ".join(
        [
            item.title,
            item.category,
            item.description,
            item.venue or "",
        ]
    ).lower()
    return any(
        kw in haystack
        for kw in (
            "accessibility research",
            "the arc",
            "accessible",
            "assistive",
            "ground floor",
            "ground-floor",
            "rehabilitation",
        )
    )


def compute_proximity_multiplier(
    candidate: CatalogItem,
    candidate_sessions: list[Session],
    anchor_items: list[CatalogItem],
) -> tuple[float, bool]:
    """Compute proximity multiplier vs user's confirmed same-day schedule.

    Always returns neutral `(1.0, False)` for `online`, `unknown`, or `coordinates: None`
    zones (e.g., `kv_grounds_zone`) so missing coordinates never penalize or raise.
    """
    if candidate.is_online or not candidate_sessions or not anchor_items:
        return 1.0, False

    cand_zone = candidate.campus_zone or "unknown"
    if cand_zone == "unknown" and candidate.coordinates is None:
        return 1.0, False

    best_mult = 1.0
    is_nearby = False

    for c_sess in candidate_sessions:
        c_start = datetime.fromisoformat(c_sess.start_iso)
        c_end = datetime.fromisoformat(c_sess.end_iso)
        c_date = c_start.astimezone(IST).date()

        for anchor in anchor_items:
            if anchor.is_online:
                continue
            a_zone = anchor.campus_zone or "unknown"
            if a_zone == "unknown" and anchor.coordinates is None and cand_zone != "off_campus":
                continue

            for a_sess in anchor.sessions:
                a_start = datetime.fromisoformat(a_sess.start_iso)
                a_end = datetime.fromisoformat(a_sess.end_iso)
                if a_start.astimezone(IST).date() != c_date:
                    continue

                # Gap between non-overlapping intervals in minutes
                if c_start >= a_end:
                    gap_min = (c_start - a_end).total_seconds() / 60.0
                elif a_start >= c_end:
                    gap_min = (a_start - c_end).total_seconds() / 60.0
                else:
                    gap_min = 0.0

                # Penalize off_campus for tight same-day gaps from on-campus items
                if (
                    cand_zone == "off_campus"
                    and a_zone != "off_campus"
                    and gap_min <= 120.0
                ):
                    return PROXIMITY_OFF_CAMPUS_PENALTY, False

                if gap_min <= PROXIMITY_GAP_MINUTES:
                    # Same known zone (never treat two 'unknown' zones as nearby!)
                    if cand_zone != "unknown" and cand_zone == a_zone:
                        best_mult = max(best_mult, PROXIMITY_SAME_ZONE_BOOST)
                        is_nearby = True
                    elif (
                        candidate.coordinates is not None
                        and anchor.coordinates is not None
                        and haversine_meters(candidate.coordinates, anchor.coordinates)
                        < PROXIMITY_NEARBY_METERS
                    ):
                        best_mult = max(best_mult, PROXIMITY_SAME_ZONE_BOOST)
                        is_nearby = True

    return best_mult, is_nearby


def mmr_rerank(
    candidates: list[RecommendedItem],
    *,
    catalog_by_id: dict[str, CatalogItem],
    embeddings_by_id: dict[str, np.ndarray] | None = None,
    limit: int = 5,
    lambda_mmr: float = MMR_LAMBDA,
    max_same_category: int = MAX_SAME_CATEGORY_PER_RAIL,
) -> list[RecommendedItem]:
    """Select up to `limit` diverse items via Maximal Marginal Relevance + category cap."""
    if not candidates:
        return []
    if len(candidates) <= 1:
        return candidates[:limit]

    remaining = list(candidates)
    selected: list[RecommendedItem] = []
    category_counts: dict[str, int] = {}
    enforce_cap = len(candidates) >= limit

    def _category(rec: RecommendedItem) -> str:
        item = catalog_by_id.get(rec.item_id)
        return item.category if item is not None else rec.vertical.value

    def _sim(id_a: str, id_b: str) -> float:
        if not embeddings_by_id:
            return 0.0
        va = embeddings_by_id.get(id_a)
        vb = embeddings_by_id.get(id_b)
        if va is None or vb is None:
            return 0.0
        return float(np.dot(va, vb))

    while remaining and len(selected) < limit:
        # Respect category cap when enough diverse candidates remain
        eligible = remaining
        if enforce_cap:
            under_cap = [
                r for r in remaining if category_counts.get(_category(r), 0) < max_same_category
            ]
            if under_cap:
                eligible = under_cap

        if not selected:
            chosen = max(eligible, key=lambda r: (r.score, r.title))
        else:
            def _mmr_val(rec: RecommendedItem) -> tuple[float, float]:
                max_sim = max(_sim(rec.item_id, s.item_id) for s in selected)
                mmr_score = lambda_mmr * rec.score - (1.0 - lambda_mmr) * max_sim
                return (mmr_score, rec.score)

            chosen = max(eligible, key=_mmr_val)

        selected.append(chosen)
        remaining.remove(chosen)
        cat = _category(chosen)
        category_counts[cat] = category_counts.get(cat, 0) + 1

    return selected
