"""Deterministic Passport tier ladder, PENDING nudge, and Workshop Combo upsell engine.

Never uses FAISS text similarity for Passports or Combos (`AGENTS.md` §2.5).
"""

from __future__ import annotations

from typing import Iterable

from src.config import COMBO_MEDIAN_PRICES_INR, PASSPORT_TIERS
from src.schemas.api import RecommendedItem
from src.schemas.catalog import CatalogItem
from src.schemas.common import PassportType, Vertical

_RANK_TO_TYPE: dict[int, PassportType] = {
    int(meta["tier_rank"]): PassportType(ptype)
    for ptype, meta in PASSPORT_TIERS.items()
}

_FLAGSHIP_TECH_SHOW_KEYWORDS = ("robowars", "envisage")
_SHOW_LECTURE_KEYWORDS = ("comedy night", "spotlight lecture", "spotlight lectures")


def _make_passport_item(ptype: PassportType, reason: str, score: float = 1.0) -> RecommendedItem:
    meta = PASSPORT_TIERS[ptype.value]
    return RecommendedItem(
        item_id=str(meta["item_id"]),
        title=str(meta["title"]),
        vertical=Vertical.PASSPORT,
        score=score,
        reason=reason,
    )


def _titles_matching(item_ids: Iterable[str], catalog_by_id: dict[str, CatalogItem]) -> list[str]:
    titles: list[str] = []
    for item_id in item_ids:
        item = catalog_by_id.get(item_id)
        if item is not None:
            titles.append(item.title.lower())
    return titles


def evaluate_passport_upsell(
    *,
    passport_tier_rank: int,
    pending_passport_type: PassportType | None,
    registered_item_ids: Iterable[str],
    cart_item_ids: Iterable[str],
    pending_workshop_ids: Iterable[str],
    viewed_item_ids: Iterable[str] = (),
    bookmarked_item_ids: Iterable[str] = (),
    catalog_by_id: dict[str, CatalogItem],
    budget_focused: bool = False,
) -> RecommendedItem | None:
    """Evaluate top-to-bottom Passport upsell rules; never downgrades."""
    # Rule 1: Already at max tier (PLATINUM = 4) -> no upsell
    if passport_tier_rank >= 4:
        return None

    signal_pool = (
        set(registered_item_ids)
        | set(cart_item_ids)
        | set(pending_workshop_ids)
        | set(viewed_item_ids)
        | set(bookmarked_item_ids)
    )
    all_titles = _titles_matching(signal_pool, catalog_by_id)

    # Determine highest triggered tier above current rank
    candidate_type: PassportType | None = None
    reason: str = ""

    # Rule 2: Pending Passport nudge (only when user owns no paid Passport)
    if passport_tier_rank == 0 and pending_passport_type is not None:
        candidate_type = pending_passport_type
        reason = "Complete your pending Passport checkout to lock in entry."

    # Rule 3: Clothing merch trigger or already holds GOLD (tier_rank == 3) -> PLATINUM
    has_clothing_merch = any(
        (catalog_by_id.get(iid) is not None and catalog_by_id[iid].vertical == Vertical.MERCH)
        or (("cloth" in t and "non-cloth" not in t) or "t-shirt" in t or "hoodie" in t)
        for iid in signal_pool
        for t in [catalog_by_id[iid].title.lower() if iid in catalog_by_id else ""]
    )
    if (passport_tier_rank == 3 or has_clothing_merch) and passport_tier_rank < 4:
        candidate_type = PassportType.PLATINUM
        if passport_tier_rank == 3:
            reason = "Upgrade for ₹100 more to include 1 Clothing Merchandise item."
        elif passport_tier_rank in _RANK_TO_TYPE:
            current_price = int(PASSPORT_TIERS[_RANK_TO_TYPE[passport_tier_rank].value]["price_inr"])
            delta = int(PASSPORT_TIERS["PLATINUM"]["price_inr"]) - current_price
            reason = f"Upgrade for ₹{delta} more to include 1 Clothing Merchandise item."
        else:
            reason = "Choose Platinum (₹899) to include 1 Clothing Merchandise item."

    # Rule 4: Shows / Spotlight Lectures trigger -> GOLD
    elif (
        any(any(kw in title for kw in _SHOW_LECTURE_KEYWORDS) for title in all_titles)
        and passport_tier_rank < 3
    ):
        if candidate_type is None or int(PASSPORT_TIERS[candidate_type.value]["tier_rank"]) < 3:
            candidate_type = PassportType.GOLD
            reason = "Unlock Comedy Night, Spotlight Lectures, and non-cloth merch with Gold."

    # Rule 5: Flagship Tech Show trigger -> SILVER
    elif (
        any(any(kw in title for kw in _FLAGSHIP_TECH_SHOW_KEYWORDS) for title in all_titles)
        and passport_tier_rank < 2
    ):
        if candidate_type is None or int(PASSPORT_TIERS[candidate_type.value]["tier_rank"]) < 2:
            candidate_type = PassportType.SILVER
            reason = "Unlock Envisage and Robowars with Silver Passport."

    # Rule 6: Mandatory Workshop trigger (paid workshops, Unstop, or pending cart)
    if passport_tier_rank == 0 and candidate_type is None:
        ws_pool = set(registered_item_ids) | set(cart_item_ids) | set(pending_workshop_ids)
        needs_passport = any(
            catalog_by_id[iid].passport_required
            for iid in ws_pool
            if iid in catalog_by_id
        )
        if needs_passport:
            candidate_type = PassportType.STANDARD if budget_focused else PassportType.SILVER
            reason = "Shaastra Passport is mandatory for your selected workshop."

    # Enforce hard no-downgrade invariant
    if candidate_type is None:
        return None
    target_rank = int(PASSPORT_TIERS[candidate_type.value]["tier_rank"])
    if target_rank <= passport_tier_rank:
        return None

    return _make_passport_item(candidate_type, reason=reason, score=1.0)


def evaluate_combo_upsell(
    *,
    cart_item_ids: Iterable[str],
    pending_workshop_ids: Iterable[str],
    bookmarked_item_ids: Iterable[str] = (),
    catalog_by_id: dict[str, CatalogItem],
) -> RecommendedItem | None:
    """Evaluate SINGLE / 2_WORKSHOPS / 3_WORKSHOPS deterministic combo promos."""
    pool = set(cart_item_ids) | set(pending_workshop_ids) | set(bookmarked_item_ids)
    combo_eligible_ids = [
        iid
        for iid in pool
        if iid in catalog_by_id and catalog_by_id[iid].combo_eligible
    ]
    n = len(combo_eligible_ids)
    if n >= 3:
        price = COMBO_MEDIAN_PRICES_INR["3_WORKSHOPS"]
        return RecommendedItem(
            item_id="workshop-combo-3",
            title="3-Workshop Combo (3_WORKSHOPS)",
            vertical=Vertical.WORKSHOP,
            score=0.98,
            reason=f"Save with the 3_WORKSHOPS combo (~₹{price:,}) for your {n} selected workshops.",
            tags=["combo", "3_WORKSHOPS"],
        )
    if n == 2:
        price = COMBO_MEDIAN_PRICES_INR["2_WORKSHOPS"]
        return RecommendedItem(
            item_id="workshop-combo-2",
            title="2-Workshop Combo (2_WORKSHOPS)",
            vertical=Vertical.WORKSHOP,
            score=0.95,
            reason=f"Bundle your 2 selected workshops with the 2_WORKSHOPS combo (~₹{price:,}).",
            tags=["combo", "2_WORKSHOPS"],
        )
    if n == 1:
        return RecommendedItem(
            item_id="workshop-combo-2-nudge",
            title="2-Workshop Combo Nudge (SINGLE)",
            vertical=Vertical.WORKSHOP,
            score=0.85,
            reason="Add 1 more workshop to unlock the 2_WORKSHOPS combo.",
            tags=["combo", "SINGLE"],
        )
    return None


def build_upsell_rail(
    *,
    passport_tier_rank: int,
    pending_passport_type: PassportType | None,
    registered_item_ids: Iterable[str],
    cart_item_ids: Iterable[str],
    pending_workshop_ids: Iterable[str],
    catalog_by_id: dict[str, CatalogItem],
    viewed_item_ids: Iterable[str] = (),
    bookmarked_item_ids: Iterable[str] = (),
    budget_focused: bool = False,
) -> list[RecommendedItem]:
    """Return deterministic upsell items (Passport ladder + Combo promos)."""
    upsells: list[RecommendedItem] = []
    passport_item = evaluate_passport_upsell(
        passport_tier_rank=passport_tier_rank,
        pending_passport_type=pending_passport_type,
        registered_item_ids=registered_item_ids,
        cart_item_ids=cart_item_ids,
        pending_workshop_ids=pending_workshop_ids,
        viewed_item_ids=viewed_item_ids,
        bookmarked_item_ids=bookmarked_item_ids,
        catalog_by_id=catalog_by_id,
        budget_focused=budget_focused,
    )
    if passport_item is not None:
        upsells.append(passport_item)

    combo_item = evaluate_combo_upsell(
        cart_item_ids=cart_item_ids,
        pending_workshop_ids=pending_workshop_ids,
        bookmarked_item_ids=bookmarked_item_ids,
        catalog_by_id=catalog_by_id,
    )
    if combo_item is not None:
        upsells.append(combo_item)

    return upsells
