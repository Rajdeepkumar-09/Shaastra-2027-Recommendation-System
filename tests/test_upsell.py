"""Unit tests for deterministic Passport ladder, PENDING nudge & Combo upsell rules."""

from __future__ import annotations

from src.ranking.upsell import build_upsell_rail, evaluate_combo_upsell, evaluate_passport_upsell
from src.schemas import Audience, CatalogItem, PassportType, Vertical


def _sample_catalog() -> dict[str, CatalogItem]:
    items = [
        CatalogItem(
            item_id="ws-quantum",
            vertical=Vertical.WORKSHOP,
            title="Quantum Computing",
            category="QUANTUM WORKSHOPS",
            passport_required=True,
            combo_eligible=True,
            price_discounted_inr=699,
        ),
        CatalogItem(
            item_id="ws-genai",
            vertical=Vertical.WORKSHOP,
            title="GenAI Workshop",
            category="ARTIFICIAL INTELLIGENCE",
            passport_required=True,
            combo_eligible=True,
            price_discounted_inr=649,
        ),
        CatalogItem(
            item_id="ws-iot",
            vertical=Vertical.WORKSHOP,
            title="IoT Lab",
            category="ELECTRONICS & EMBEDDED ENGINEERING",
            passport_required=True,
            combo_eligible=True,
            price_discounted_inr=649,
        ),
        CatalogItem(
            item_id="ws-ev",
            vertical=Vertical.WORKSHOP,
            title="EV Powertrain",
            category="DESIGN ENGINEERING",
            passport_required=True,
            combo_eligible=True,
            price_discounted_inr=699,
        ),
        CatalogItem(
            item_id="ws-kids",
            vertical=Vertical.WORKSHOP,
            title="Kids Robotics",
            category="KIDS SECTION",
            audience=Audience.SCHOOL,
            passport_required=False,
            combo_eligible=False,
            price_discounted_inr=0,
        ),
        CatalogItem(
            item_id="ev-robowars",
            vertical=Vertical.EVENT,
            title="Robowars",
            category="AEROFEST",
        ),
        CatalogItem(
            item_id="ev-comedy",
            vertical=Vertical.EVENT,
            title="Comedy Night",
            category="IGNITE",
        ),
    ]
    return {i.item_id: i for i in items}


def test_persona4_pending_passport_and_mandatory_workshop_trigger() -> None:
    cat = _sample_catalog()

    # With pending SILVER passport -> exact nudge
    p_pending = evaluate_passport_upsell(
        passport_tier_rank=0,
        pending_passport_type=PassportType.SILVER,
        registered_item_ids=["ws-quantum"],
        cart_item_ids=[],
        pending_workshop_ids=[],
        catalog_by_id=cat,
    )
    assert p_pending is not None
    assert p_pending.item_id == "passport-silver"
    assert "pending" in p_pending.reason.lower()

    # Without pending passport -> still triggers mandatory passport upsell for workshop buyer
    p_mandatory = evaluate_passport_upsell(
        passport_tier_rank=0,
        pending_passport_type=None,
        registered_item_ids=["ws-quantum"],
        cart_item_ids=[],
        pending_workshop_ids=[],
        catalog_by_id=cat,
    )
    assert p_mandatory is not None
    assert p_mandatory.item_id == "passport-silver"
    assert "mandatory" in p_mandatory.reason.lower()

    # Budget focused -> STANDARD
    p_budget = evaluate_passport_upsell(
        passport_tier_rank=0,
        pending_passport_type=None,
        registered_item_ids=["ws-quantum"],
        cart_item_ids=[],
        pending_workshop_ids=[],
        catalog_by_id=cat,
        budget_focused=True,
    )
    assert p_budget is not None
    assert p_budget.item_id == "passport-standard"


def test_no_downgrades_and_gold_to_platinum_upgrade() -> None:
    cat = _sample_catalog()

    # PLATINUM holder gets zero passport upsell
    assert evaluate_passport_upsell(
        passport_tier_rank=4,
        pending_passport_type=None,
        registered_item_ids=["ws-quantum", "ev-comedy", "ev-robowars"],
        cart_item_ids=[],
        pending_workshop_ids=[],
        catalog_by_id=cat,
    ) is None

    # GOLD holder upgrades to PLATINUM
    up = evaluate_passport_upsell(
        passport_tier_rank=3,
        pending_passport_type=None,
        registered_item_ids=[],
        cart_item_ids=[],
        pending_workshop_ids=[],
        catalog_by_id=cat,
    )
    assert up is not None
    assert up.item_id == "passport-platinum"

    # STANDARD holder never downgraded to STANDARD
    assert evaluate_passport_upsell(
        passport_tier_rank=1,
        pending_passport_type=PassportType.STANDARD,
        registered_item_ids=["ws-quantum"],
        cart_item_ids=[],
        pending_workshop_ids=[],
        catalog_by_id=cat,
    ) is None


def test_show_and_flagship_triggers() -> None:
    cat = _sample_catalog()
    gold = evaluate_passport_upsell(
        passport_tier_rank=1,
        pending_passport_type=None,
        registered_item_ids=[],
        cart_item_ids=[],
        pending_workshop_ids=[],
        viewed_item_ids=["ev-comedy"],
        catalog_by_id=cat,
    )
    assert gold is not None and gold.item_id == "passport-gold"

    silver = evaluate_passport_upsell(
        passport_tier_rank=1,
        pending_passport_type=None,
        registered_item_ids=[],
        cart_item_ids=[],
        pending_workshop_ids=[],
        viewed_item_ids=["ev-robowars"],
        catalog_by_id=cat,
    )
    assert silver is not None and silver.item_id == "passport-silver"


def test_persona5_combo_triggers_and_kids_exclusion() -> None:
    cat = _sample_catalog()

    # N = 1 -> SINGLE soft nudge
    c1 = evaluate_combo_upsell(
        cart_item_ids=["ws-ev"],
        pending_workshop_ids=[],
        catalog_by_id=cat,
    )
    assert c1 is not None and "SINGLE" in c1.tags

    # N = 2 -> 2_WORKSHOPS
    c2 = evaluate_combo_upsell(
        cart_item_ids=["ws-ev"],
        pending_workshop_ids=["ws-genai"],
        catalog_by_id=cat,
    )
    assert c2 is not None and c2.item_id == "workshop-combo-2" and "2_WORKSHOPS" in c2.tags

    # N = 3 -> 3_WORKSHOPS (Persona 5)
    upsells = build_upsell_rail(
        passport_tier_rank=1,
        pending_passport_type=None,
        registered_item_ids=[],
        cart_item_ids=["ws-ev"],
        pending_workshop_ids=["ws-genai", "ws-iot"],
        catalog_by_id=cat,
    )
    upsell_ids = [u.item_id for u in upsells]
    assert "passport-standard" not in upsell_ids
    assert "workshop-combo-3" in upsell_ids

    # KIDS SECTION free workshop excluded from combo counting
    assert evaluate_combo_upsell(
        cart_item_ids=["ws-kids"],
        pending_workshop_ids=[],
        catalog_by_id=cat,
    ) is None
