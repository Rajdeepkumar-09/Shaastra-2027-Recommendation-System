"""End-to-end Phase 1 ETL tests against zero-PII synthetic fixtures."""

from __future__ import annotations

from pathlib import Path

from src.etl.build_catalog import build_unified_catalog
from src.etl.build_interactions import (
    build_interactions,
    build_user_profiles,
    interactions_to_dataframe,
)
from src.schemas import (
    Audience,
    CrowdLevel,
    EventType,
    PassportType,
    PaymentState,
    RegistrationStatus,
    Role,
    SelectedSlot,
    SessionMode,
    ShowCategory,
    Vertical,
)

FIXTURES_DIR = Path("fixtures")
ZONES_PATH = Path("data/campus_zones.json")


def test_build_unified_catalog_from_fixtures() -> None:
    items = build_unified_catalog(FIXTURES_DIR, ZONES_PATH)
    by_id = {item.item_id: item for item in items}

    # 5 workshops + 4 events + 4 labs + 4 passports = 17
    assert len(items) == 17
    assert sum(1 for i in items if i.vertical == Vertical.WORKSHOP) == 5
    assert sum(1 for i in items if i.vertical == Vertical.EVENT) == 4
    assert sum(1 for i in items if i.vertical == Vertical.IOH) == 4
    assert sum(1 for i in items if i.vertical == Vertical.PASSPORT) == 4

    # AI Voice Agents dual same-day sessions -> choose_one
    ai_ws = by_id["6a595b95-7d27-4501-8038-e5be4ce9a758"]
    assert ai_ws.session_mode == SessionMode.CHOOSE_ONE
    assert ai_ws.campus_zone == "rjn_rmn_zone"
    assert ai_ws.sessions[0].start_iso == "2027-01-06T09:00:00+05:30"
    assert ai_ws.sessions[1].start_iso == "2027-01-06T14:00:00+05:30"
    assert ai_ws.sessions[1].end_iso == "2027-01-06T17:00:00+05:30"

    # CLOSED workshop flagged inactive & CLOSED
    closed_ws = by_id["ws-closed-3dp"]
    assert closed_ws.registration_status == RegistrationStatus.CLOSED
    assert closed_ws.is_active is False
    assert closed_ws.campus_zone == "bsb_zone"

    # Free KIDS SECTION workshop has single session, school audience, no combo, passport still required
    kids_ws = by_id["ws-kids-free"]
    assert kids_ws.audience == Audience.SCHOOL
    assert kids_ws.price_discounted_inr == 0.0
    assert kids_ws.combo_eligible is False
    assert kids_ws.passport_required is True
    assert len(kids_ws.sessions) == 1
    assert kids_ws.sessions[0].start_iso == "2027-01-02T09:00:00+05:30"
    assert kids_ws.campus_zone == "nac2_zone"

    # Online workshop
    online_ws = by_id["ws-online-genai"]
    assert online_ws.is_online is True
    assert online_ws.campus_zone == "online"

    # Events parsed with showCategory, DD.MM, multi-round, and estimated duration
    biogen_ev = by_id["ev-biogen-01"]
    assert biogen_ev.show_category == ShowCategory.BIOGEN
    assert biogen_ev.sessions[0].start_iso.startswith("2027-01-02")
    assert biogen_ev.sessions[0].duration_estimated is True
    assert biogen_ev.campus_zone == "sac_zone"

    elecfest_ev = by_id["ev-elecfest-r1"]
    assert elecfest_ev.registration_deadline_iso is not None
    assert elecfest_ev.registration_deadline_iso.startswith("2026-12-11")
    assert elecfest_ev.sessions[0].start_iso.startswith("2027-01-05")
    assert elecfest_ev.campus_zone == "bsb_zone"

    aero_ev = by_id["ev-aero-01"]
    assert [s.start_iso for s in aero_ev.sessions] == [
        "2027-01-03T07:00:00+05:30",
        "2027-01-04T07:00:00+05:30",
    ]
    assert aero_ev.campus_zone == "off_campus"

    # IOH lab crowd levels normalized lowercase & Jan 2-4 sessions generated
    bio_lab = by_id["ioh-bio-microfluidics"]
    assert bio_lab.ioh_metadata is not None
    assert bio_lab.ioh_metadata.crowd_level == CrowdLevel.VERY_HIGH
    assert len(bio_lab.sessions) == 3
    assert bio_lab.campus_zone == "sac_zone"


def test_build_interactions_success_vs_pending() -> None:
    records = build_interactions(FIXTURES_DIR)
    df = interactions_to_dataframe(records)
    assert not df.empty

    # Paid WorkshopPurchaseItem -> weight 10.0, confirmed ownership
    paid_ws = [
        r for r in records
        if r.source_table == "WorkshopPurchaseItem"
        and r.user_id == "hash_user_1"
        and r.is_confirmed_ownership
    ]
    assert {r.item_id for r in paid_ws} == {
        "6a595b95-7d27-4501-8038-e5be4ce9a758",
        "ws-quantum-01",
    }
    assert all(r.weight == 10.0 and r.event_type == EventType.PURCHASE for r in paid_ws)

    # PENDING WorkshopPurchaseItem -> weight 5.0 add_to_cart, NOT confirmed ownership
    pending_ws = [
        r for r in records
        if r.source_table == "WorkshopPurchaseItem"
        and r.user_id == "hash_user_1"
        and r.payment_state == PaymentState.PENDING
    ]
    assert len(pending_ws) == 1
    assert pending_ws[0].item_id == "ws-online-genai"
    assert pending_ws[0].weight == 5.0
    assert pending_ws[0].event_type == EventType.ADD_TO_CART
    assert pending_ws[0].is_confirmed_ownership is False

    # FAILED purchase excluded
    assert all(r.item_id != "ws-closed-3dp" for r in records)

    # UnstopRegistration joined via email_hash -> user_id resolved to shaastra_id_hash
    unstop = [r for r in records if r.source_table == "UnstopRegistration"]
    assert {(r.user_id, r.item_id) for r in unstop} == {
        ("hash_user_2", "ws-quantum-01"),
        ("hash_user_1", "ws-online-genai"),
    }
    assert all(r.weight == 10.0 and r.is_confirmed_ownership for r in unstop)

    # Passport paid vs PENDING
    pass_u1 = [r for r in records if r.source_table == "Passport" and r.user_id == "hash_user_1"]
    assert pass_u1[0].is_confirmed_ownership is True
    assert pass_u1[0].weight == 10.0
    pass_u2 = [r for r in records if r.source_table == "Passport" and r.user_id == "hash_user_2"]
    assert pass_u2[0].is_confirmed_ownership is False
    assert pass_u2[0].event_type == EventType.ADD_TO_CART
    assert pass_u2[0].weight == 5.0


def test_build_user_profiles_joins_and_pending_isolation() -> None:
    profiles = build_user_profiles(FIXTURES_DIR)

    u1 = profiles["hash_user_1"]
    assert u1.role == Role.COLLEGE_STUDENT
    assert u1.passport_tier_rank == 1
    assert u1.pending_passport_type is None
    assert u1.attending_days == ["2027-01-02", "2027-01-03"]
    assert "ws-online-genai" not in u1.pending_workshop_ids  # deduped: confirmed overrides PENDING
    assert "ws-online-genai" in u1.registered_item_ids  # confirmed via Unstop

    u2 = profiles["hash_user_2"]
    assert u2.passport_tier_rank == 0  # PENDING SILVER must NOT grant ownership
    assert u2.pending_passport_type == PassportType.SILVER
    assert u2.attending_days == []  # PENDING accommodation must NOT set attending_days
    assert u2.ioh_selected_slot == SelectedSlot.JAN2_AFTERNOON
    assert u2.is_person_with_disability is False
    assert "ws-quantum-01" in u2.registered_item_ids

    u3 = profiles["hash_user_3"]
    assert u3.role == Role.SCHOOL_STUDENT
    assert u3.ioh_selected_slot == SelectedSlot.JAN3_FORENOON
    assert u3.is_person_with_disability is True


def test_workshop_domain_case_insensitive_and_session_mode_override(
    monkeypatch,
) -> None:
    import pandas as pd

    from src.etl import build_catalog
    from src.etl.normalize_dates import VenueNormalizer
    from src.schemas import WorkshopDomain

    assert build_catalog._match_workshop_domain("Hackathon + workshop") == (
        WorkshopDomain.HACKATHON_WORKSHOP
    )
    assert build_catalog._match_workshop_domain("hackathon + WORKSHOP") == (
        WorkshopDomain.HACKATHON_WORKSHOP
    )

    monkeypatch.setitem(build_catalog.SESSION_MODE_OVERRIDES, "ws-override-test", "all_required")
    row = pd.Series(
        {
            "eventID": "ws-override-test",
            "name": "Dual Required Lab",
            "domain": "Hackathon + workshop",
            "description": "Both slots required.",
            "description2": "",
            "actualPrice": "500",
            "originalPrice": "700",
            "eventDate": "January 6, 2027",
            "session1Timings": "9:00 AM TO 12:00 PM",
            "session2Timings": "2:00 PM TO 5:00 PM",
            "registrationStatus": "OPEN",
            "location": "NAC-2",
        }
    )
    item = build_catalog._build_workshop_item(row, VenueNormalizer(ZONES_PATH))
    assert item.domain == WorkshopDomain.HACKATHON_WORKSHOP
    assert item.session_mode == SessionMode.ALL_REQUIRED


def test_initiated_and_cancelled_states_excluded_from_ownership(tmp_path: Path) -> None:
    (tmp_path / "User.csv").write_text(
        "shaastra_id_hash,email_hash,class,course,specialization,profession,isIITM\n"
        "u_init,e_init,COLLEGE,B.Tech,AI,,f\n",
        encoding="utf-8",
    )
    (tmp_path / "Passport.csv").write_text(
        "shaastra_id_hash,passportType,paid,paymentState\n"
        "u_init,GOLD,f,INITIATED\n",
        encoding="utf-8",
    )
    (tmp_path / "Accommodation.csv").write_text(
        "shaastra_id_hash,paid,paymentState,accommodationDates\n"
        "u_init,f,CANCELLED,\"2027-01-02, 2027-01-03\"\n",
        encoding="utf-8",
    )
    (tmp_path / "WorkshopPurchase.csv").write_text(
        "purchase_id_hash,shaastra_id_hash,paid,paymentState,combo\n"
        "p_cancel,u_init,f,CANCELLED,SINGLE\n",
        encoding="utf-8",
    )
    (tmp_path / "WorkshopPurchaseItem.csv").write_text(
        "purchase_id_hash,eventID\n"
        "p_cancel,ws-quantum-01\n",
        encoding="utf-8",
    )

    records = build_interactions(tmp_path)
    assert records == []
    profiles = build_user_profiles(tmp_path)
    assert profiles["u_init"].passport_tier_rank == 0
    assert profiles["u_init"].pending_passport_type is None
    assert profiles["u_init"].attending_days == []
    assert profiles["u_init"].registered_item_ids == []
    assert profiles["u_init"].pending_workshop_ids == []
