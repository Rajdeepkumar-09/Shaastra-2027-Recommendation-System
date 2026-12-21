"""Unit tests for Stage-3 deterministic hard filters, conflicts, deadlines & prerequisites."""

from __future__ import annotations

from datetime import datetime

from src.config import IST
from src.ranking.constraints import build_confirmed_intervals, evaluate_item
from src.schemas import (
    Audience,
    CatalogItem,
    IOHMetadata,
    RegistrationStatus,
    Role,
    Session,
    SessionMode,
    Vertical,
    WorkshopDomain,
)


def _ws(
    item_id: str,
    title: str,
    sessions: list[Session],
    *,
    session_mode: SessionMode = SessionMode.ALL_REQUIRED,
    is_online: bool = False,
    reg_status: RegistrationStatus = RegistrationStatus.OPEN,
    audience: Audience = Audience.COLLEGE,
    price: float = 649.0,
    prereqs: list[str] | None = None,
    deadline_iso: str | None = None,
    seats_remaining: int | None = 30,
) -> CatalogItem:
    return CatalogItem(
        item_id=item_id,
        vertical=Vertical.WORKSHOP,
        title=title,
        category=WorkshopDomain.ARTIFICIAL_INTELLIGENCE.value,
        domain=WorkshopDomain.ARTIFICIAL_INTELLIGENCE,
        audience=audience,
        price_original_inr=price,
        price_discounted_inr=price,
        passport_required=price > 0,
        combo_eligible=price > 0,
        is_online=is_online,
        prerequisite_ids=prereqs or [],
        registration_status=reg_status,
        registration_deadline_iso=deadline_iso,
        seats_remaining=seats_remaining,
        is_active=reg_status != RegistrationStatus.CLOSED,
        session_mode=session_mode,
        sessions=sessions,
    )


def test_persona1_schedule_conflict_all_required_vs_choose_one() -> None:
    registered = _ws(
        "ai-voice",
        "AI VOICE AGENTS",
        [Session(label="Slot 1", start_iso="2027-01-06T09:00:00+05:30", end_iso="2027-01-06T12:00:00+05:30")],
    )
    ws_a = _ws(
        "workshop_a",
        "Workshop A",
        [Session(label="Main", start_iso="2027-01-06T09:30:00+05:30", end_iso="2027-01-06T11:30:00+05:30")],
        session_mode=SessionMode.ALL_REQUIRED,
    )
    ws_b = _ws(
        "workshop_b",
        "Workshop B",
        [
            Session(label="Morning", start_iso="2027-01-06T09:00:00+05:30", end_iso="2027-01-06T12:00:00+05:30"),
            Session(label="Afternoon", start_iso="2027-01-06T14:00:00+05:30", end_iso="2027-01-06T17:00:00+05:30"),
        ],
        session_mode=SessionMode.CHOOSE_ONE,
    )
    catalog_by_id = {i.item_id: i for i in (registered, ws_a, ws_b)}
    confirmed = build_confirmed_intervals(["ai-voice"], catalog_by_id)
    now = datetime(2026, 12, 19, 12, 0, tzinfo=IST)

    res_a = evaluate_item(
        ws_a,
        role=Role.COLLEGE_STUDENT,
        registered_item_ids={"ai-voice"},
        cart_or_pending_ids=set(),
        confirmed_intervals=confirmed,
        catalog_by_id=catalog_by_id,
        attending_days={"2027-01-06"},
        now=now,
    )
    assert res_a.allowed is False

    res_b = evaluate_item(
        ws_b,
        role=Role.COLLEGE_STUDENT,
        registered_item_ids={"ai-voice"},
        cart_or_pending_ids=set(),
        confirmed_intervals=confirmed,
        catalog_by_id=catalog_by_id,
        attending_days={"2027-01-06"},
        now=now,
    )
    assert res_b.allowed is True
    assert len(res_b.available_sessions) == 1
    assert res_b.available_sessions[0].label == "Afternoon"
    assert res_b.available_sessions[0].start_iso == "2027-01-06T14:00:00+05:30"


def test_persona2_attending_days_and_online_exception() -> None:
    in_person_jan5 = _ws(
        "in_person_jan5",
        "In-Person Jan 5",
        [Session(label="S1", start_iso="2027-01-05T09:00:00+05:30", end_iso="2027-01-05T12:00:00+05:30")],
        is_online=False,
    )
    online_jan5 = _ws(
        "online_jan5",
        "AI IN MARKETING",
        [Session(label="S1", start_iso="2027-01-05T09:00:00+05:30", end_iso="2027-01-05T12:00:00+05:30")],
        is_online=True,
    )
    catalog_by_id = {in_person_jan5.item_id: in_person_jan5, online_jan5.item_id: online_jan5}
    now = datetime(2026, 12, 19, 12, 0, tzinfo=IST)

    r_in = evaluate_item(
        in_person_jan5,
        role=Role.COLLEGE_STUDENT,
        registered_item_ids=set(),
        cart_or_pending_ids=set(),
        confirmed_intervals=[],
        catalog_by_id=catalog_by_id,
        attending_days={"2027-01-02", "2027-01-03"},
        now=now,
    )
    assert r_in.allowed is False

    r_on = evaluate_item(
        online_jan5,
        role=Role.COLLEGE_STUDENT,
        registered_item_ids=set(),
        cart_or_pending_ids=set(),
        confirmed_intervals=[],
        catalog_by_id=catalog_by_id,
        attending_days={"2027-01-02", "2027-01-03"},
        now=now,
    )
    assert r_on.allowed is True


def test_closed_sold_out_and_expired_round1_filtering() -> None:
    closed_ws = _ws(
        "closed-3dp",
        "3D Printing & Manufacturing Workshop",
        [Session(label="S1", start_iso="2027-01-04T09:00:00+05:30", end_iso="2027-01-04T12:00:00+05:30")],
        reg_status=RegistrationStatus.CLOSED,
    )
    sold_out_ws = _ws(
        "sold-out",
        "Sold Out Workshop",
        [Session(label="S1", start_iso="2027-01-04T09:00:00+05:30", end_iso="2027-01-04T12:00:00+05:30")],
        seats_remaining=0,
    )
    expired_closed = CatalogItem(
        item_id="ev-elecfest-expired",
        vertical=Vertical.EVENT,
        title="Eleckart",
        category="ELECFEST",
        registration_deadline_iso="2026-12-07T23:59:59+05:30",
        spectator_open=False,
        sessions=[Session(label="Finals", start_iso="2027-01-05T10:00:00+05:30", end_iso="2027-01-05T12:00:00+05:30")],
    )
    expired_spectator = CatalogItem(
        item_id="ev-spectator",
        vertical=Vertical.EVENT,
        title="Finals Showcase",
        category="AEROFEST",
        registration_deadline_iso="2026-12-07T23:59:59+05:30",
        spectator_open=True,
        sessions=[Session(label="Finals", start_iso="2027-01-05T10:00:00+05:30", end_iso="2027-01-05T12:00:00+05:30")],
    )
    catalog_by_id = {
        i.item_id: i for i in (closed_ws, sold_out_ws, expired_closed, expired_spectator)
    }
    now_after = datetime(2026, 12, 19, 12, 0, tzinfo=IST)
    now_before = datetime(2026, 12, 1, 12, 0, tzinfo=IST)

    assert evaluate_item(
        closed_ws, role=Role.COLLEGE_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=catalog_by_id, now=now_before,
    ).allowed is False
    assert evaluate_item(
        sold_out_ws, role=Role.COLLEGE_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=catalog_by_id, now=now_before,
    ).allowed is False
    assert evaluate_item(
        expired_closed, role=Role.COLLEGE_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=catalog_by_id, now=now_after,
    ).allowed is False
    assert evaluate_item(
        expired_closed, role=Role.COLLEGE_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=catalog_by_id, now=now_before,
    ).allowed is True

    spec_res = evaluate_item(
        expired_spectator, role=Role.COLLEGE_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=catalog_by_id, now=now_after,
    )
    assert spec_res.allowed is True
    assert "Watch Live (Spectator)" in spec_res.tags


def test_audience_guardrails_and_hands_on_boost_and_ioh_window() -> None:
    kids_ws = _ws(
        "kids-free",
        "Junior Robotics",
        [Session(label="S1", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
        audience=Audience.SCHOOL,
        price=0.0,
    )
    ioh_lab = CatalogItem(
        item_id="ioh-hands-on",
        vertical=Vertical.IOH,
        title="Wind Tunnel",
        category="Aerospace",
        sessions=[Session(label="IOH 3", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
        ioh_metadata=IOHMetadata(department="Aerospace", is_hands_on=True, capacity=30),
    )
    catalog_by_id = {kids_ws.item_id: kids_ws, ioh_lab.item_id: ioh_lab}
    now = datetime(2026, 12, 19, 12, 0, tzinfo=IST)

    # KIDS SECTION hidden for college & industry, visible for school
    for restricted_role in (Role.COLLEGE_STUDENT, Role.INDUSTRY):
        assert evaluate_item(
            kids_ws, role=restricted_role, registered_item_ids=set(),
            cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=catalog_by_id, now=now,
        ).allowed is False
    assert evaluate_item(
        kids_ws, role=Role.SCHOOL_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=catalog_by_id, now=now,
    ).allowed is True

    # Hands-on boost for school & general_public
    ioh_school = evaluate_item(
        ioh_lab, role=Role.SCHOOL_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=catalog_by_id,
        active_day="2027-01-03", now=now,
    )
    assert ioh_school.allowed is True
    assert ioh_school.score_multiplier == 1.25

    # IOH blocked on Jan 5
    ioh_jan5 = evaluate_item(
        ioh_lab, role=Role.SCHOOL_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=catalog_by_id,
        active_day="2027-01-05", now=now,
    )
    assert ioh_jan5.allowed is False


def test_prerequisite_chain_penalty_and_boost() -> None:
    pcb1 = _ws(
        "pcb-1",
        "PCB DESIGN - 1",
        [Session(label="S1", start_iso="2027-01-03T09:00:00+05:30", end_iso="2027-01-03T12:00:00+05:30")],
    )
    pcb2 = _ws(
        "pcb-2",
        "PCB DESIGN -2",
        [Session(label="S1", start_iso="2027-01-04T09:00:00+05:30", end_iso="2027-01-04T12:00:00+05:30")],
        prereqs=["pcb-1"],
    )
    catalog_by_id = {"pcb-1": pcb1, "pcb-2": pcb2}
    now = datetime(2026, 12, 19, 12, 0, tzinfo=IST)

    missing_res = evaluate_item(
        pcb2, role=Role.COLLEGE_STUDENT, registered_item_ids=set(),
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=catalog_by_id, now=now,
    )
    assert missing_res.allowed is True
    assert missing_res.score_multiplier == 0.50
    assert "Requires PCB DESIGN - 1" in missing_res.tags

    met_res = evaluate_item(
        pcb2, role=Role.COLLEGE_STUDENT, registered_item_ids={"pcb-1"},
        cart_or_pending_ids=set(), confirmed_intervals=[], catalog_by_id=catalog_by_id, now=now,
    )
    assert met_res.allowed is True
    assert met_res.score_multiplier == 1.35
