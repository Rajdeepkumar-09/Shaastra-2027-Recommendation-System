"""Unit tests for Pydantic v2 schemas, Postgres booleans, and strict enums."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.schemas import (
    CatalogItem,
    ComboEnum,
    CrowdLevel,
    EventCategory,
    GroupType,
    IOHMetadata,
    IndividualCategory,
    PassportType,
    PaymentState,
    RegisterType,
    RegistrationStatus,
    Role,
    SelectedSlot,
    Session,
    SessionMode,
    ShowCategory,
    TelemetryEvent,
    UserClass,
    UserProfile,
    Vertical,
    WorkshopDomain,
    map_user_class_to_role,
    parse_pg_bool,
    parse_pg_bool_optional,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("t", True),
        ("T", True),
        ("true", True),
        ("True", True),
        (True, True),
        (1, True),
        ("f", False),
        ("F", False),
        ("false", False),
        ("False", False),
        (False, False),
        (0, False),
    ],
)
def test_parse_pg_bool_valid(raw: object, expected: bool) -> None:
    assert parse_pg_bool(raw) is expected


@pytest.mark.parametrize("bad", ["maybe", "", None, 2])
def test_parse_pg_bool_invalid(bad: object) -> None:
    with pytest.raises(ValueError):
        parse_pg_bool(bad)


def test_parse_pg_bool_optional() -> None:
    assert parse_pg_bool_optional(None, default=False) is False
    assert parse_pg_bool_optional("", default=True) is True
    assert parse_pg_bool_optional(float("nan"), default=False) is False
    assert parse_pg_bool_optional("t", default=False) is True


def test_strict_enums_defined() -> None:
    assert {e.value for e in EventCategory} == {"WORKSHOPS", "EVENTS"}
    assert {e.value for e in WorkshopDomain} == {
        "AI & BIOTECHNOLOGIES",
        "ARTIFICIAL INTELLIGENCE",
        "CYBERSECURITY & TECHNOLOGY",
        "DESIGN ENGINEERING",
        "ELECTRONICS & EMBEDDED ENGINEERING",
        "FINANCE & MARKETING",
        "Hackathon + workshop",
        "KIDS SECTION",
        "QUANTUM WORKSHOPS",
        "ROCKETRY & ROBOTICS",
    }
    assert {e.value for e in ShowCategory} == {
        "BIOGEN",
        "CODING & LOGIC",
        "IGNITE",
        "DESIGN & BUILD",
        "ELECFEST",
        "AEROFEST",
    }
    assert {e.value for e in RegistrationStatus} == {"OPEN", "CLOSED"}
    assert {e.value for e in ComboEnum} == {"SINGLE", "2_WORKSHOPS", "3_WORKSHOPS"}
    assert {e.value for e in PassportType} == {"STANDARD", "SILVER", "GOLD", "PLATINUM"}
    assert {e.value for e in PaymentState} == {"INITIATED", "PENDING", "SUCCESS", "CANCELLED"}
    assert {e.value for e in CrowdLevel} == {"low", "moderate", "high", "very_high"}
    assert {e.value for e in UserClass} == {"COLLEGE", "SCHOOL", "PROFESSIONAL"}
    assert SelectedSlot.JAN2_FORENOON.value == "2jan_forenoon"
    assert SelectedSlot.JAN4_AFTERNOON.value == "4jan_afternoon"
    assert {e.value for e in RegisterType} == {"INDIVIDUAL", "GROUP"}
    assert {e.value for e in IndividualCategory} == {
        "ACADEMICIAN",
        "COLLEGE_STUDENT",
        "INDUSTRY_PROFESSIONAL",
        "OTHERS",
    }
    assert {e.value for e in GroupType} == {"FAMILY", "INSTITUTE"}
    assert {e.value for e in SessionMode} == {"all_required", "choose_one"}


def test_ioh_metadata_normalizes_uppercase_crowd_level() -> None:
    meta = IOHMetadata(department="Aerospace", crowd_level="VERY_HIGH", is_hands_on="t", capacity=40)
    assert meta.crowd_level == CrowdLevel.VERY_HIGH
    assert meta.is_hands_on is True


def test_session_requires_tz_and_valid_range() -> None:
    with pytest.raises(ValidationError):
        Session(
            label="Naive",
            start_iso="2027-01-06T09:00:00",
            end_iso="2027-01-06T12:00:00",
        )
    with pytest.raises(ValidationError):
        Session(
            label="Reversed",
            start_iso="2027-01-06T14:00:00+05:30",
            end_iso="2027-01-06T12:00:00+05:30",
        )


def test_catalog_item_requires_vertical_metadata() -> None:
    with pytest.raises(ValidationError):
        CatalogItem(
            item_id="ioh-missing-meta",
            vertical=Vertical.IOH,
            title="Test Lab",
            category="Aerospace",
        )
    with pytest.raises(ValidationError):
        CatalogItem(
            item_id="passport-missing-meta",
            vertical=Vertical.PASSPORT,
            title="Test Passport",
            category="PASSPORT",
        )


@pytest.mark.parametrize("ev_type", ["page_view", "bookmark", "add_to_cart", "register"])
def test_telemetry_event_valid_types(ev_type: str) -> None:
    ev = TelemetryEvent(
        user_id="hash_user_1",
        item_id="6a595b95-7d27-4501-8038-e5be4ce9a758",
        event_type=ev_type,
        timestamp_iso="2026-12-20T14:32:00+05:30",
    )
    assert ev.event_type.value == ev_type


def test_telemetry_event_rejects_naive_timestamp() -> None:
    with pytest.raises(ValidationError):
        TelemetryEvent(
            user_id="hash_user_1",
            item_id="ws-1",
            event_type="bookmark",
            timestamp_iso="2026-12-20T14:32:00",
        )


def test_user_profile_role_and_zero_click_text() -> None:
    assert map_user_class_to_role("COLLEGE") == Role.COLLEGE_STUDENT
    assert map_user_class_to_role("SCHOOL") == Role.SCHOOL_STUDENT
    assert map_user_class_to_role("PROFESSIONAL") == Role.INDUSTRY
    assert map_user_class_to_role(None) == Role.GENERAL_PUBLIC

    profile = UserProfile(
        user_id="hash_u1",
        user_class=UserClass.COLLEGE,
        role=UserClass.COLLEGE,
        course="B.Tech",
        specialization="BIOTECHNOLOGY",
        is_iitm="t",
        is_person_with_disability="f",
    )
    assert profile.role == Role.COLLEGE_STUDENT
    assert profile.is_iitm is True
    assert profile.is_person_with_disability is False
    assert profile.zero_click_profile_text() == "COLLEGE | B.Tech | BIOTECHNOLOGY"


def test_resolve_device_fallback_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from src.config import resolve_device

    fake_cuda_off = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_cuda_off)
    assert resolve_device("cuda") == "cpu"
    assert resolve_device("cpu") == "cpu"

    fake_cuda_on = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake_cuda_on)
    assert resolve_device("cuda") == "cuda"
    assert resolve_device("cpu") == "cpu"
