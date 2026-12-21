"""Unit tests covering every messy production date, timing, DD.MM, and venue string."""

from __future__ import annotations

from datetime import time
from pathlib import Path

import pytest

from src.etl.normalize_dates import (
    VenueNormalizer,
    build_lab_sessions,
    make_ist_session,
    parse_dd_mm_float,
    parse_event_date_string,
    parse_show_days,
    parse_timing_range,
)


@pytest.mark.parametrize(
    ("raw", "expected_start", "expected_end"),
    [
        ("2 : 00 pm  to 5:00p,", time(14, 0), time(17, 0)),
        ("9 : 00 am to 12 : 00pm", time(9, 0), time(12, 0)),
        ("9:00 AM TO 12:00 PM", time(9, 0), time(12, 0)),
        ("9:00 - 12:00", time(9, 0), time(12, 0)),
        ("2:00 - 5:00", time(14, 0), time(17, 0)),
    ],
)
def test_parse_timing_range_production_strings(
    raw: str, expected_start: time, expected_end: time
) -> None:
    start_t, end_t = parse_timing_range(raw)
    assert start_t == expected_start
    assert end_t == expected_end


def test_parse_event_date_single_with_time() -> None:
    parsed = parse_event_date_string("January 3. 2027, 1PM")
    assert parsed.dates == ["2027-01-03"]
    assert parsed.start_time == time(13, 0)
    session = make_ist_session("Event", parsed.dates[0], parsed.start_time, None)
    assert session.start_iso == "2027-01-03T13:00:00+05:30"
    assert session.end_iso == "2027-01-03T15:00:00+05:30"
    assert session.duration_estimated is True


def test_parse_event_date_trailing_comma_and_no_space() -> None:
    assert parse_event_date_string("January 6 ,2027,").dates == ["2027-01-06"]
    assert parse_event_date_string("January2,2027").dates == ["2027-01-02"]


def test_parse_event_date_range() -> None:
    parsed = parse_event_date_string("January 4 - 5, 2027")
    assert parsed.dates == ["2027-01-04", "2027-01-05"]
    assert parsed.start_time is None


def test_parse_event_date_ordinals_with_time() -> None:
    parsed = parse_event_date_string("January 3rd and 4th , 2027 ,7AM")
    assert parsed.dates == ["2027-01-03", "2027-01-04"]
    assert parsed.start_time == time(7, 0)


def test_parse_event_date_multi_round() -> None:
    parsed = parse_event_date_string("Round 1 : December 11th, 2026, Round 2: January 5th, 2027")
    assert parsed.registration_deadline_iso is not None
    assert parsed.registration_deadline_iso.startswith("2026-12-11")
    assert parsed.registration_deadline_iso.endswith("+05:30")
    assert parsed.dates == ["2027-01-05"]


def test_parse_dd_mm_floats() -> None:
    assert parse_dd_mm_float(2.01) == "2027-01-02"
    assert parse_dd_mm_float("6.01") == "2027-01-06"
    assert parse_dd_mm_float(5.01) == "2027-01-05"


def test_parse_show_days() -> None:
    assert parse_show_days("Sunday, Monday, Tuesday") == [
        "2027-01-03",
        "2027-01-04",
        "2027-01-05",
    ]


def test_build_lab_sessions_jan2_to_jan4() -> None:
    sessions = build_lab_sessions("9:00", "AM", "12:00", "PM")
    assert [s.start_iso for s in sessions] == [
        "2027-01-02T09:00:00+05:30",
        "2027-01-03T09:00:00+05:30",
        "2027-01-04T09:00:00+05:30",
    ]
    assert all(s.end_iso.endswith("12:00:00+05:30") for s in sessions)


@pytest.mark.parametrize(
    ("raw_venue", "expected_zone", "expected_online"),
    [
        ("New Acadamic Complex 2 - NAC2 block", "nac2_zone", False),
        ("NAC-2", "nac2_zone", False),
        ("Buildins Science Lab (BSB)", "bsb_zone", False),
        ("iit madras bsb", "bsb_zone", False),
        ("RJN", "rjn_rmn_zone", False),
        ("RJN/RMN", "rjn_rmn_zone", False),
        ("IITM,SAC", "sac_zone", False),
        ("student activity centre", "sac_zone", False),
        ("IIITD kancheepuram", "off_campus", False),
        ("Online Workshop", "online", True),
    ],
)
def test_venue_normalization(
    raw_venue: str, expected_zone: str, expected_online: bool
) -> None:
    normalizer = VenueNormalizer(Path("data/campus_zones.json"))
    zone, coords, is_online = normalizer.normalize(raw_venue)
    assert zone == expected_zone
    assert is_online is expected_online
    if expected_online:
        assert coords is None
    else:
        assert coords is not None
