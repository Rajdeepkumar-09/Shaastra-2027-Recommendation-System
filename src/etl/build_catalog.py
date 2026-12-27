"""Build `unified_catalog.json` from anonymized MasterEvents.csv, labs.csv, and Passport tiers."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, time
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import FESTIVAL_DATES, IST, PASSPORT_TIERS, PREREQUISITE_MAP, SESSION_MODE_OVERRIDES
from src.etl.normalize_dates import (
    VenueNormalizer,
    build_lab_sessions,
    make_ist_session,
    parse_dd_mm_float,
    parse_event_date_string,
    parse_show_days,
    parse_timing_range,
)
from src.schemas.catalog import (
    CatalogItem,
    Coordinates,
    IOHMetadata,
    PassportMetadata,
    Session,
)
from src.schemas.common import (
    Audience,
    CrowdLevel,
    EventCategory,
    PassportType,
    RegistrationStatus,
    SessionMode,
    ShowCategory,
    Vertical,
    WorkshopDomain,
    parse_pg_bool_optional,
)


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and val != val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in {"nan", "null", "none"} else s


def _safe_float(val: Any, default: float = 0.0) -> float:
    s = _clean_str(val)
    if not s:
        return default
    return float(s)


def _safe_int(val: Any) -> int | None:
    s = _clean_str(val)
    if not s:
        return None
    return int(float(s))


def _match_workshop_domain(raw: str) -> WorkshopDomain:
    norm = raw.strip().casefold()
    for member in WorkshopDomain:
        if member.value.casefold() == norm:
            return member
    raise ValueError(f"Unknown WorkshopDomain value: {raw!r}")


SCHOOL_ONLY_ITEM_IDS: frozenset[str] = frozenset(
    {
        "44e85017-b227-4c12-b13c-ff8479dd8a5d",  # MINDMAZE-SHAASTRA JUNIORS (up to class 12th)
        "7a37d6a0-6ade-4b57-a3ff-6b647b67cb02",  # Robocap (Grades II to XII)
    }
)


def _match_show_category(raw: str) -> ShowCategory | None:
    norm = raw.strip().upper()
    for member in ShowCategory:
        if member.value == norm:
            return member
    return None


def _build_workshop_item(row: pd.Series, venue_norm: VenueNormalizer) -> CatalogItem:
    item_id = _clean_str(row.get("eventID"))
    title = _clean_str(row.get("name"))
    raw_domain = _clean_str(row.get("domain")) or "OTHER"
    domain = _match_workshop_domain(raw_domain)

    desc1 = _clean_str(row.get("description"))
    desc2 = _clean_str(row.get("description2"))
    description = " ".join(p for p in (desc1, desc2) if p)

    price_orig = _safe_float(row.get("originalPrice"), 0.0)
    price_disc = _safe_float(row.get("actualPrice"), price_orig)

    is_kids = domain == WorkshopDomain.KIDS_SECTION and price_disc == 0.0
    audience = Audience.SCHOOL if is_kids else Audience.COLLEGE

    reg_status_raw = (_clean_str(row.get("registrationStatus")) or "OPEN").upper()
    reg_status = (
        RegistrationStatus.CLOSED
        if reg_status_raw == RegistrationStatus.CLOSED.value
        else RegistrationStatus.OPEN
    )
    is_active = reg_status != RegistrationStatus.CLOSED

    raw_venue = _clean_str(row.get("location")) or _clean_str(row.get("venue"))
    campus_zone, coords, is_online, round1_is_online, active_venue = (
        venue_norm.normalize_with_round_info(raw_venue)
    )

    raw_event_date = _clean_str(row.get("eventDate"))
    parsed_dates = parse_event_date_string(raw_event_date) if raw_event_date else None
    dates = parsed_dates.dates if parsed_dates and parsed_dates.dates else [FESTIVAL_DATES[0]]

    s1_raw = _clean_str(row.get("session1Timings"))
    s2_raw = _clean_str(row.get("session2Timings"))

    sessions: list[Session] = []
    if s1_raw:
        s1_start, s1_end = parse_timing_range(s1_raw)
        if s2_raw:
            s2_start, s2_end = parse_timing_range(s2_raw)
            if len(dates) >= 2:
                sessions.append(make_ist_session("Session 1", dates[0], s1_start, s1_end))
                sessions.append(make_ist_session("Session 2", dates[1], s2_start, s2_end))
            else:
                sessions.append(make_ist_session("Session 1", dates[0], s1_start, s1_end))
                sessions.append(make_ist_session("Session 2", dates[0], s2_start, s2_end))
        else:
            for idx, d in enumerate(dates, start=1):
                label = "Session 1" if len(dates) == 1 else f"Day {idx}"
                sessions.append(make_ist_session(label, d, s1_start, s1_end))
    elif parsed_dates and parsed_dates.start_time is not None:
        for idx, d in enumerate(dates, start=1):
            sessions.append(
                make_ist_session(f"Session {idx}", d, parsed_dates.start_time, None)
            )

    # Per-eventID override takes precedence over default same-day 2-session heuristic
    override_mode = SESSION_MODE_OVERRIDES.get(item_id)
    if override_mode is not None:
        session_mode = SessionMode(override_mode)
    elif len(sessions) == 2 and sessions[0].start_iso[:10] == sessions[1].start_iso[:10]:
        session_mode = SessionMode.CHOOSE_ONE
    else:
        session_mode = SessionMode.ALL_REQUIRED

    deadline_iso: str | None = None
    if parsed_dates and parsed_dates.registration_deadline_iso:
        deadline_iso = parsed_dates.registration_deadline_iso
    elif sessions:
        deadline_dt = datetime.fromisoformat(sessions[0].start_iso)
        deadline_iso = deadline_dt.isoformat()

    raw_tags = _clean_str(row.get("tags"))
    tags = [t.strip().lower() for t in raw_tags.split(",") if t.strip()] if raw_tags else []

    seats = _safe_int(row.get("seatsRemaining") or row.get("capacity"))

    return CatalogItem(
        item_id=item_id,
        vertical=Vertical.WORKSHOP,
        title=title,
        category=domain.value,
        domain=domain,
        show_category=None,
        tags=tags,
        description=description,
        audience=audience,
        price_original_inr=price_orig,
        price_discounted_inr=price_disc,
        passport_required=True,  # Confirmed mandatory for all workshops including free KIDS SECTION
        combo_eligible=not is_kids,
        is_online=is_online,
        round1_is_online=round1_is_online,
        prerequisite_ids=list(PREREQUISITE_MAP.get(item_id, [])),
        registration_status=reg_status,
        registration_deadline_iso=deadline_iso,
        spectator_open=False,
        seats_remaining=seats,
        is_active=is_active,
        venue=active_venue or raw_venue or None,
        campus_zone=campus_zone,
        coordinates=coords,
        session_mode=session_mode,
        sessions=sessions,
    )


def _build_event_item(row: pd.Series, venue_norm: VenueNormalizer) -> CatalogItem:
    item_id = _clean_str(row.get("eventID"))
    title = _clean_str(row.get("name"))
    raw_show_cat = _clean_str(row.get("showCategory")) or "IGNITE"
    show_cat = _match_show_category(raw_show_cat)
    category_label = show_cat.value if show_cat else raw_show_cat.upper()

    desc1 = _clean_str(row.get("description"))
    desc2 = _clean_str(row.get("description2"))
    description = " ".join(p for p in (desc1, desc2) if p)

    reg_status_raw = (_clean_str(row.get("registrationStatus")) or "OPEN").upper()
    reg_status = (
        RegistrationStatus.CLOSED
        if reg_status_raw == RegistrationStatus.CLOSED.value
        else RegistrationStatus.OPEN
    )
    is_active = reg_status != RegistrationStatus.CLOSED

    raw_venue = _clean_str(row.get("location")) or _clean_str(row.get("venue"))
    campus_zone, coords, is_online, round1_is_online, active_venue = (
        venue_norm.normalize_with_round_info(raw_venue)
    )

    dates: list[str] = []
    start_t: time | None = None
    deadline_iso: str | None = None

    raw_event_date = _clean_str(row.get("eventDate"))
    raw_sched_date = _clean_str(row.get("scheduleDate"))
    raw_show_days = _clean_str(row.get("showDays"))

    if raw_event_date:
        parsed = parse_event_date_string(raw_event_date)
        dates.extend(parsed.dates)
        start_t = parsed.start_time
        deadline_iso = parsed.registration_deadline_iso

    if not dates and raw_sched_date:
        dates.append(parse_dd_mm_float(raw_sched_date))

    if not dates and raw_show_days:
        dates.extend(parse_show_days(raw_show_days))

    if not dates:
        dates = [FESTIVAL_DATES[0]]

    # Deduplicate keeping chronological order
    dates = sorted(dict.fromkeys(dates))
    effective_start = start_t or time(10, 0)
    sessions = [
        make_ist_session(
            label=f"Day {idx}" if len(dates) > 1 else "Event Session",
            iso_date=d,
            start_t=effective_start,
            end_t=None,
            default_duration_hours=2,
        )
        for idx, d in enumerate(dates, start=1)
    ]

    spectator_open = parse_pg_bool_optional(row.get("spectatorOpen"), default=False)
    seats = _safe_int(row.get("seatsRemaining") or row.get("capacity"))
    raw_tags = _clean_str(row.get("tags"))
    tags = [t.strip().lower() for t in raw_tags.split(",") if t.strip()] if raw_tags else []

    audience = Audience.SCHOOL if item_id in SCHOOL_ONLY_ITEM_IDS else Audience.ALL

    return CatalogItem(
        item_id=item_id,
        vertical=Vertical.EVENT,
        title=title,
        category=category_label,
        domain=None,
        show_category=show_cat,
        tags=tags,
        description=description,
        audience=audience,
        price_original_inr=0.0,
        price_discounted_inr=0.0,
        passport_required=False,
        combo_eligible=False,
        is_online=is_online,
        round1_is_online=round1_is_online,
        prerequisite_ids=list(PREREQUISITE_MAP.get(item_id, [])),
        registration_status=reg_status,
        registration_deadline_iso=deadline_iso,
        spectator_open=spectator_open,
        seats_remaining=seats,
        is_active=is_active,
        venue=active_venue or raw_venue or None,
        campus_zone=campus_zone,
        coordinates=coords,
        session_mode=SessionMode.ALL_REQUIRED,
        sessions=sessions,
    )


def _build_lab_item(row: pd.Series, venue_norm: VenueNormalizer) -> CatalogItem:
    lab_id = _clean_str(row.get("id"))
    title = _clean_str(row.get("labName"))
    department = _clean_str(row.get("department")) or "GENERAL"
    description = _clean_str(row.get("description"))
    building = _clean_str(row.get("building"))
    floor = _clean_str(row.get("floor"))
    if floor:
        floor = floor.replace("Ground Foor", "Ground Floor").replace("ground foor", "ground floor")
        floor = floor.replace("Furth Floor", "Fourth Floor").replace("furth floor", "fourth floor")
    room = _clean_str(row.get("room"))

    venue_parts = [p for p in (building, f"Floor {floor}" if floor else "", f"Room {room}" if room else "") if p]
    venue_display = " | ".join(venue_parts) if venue_parts else None

    campus_zone, zone_coords, _ = venue_norm.normalize(building)
    lat_str = _clean_str(row.get("latitude"))
    lng_str = _clean_str(row.get("longitude"))
    coords = (
        Coordinates(lat=float(lat_str), lng=float(lng_str))
        if lat_str and lng_str
        else zone_coords
    )

    capacity = _safe_int(row.get("capacity"))
    raw_crowd = (_clean_str(row.get("crowdLevel")) or "low").lower().replace(" ", "_")
    crowd_level = CrowdLevel(raw_crowd)

    sessions = build_lab_sessions(
        _clean_str(row.get("startTime")) or "9:00",
        _clean_str(row.get("startMeridiem")) or "AM",
        _clean_str(row.get("endTime")) or "12:00",
        _clean_str(row.get("endMeridiem")) or "PM",
    )

    # Parse optional second daily time block when populated
    start2 = _clean_str(row.get("startTime2"))
    end2 = _clean_str(row.get("endTime2"))
    if start2 and end2:
        slot2_sessions = build_lab_sessions(
            start2,
            _clean_str(row.get("startMeridiem2")) or "PM",
            end2,
            _clean_str(row.get("endMeridiem2")) or "PM",
        )
        for s in slot2_sessions:
            s.label = f"{s.label} (Slot 2)"
        sessions.extend(slot2_sessions)

    is_hands_on = parse_pg_bool_optional(row.get("isHandsOn"), default=True)

    return CatalogItem(
        item_id=f"ioh-{lab_id}",
        vertical=Vertical.IOH,
        title=title,
        category=department,
        tags=[department.lower()],
        description=description,
        audience=Audience.ALL,
        price_original_inr=0.0,
        price_discounted_inr=0.0,
        passport_required=False,
        combo_eligible=False,
        is_online=False,
        registration_status=RegistrationStatus.OPEN,
        spectator_open=True,
        seats_remaining=capacity,
        is_active=True,
        venue=venue_display,
        campus_zone=campus_zone,
        coordinates=coords,
        session_mode=SessionMode.CHOOSE_ONE,
        sessions=sessions,
        ioh_metadata=IOHMetadata(
            department=department,
            crowd_level=crowd_level,
            is_hands_on=is_hands_on,
            capacity=capacity,
        ),
    )


def build_passport_items() -> list[CatalogItem]:
    """Emit the 4 deterministic Passport catalog items from config."""
    items: list[CatalogItem] = []
    for ptype_str, meta in PASSPORT_TIERS.items():
        items.append(
            CatalogItem(
                item_id=str(meta["item_id"]),
                vertical=Vertical.PASSPORT,
                title=str(meta["title"]),
                category="PASSPORT",
                tags=["passport", ptype_str.lower()],
                description=str(meta["description"]),
                audience=Audience.ALL,
                price_original_inr=float(meta["price_inr"]),
                price_discounted_inr=float(meta["price_inr"]),
                passport_required=False,
                combo_eligible=False,
                is_online=False,
                registration_status=RegistrationStatus.OPEN,
                is_active=True,
                passport_metadata=PassportMetadata(
                    passport_type=PassportType(ptype_str),
                    tier_rank=int(meta["tier_rank"]),
                    perks=list(meta["perks"]),
                ),
            )
        )
    return items


def build_unified_catalog(
    input_dir: Path,
    zones_path: Path = Path("data/campus_zones.json"),
) -> list[CatalogItem]:
    """Build and validate all CatalogItem objects from MasterEvents.csv, labs.csv, and Passports."""
    venue_norm = VenueNormalizer(zones_path)
    items: list[CatalogItem] = []

    master_path = input_dir / "MasterEvents.csv"
    if master_path.exists():
        master_df = pd.read_csv(master_path, dtype=str, keep_default_na=False)
        skipped_shows = 0
        for _, row in master_df.iterrows():
            cat_raw = _clean_str(row.get("eventCategory")).upper()
            if cat_raw == EventCategory.WORKSHOPS.value:
                items.append(_build_workshop_item(row, venue_norm))
            elif cat_raw == EventCategory.EVENTS.value:
                items.append(_build_event_item(row, venue_norm))
            elif cat_raw == "SHOWS":
                skipped_shows += 1
            else:
                raise ValueError(f"Unknown eventCategory {cat_raw!r} for eventID={row.get('eventID')}")
        if skipped_shows:
            print(f"Skipped {skipped_shows} SHOWS rows (not part of workshops/events catalog).")

    labs_path = input_dir / "labs.csv"
    if labs_path.exists():
        labs_df = pd.read_csv(labs_path, dtype=str, keep_default_na=False)
        for _, row in labs_df.iterrows():
            items.append(_build_lab_item(row, venue_norm))

    items.extend(build_passport_items())
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build unified_catalog.json from anonymized CSVs.")
    parser.add_argument("--input", type=Path, default=Path("data/anonymized"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/unified_catalog.json"))
    parser.add_argument("--zones", type=Path, default=Path("data/campus_zones.json"))
    args = parser.parse_args(argv)

    catalog = build_unified_catalog(args.input, args.zones)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = [item.model_dump(mode="json") for item in catalog]
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Built {len(catalog)} validated catalog items -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
