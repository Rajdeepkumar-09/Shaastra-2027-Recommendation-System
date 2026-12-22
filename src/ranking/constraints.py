"""Deterministic Stage-3 hard filters and score modifiers (`BUSINESS_RULES.md`).

Covers:
- Closed, inactive, sold-out, and already-owned filtering
- Schedule conflict checks (`all_required` vs `choose_one` partial slot filtering)
- Injectable `now` datetime for deterministic registration/Round-1 deadline filtering
- Accommodation `attending_days` filtering with `is_online=True` exception
- IOH strict active window (Jan 2-4, 2027)
- Audience guardrails (`KIDS SECTION` hidden for college/industry; hands-on boost)
- Prerequisite chains (`0.50x` penalty + tag if missing, `1.35x` boost if satisfied)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

from src.config import IOH_DATES, IST
from src.schemas.catalog import CatalogItem, Session
from src.schemas.common import Audience, RegistrationStatus, Role, SessionMode, Vertical


@dataclass
class FilterResult:
    """Result of evaluating a single candidate item against all hard constraints."""

    allowed: bool
    available_sessions: list[Session] = field(default_factory=list)
    score_multiplier: float = 1.0
    tags: list[str] = field(default_factory=list)
    reject_reason: str | None = None


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt


def intervals_overlap(
    start_a: datetime,
    end_a: datetime,
    start_b: datetime,
    end_b: datetime,
) -> bool:
    """Return True iff `[start_a, end_a)` and `[start_b, end_b)` strictly overlap."""
    return start_a < end_b and start_b < end_a


def build_confirmed_intervals(
    registered_item_ids: Iterable[str],
    catalog_by_id: dict[str, CatalogItem],
    selected_session_labels: dict[str, str] | None = None,
) -> list[tuple[datetime, datetime]]:
    """Collect confirmed `(start, end)` time intervals from owned/registered items.

    When `selected_session_labels` specifies the chosen batch label for a `CHOOSE_ONE`
    item, ONLY that session's interval is blocked; otherwise all sessions are blocked
    conservatively (`0%` conflict guarantee).

    NOTE: `PENDING` cart/checkout items must NEVER be passed here.
    """
    label_map = selected_session_labels or {}
    intervals: list[tuple[datetime, datetime]] = []
    for item_id in registered_item_ids:
        item = catalog_by_id.get(item_id)
        if item is None:
            continue
        chosen = label_map.get(item_id, "").strip().lower()
        if item.session_mode == SessionMode.CHOOSE_ONE and chosen:
            matched = [s for s in item.sessions if s.label.strip().lower() == chosen]
            target_sessions = matched if matched else item.sessions
        else:
            target_sessions = item.sessions
        for sess in target_sessions:
            intervals.append((_parse_iso(sess.start_iso), _parse_iso(sess.end_iso)))
    return intervals


def build_unknown_batch_intervals(
    registered_item_ids: Iterable[str],
    catalog_by_id: dict[str, CatalogItem],
    selected_session_labels: dict[str, str] | None = None,
) -> list[tuple[datetime, datetime]]:
    """Return intervals of `CHOOSE_ONE` registered items whose chosen batch is unknown."""
    label_map = selected_session_labels or {}
    intervals: list[tuple[datetime, datetime]] = []
    for item_id in registered_item_ids:
        item = catalog_by_id.get(item_id)
        if item is None or item.session_mode != SessionMode.CHOOSE_ONE:
            continue
        if label_map.get(item_id, "").strip():
            continue
        for sess in item.sessions:
            intervals.append((_parse_iso(sess.start_iso), _parse_iso(sess.end_iso)))
    return intervals


def _session_ist_date(session: Session) -> str:
    return _parse_iso(session.start_iso).astimezone(IST).date().isoformat()


def evaluate_item(
    item: CatalogItem,
    *,
    role: Role,
    registered_item_ids: set[str],
    cart_or_pending_ids: set[str],
    confirmed_intervals: list[tuple[datetime, datetime]],
    catalog_by_id: dict[str, CatalogItem],
    attending_days: set[str] | None = None,
    active_day: str | None = None,
    now: datetime | None = None,
    soft_warning_intervals: list[tuple[datetime, datetime]] | None = None,
) -> FilterResult:
    """Evaluate all deterministic Stage-3 hard filters & Phase-2 rule modifiers."""
    current_time = now if now is not None else datetime.now(IST)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=IST)

    # 1. Never return passports through recommendation filtering
    if item.vertical == Vertical.PASSPORT:
        return FilterResult(allowed=False, reject_reason="passport_excluded")

    # 2. Already-owned / confirmed registrations
    if item.item_id in registered_item_ids:
        return FilterResult(allowed=False, reject_reason="already_registered")

    # 3. Closed, inactive, or sold-out items
    if (
        not item.is_active
        or item.registration_status == RegistrationStatus.CLOSED
        or (item.seats_remaining is not None and item.seats_remaining == 0)
    ):
        return FilterResult(allowed=False, reject_reason="closed_or_sold_out")

    # 4. Audience guardrails: hide school-only items (KIDS SECTION, Juniors tracks) for college/industry
    if role in {Role.COLLEGE_STUDENT, Role.INDUSTRY} and item.audience == Audience.SCHOOL:
        return FilterResult(allowed=False, reject_reason="audience_restricted")

    # 5. Registration / Round-1 deadline check
    tags: list[str] = []
    if item.registration_deadline_iso is not None:
        deadline = _parse_iso(item.registration_deadline_iso)
        if deadline <= current_time:
            if not item.spectator_open:
                return FilterResult(allowed=False, reject_reason="deadline_expired")
            tags.append("Watch Live (Spectator)")

    # 6. IOH strict active window (Jan 2-4, 2027)
    if item.vertical == Vertical.IOH:
        if active_day is not None and active_day not in IOH_DATES:
            return FilterResult(allowed=False, reject_reason="ioh_outside_window")
        if attending_days and not (attending_days & set(IOH_DATES)):
            return FilterResult(allowed=False, reject_reason="ioh_outside_attending_days")

    # 7. Independent attending_days filter BEFORE active_day slice so multi-day ALL_REQUIRED
    #    workshops can appear on single-day itineraries when user attends ALL required days.
    candidate_sessions = list(item.sessions)
    if attending_days and not item.is_online:
        attending_sessions = [
            s for s in candidate_sessions if _session_ist_date(s) in attending_days
        ]
        if not attending_sessions:
            return FilterResult(allowed=False, reject_reason="outside_attending_days")
        if item.session_mode == SessionMode.ALL_REQUIRED and len(attending_sessions) < len(item.sessions):
            return FilterResult(allowed=False, reject_reason="all_required_outside_attending_days")
        candidate_sessions = attending_sessions

    if active_day is not None:
        candidate_sessions = [
            s for s in candidate_sessions if _session_ist_date(s) == active_day
        ]
        if not candidate_sessions:
            return FilterResult(allowed=False, reject_reason="not_on_active_day")

    # 8. Schedule conflict check (`all_required` checks ALL item.sessions, not just active_day!)
    if candidate_sessions:
        if item.session_mode == SessionMode.ALL_REQUIRED:
            any_overlap = any(
                intervals_overlap(
                    _parse_iso(sess.start_iso),
                    _parse_iso(sess.end_iso),
                    c_start,
                    c_end,
                )
                for sess in item.sessions
                for c_start, c_end in confirmed_intervals
            )
            if any_overlap:
                return FilterResult(allowed=False, reject_reason="schedule_conflict_all_required")
            available_sessions = candidate_sessions
        else:
            free_sessions: list[Session] = []
            for sess in candidate_sessions:
                s_start = _parse_iso(sess.start_iso)
                s_end = _parse_iso(sess.end_iso)
                if not any(
                    intervals_overlap(s_start, s_end, c_start, c_end)
                    for c_start, c_end in confirmed_intervals
                ):
                    free_sessions.append(sess)
            if not free_sessions:
                return FilterResult(allowed=False, reject_reason="schedule_conflict_all_slots")
            available_sessions = free_sessions
    else:
        available_sessions = []

    # 9. Optional soft warning when overlapping an alternate batch of an unknown CHOOSE_ONE booking
    if soft_warning_intervals and available_sessions:
        sw_check_sessions = (
            item.sessions if item.session_mode == SessionMode.ALL_REQUIRED else available_sessions
        )
        overlaps_soft = any(
            intervals_overlap(
                _parse_iso(sess.start_iso),
                _parse_iso(sess.end_iso),
                sw_start,
                sw_end,
            )
            for sess in sw_check_sessions
            for sw_start, sw_end in soft_warning_intervals
        )
        if overlaps_soft:
            tags.append("Check batch conflict")

    # 10. Phase-2 deterministic score multipliers (hands-on audience boost & prerequisites)
    multiplier = 1.0
    if (
        item.vertical == Vertical.IOH
        and item.ioh_metadata is not None
        and item.ioh_metadata.is_hands_on
        and role in {Role.SCHOOL_STUDENT, Role.GENERAL_PUBLIC}
    ):
        multiplier *= 1.25

    if item.prerequisite_ids:
        satisfied_pool = registered_item_ids | cart_or_pending_ids
        missing = [pid for pid in item.prerequisite_ids if pid not in satisfied_pool]
        if missing:
            multiplier *= 0.50
            for pid in missing:
                prereq_item = catalog_by_id.get(pid)
                label = prereq_item.title if prereq_item else pid
                tags.append(f"Requires {label}")
        else:
            multiplier *= 1.35

    return FilterResult(
        allowed=True,
        available_sessions=available_sessions,
        score_multiplier=multiplier,
        tags=tags,
    )
