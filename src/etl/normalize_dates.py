"""Normalizers for messy production dates, timings, DD.MM floats, and campus venues."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

from src.config import FESTIVAL_YEAR, IOH_DATES, IST
from src.schemas.catalog import Coordinates, Session

MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "janurary": 1,
    "januray": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

WEEKDAY_TO_FESTIVAL_DATE: dict[str, str] = {
    date.fromisoformat(d).strftime("%A").lower(): d
    for d in ("2027-01-02", "2027-01-03", "2027-01-04", "2027-01-05", "2027-01-06")
}

_MONTH_NAMES_RE = "|".join(sorted(MONTH_MAP.keys(), key=len, reverse=True))

# Time token: handles "2 : 00 pm", "5:00p", "1PM", "7AM", "12 : 00pm", "9:00"
_TIME_TOKEN_RE = re.compile(
    r"(?<!\d)(?P<hour>\d{1,2})(?:\s*:\s*(?P<minute>\d{2}))?\s*(?P<mer>a\.?m\.?|p\.?m\.?|a|p)?(?![a-zA-Z0-9])",
    re.IGNORECASE,
)

# Multi-round pattern: "Round 1 : December 11th, 2026, Round 2: January 5th, 2027"
_ROUND_RE = re.compile(
    r"round\s*(?P<num>\d+)\s*:\s*(?P<text>.*?)(?=(?:,?\s*round\s*\d+\s*:)|$)",
    re.IGNORECASE,
)

# Date range pattern: "January 4 - 5, 2027" or "January 3rd and 4th , 2027"
_DATE_RANGE_RE = re.compile(
    rf"(?P<month>{_MONTH_NAMES_RE})\s*"
    r"(?P<d1>\d{1,2})(?:st|nd|rd|th)?\s*"
    r"(?:-|–|—|to|and|&)\s*"
    r"(?P<d2>\d{1,2})(?:st|nd|rd|th)?\s*"
    r"[.,]?\s*(?P<year>\d{4})?",
    re.IGNORECASE,
)

# Single date pattern: "January 3. 2027", "January 6 ,2027,", "January2,2027", "December 11th, 2026"
_SINGLE_DATE_RE = re.compile(
    rf"(?P<month>{_MONTH_NAMES_RE})\s*"
    r"(?P<day>\d{1,2})(?:st|nd|rd|th)?\s*"
    r"[.,]?\s*(?P<year>\d{4})?",
    re.IGNORECASE,
)

_TRAILING_TIME_RE = re.compile(
    r"[,.\s]+(?P<hour>\d{1,2})(?:\s*:\s*(?P<minute>\d{2}))?\s*(?P<mer>a\.?m\.?|p\.?m\.?|a|p)\b",
    re.IGNORECASE,
)


@dataclass
class ParsedEventDates:
    """Structured result from parsing messy eventDate / scheduleDate strings."""

    dates: list[str]
    start_time: time | None = None
    registration_deadline_iso: str | None = None
    round_dates: dict[int, list[str]] | None = None


def _normalize_meridiem(mer: str | None) -> str | None:
    if not mer:
        return None
    m = mer.lower().replace(".", "")
    if m.startswith("a"):
        return "am"
    if m.startswith("p"):
        return "pm"
    return None


def _to_24h(hour: int, minute: int, meridiem: str | None) -> time:
    mer = _normalize_meridiem(meridiem)
    if mer == "am":
        h = 0 if hour == 12 else hour
    elif mer == "pm":
        h = 12 if hour == 12 else hour + 12
    else:
        # Missing meridiem heuristic for festival schedule blocks
        if 7 <= hour <= 11:
            h = hour
        elif hour == 12:
            h = 12
        elif 1 <= hour <= 6:
            h = hour + 12
        else:
            h = hour
    if not (0 <= h <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid parsed time: {hour}:{minute} ({meridiem})")
    return time(hour=h, minute=minute)


def parse_dd_mm_float(val: float | int | str, *, default_year: int = FESTIVAL_YEAR) -> str:
    """Parse MasterEvents.scheduleDate DD.MM float (e.g., 2.01 -> '2027-01-02')."""
    if val is None or (isinstance(val, float) and val != val):
        raise ValueError("scheduleDate is empty/NaN")
    raw = str(val).strip()
    if not raw:
        raise ValueError("scheduleDate is empty")

    if "." in raw:
        day_str, month_str = raw.split(".", 1)
        # Preserve two-digit month even if float lost trailing zero (e.g., 2.1 -> month 10)
        month_padded = month_str.ljust(2, "0")[:2]
        day = int(day_str)
        month = int(month_padded)
    else:
        day = int(raw)
        month = 1

    year = default_year - 1 if month == 12 and default_year == FESTIVAL_YEAR else default_year
    return date(year, month, day).isoformat()


def parse_show_days(raw: str | None) -> list[str]:
    """Map weekday strings like 'Sunday, Monday, Tuesday' to Shaastra 2027 ISO dates."""
    if not raw or not str(raw).strip():
        return []
    found: list[str] = []
    for part in re.split(r"[,/&]|and", str(raw), flags=re.IGNORECASE):
        key = part.strip().lower()
        if key in WEEKDAY_TO_FESTIVAL_DATE:
            iso_d = WEEKDAY_TO_FESTIVAL_DATE[key]
            if iso_d not in found:
                found.append(iso_d)
    return sorted(found)


def parse_timing_range(raw: str) -> tuple[time, time]:
    """Parse messy workshop/lab timing strings into `(start_time, end_time)`.

    Handles:
      - '2 : 00 pm  to 5:00p,'
      - '9 : 00 am to 12 : 00pm'
      - '9:00 AM TO 12:00 PM'
      - '9:00 - 12:00'
      - '2:00 - 5:00'
    """
    if not raw or not str(raw).strip():
        raise ValueError("Empty timing string")
    cleaned = str(raw).strip().rstrip(",.;")
    parts = re.split(r"\bto\b|[-–—]", cleaned, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        raise ValueError(f"Could not split timing range: {raw!r}")

    left_match = _TIME_TOKEN_RE.search(parts[0].strip())
    right_match = _TIME_TOKEN_RE.search(parts[1].strip())
    if not left_match or not right_match:
        raise ValueError(f"Could not parse time tokens from: {raw!r}")

    lh = int(left_match.group("hour"))
    lm = int(left_match.group("minute") or 0)
    lmer = _normalize_meridiem(left_match.group("mer"))

    rh = int(right_match.group("hour"))
    rm = int(right_match.group("minute") or 0)
    rmer = _normalize_meridiem(right_match.group("mer"))

    # Infer missing meridiem on start from end (or vice versa) when unambiguous
    if lmer is None and rmer == "am":
        lmer = "am"
    elif lmer is None and rmer == "pm" and rh == 12 and 7 <= lh <= 11:
        lmer = "am"
    elif lmer is None and rmer == "pm" and lh < rh:
        lmer = "pm"

    if rmer is None and lmer == "pm":
        rmer = "pm"
    elif rmer is None and lmer == "am" and 1 <= rh <= 6:
        rmer = "pm"

    start_t = _to_24h(lh, lm, lmer)
    end_t = _to_24h(rh, rm, rmer)

    # Handle wrap-over noon like 10:00 - 1:00
    if (end_t.hour, end_t.minute) <= (start_t.hour, start_t.minute) and rmer is None and end_t.hour < 12:
        end_t = time(hour=end_t.hour + 12, minute=end_t.minute)

    if (end_t.hour, end_t.minute) <= (start_t.hour, start_t.minute):
        raise ValueError(f"Parsed end time {end_t} is not after start time {start_t} for {raw!r}")

    return start_t, end_t


def _extract_dates_and_time(text: str, *, default_year: int = FESTIVAL_YEAR) -> tuple[list[str], time | None]:
    dates: list[str] = []
    working = text.strip().rstrip(",.;")

    # Check date range first ("January 4 - 5, 2027", "January 3rd and 4th , 2027")
    range_match = _DATE_RANGE_RE.search(working)
    if range_match:
        month = MONTH_MAP[range_match.group("month").lower()]
        d1 = int(range_match.group("d1"))
        d2 = int(range_match.group("d2"))
        year = int(range_match.group("year")) if range_match.group("year") else (
            default_year - 1 if month == 12 and default_year == FESTIVAL_YEAR else default_year
        )
        start_d = date(year, month, d1)
        end_d = date(year, month, d2)
        if end_d < start_d:
            raise ValueError(f"Date range end before start in {text!r}")
        cur = start_d
        while cur <= end_d:
            dates.append(cur.isoformat())
            cur += timedelta(days=1)
        remainder = working[range_match.end():]
    else:
        single_match = _SINGLE_DATE_RE.search(working)
        if not single_match:
            return [], None
        month = MONTH_MAP[single_match.group("month").lower()]
        day = int(single_match.group("day"))
        year = int(single_match.group("year")) if single_match.group("year") else (
            default_year - 1 if month == 12 and default_year == FESTIVAL_YEAR else default_year
        )
        dates.append(date(year, month, day).isoformat())
        remainder = working[single_match.end():]

    parsed_time: time | None = None
    # Trailing time after date, e.g. ", 1PM" or " ,7AM"
    time_match = _TRAILING_TIME_RE.search(remainder)
    if time_match and time_match.group("mer"):
        parsed_time = _to_24h(
            int(time_match.group("hour")),
            int(time_match.group("minute") or 0),
            time_match.group("mer"),
        )
    return dates, parsed_time


def parse_event_date_string(raw: str, *, default_year: int = FESTIVAL_YEAR) -> ParsedEventDates:
    """Parse messy production date strings including ranges, ordinals, typos, and multi-round."""
    if raw is None or not str(raw).strip():
        raise ValueError("Empty date string")
    text = str(raw).strip()

    round_matches = list(_ROUND_RE.finditer(text))
    if round_matches:
        round_dates: dict[int, list[str]] = {}
        deadline_iso: str | None = None
        offline_dates: list[str] = []
        offline_time: time | None = None
        for m in round_matches:
            rnum = int(m.group("num"))
            rtext = m.group("text").strip().rstrip(",")
            rdates, rtime = _extract_dates_and_time(rtext, default_year=default_year)
            if not rdates:
                continue
            round_dates[rnum] = rdates
            if rnum == 1:
                deadline_t = rtime or time(23, 59, 59)
                deadline_iso = datetime.combine(
                    date.fromisoformat(rdates[0]), deadline_t, tzinfo=IST
                ).isoformat()
            else:
                offline_dates.extend(rdates)
                if rtime and offline_time is None:
                    offline_time = rtime
        if not offline_dates and 1 in round_dates:
            offline_dates = list(round_dates[1])
        return ParsedEventDates(
            dates=offline_dates,
            start_time=offline_time,
            registration_deadline_iso=deadline_iso,
            round_dates=round_dates,
        )

    dates, parsed_time = _extract_dates_and_time(text, default_year=default_year)
    if not dates:
        # Try DD.MM float fallback
        try:
            iso_d = parse_dd_mm_float(text, default_year=default_year)
            return ParsedEventDates(dates=[iso_d])
        except ValueError as exc:
            raise ValueError(f"Unparseable date string: {raw!r}") from exc

    return ParsedEventDates(dates=dates, start_time=parsed_time)


def make_ist_session(
    label: str,
    iso_date: str,
    start_t: time,
    end_t: time | None = None,
    *,
    default_duration_hours: int = 2,
) -> Session:
    """Construct a timezone-aware IST `Session`, estimating end time if missing."""
    d = date.fromisoformat(iso_date)
    start_dt = datetime.combine(d, start_t, tzinfo=IST)
    if end_t is None:
        end_dt = start_dt + timedelta(hours=default_duration_hours)
        estimated = True
    else:
        end_dt = datetime.combine(d, end_t, tzinfo=IST)
        estimated = False
    return Session(
        label=label,
        start_iso=start_dt.isoformat(),
        end_iso=end_dt.isoformat(),
        duration_estimated=estimated,
    )


def build_lab_sessions(
    start_time_str: str,
    start_meridiem: str,
    end_time_str: str,
    end_meridiem: str,
    *,
    dates: tuple[str, ...] = IOH_DATES,
) -> list[Session]:
    """Build daily Jan 2-4 IST sessions for a `labs.csv` IOH lab."""
    timing = f"{start_time_str} {start_meridiem} to {end_time_str} {end_meridiem}"
    start_t, end_t = parse_timing_range(timing)
    return [
        make_ist_session(
            label=f"IOH {d}",
            iso_date=d,
            start_t=start_t,
            end_t=end_t,
        )
        for d in dates
    ]


_VENUE_ROUND_RE = re.compile(
    r"round\s*(?P<num>\d+)\s*:\s*(?P<text>.*?)(?=(?:[,;]\s*round\s*\d+\s*:)|$)",
    re.IGNORECASE,
)

_ONLINE_EXACT_TOKENS: frozenset[str] = frozenset(
    {"online", "online workshop", "online event", "virtual", "zoom", "google meet"}
)


def parse_venue_with_rounds(raw_venue: str | None) -> tuple[str, bool, bool]:
    """Extract `(active_venue_text, active_is_online, round1_is_online)`.

    For multi-round location strings like
    `"Round 1: Online, Round 2: New i.e lab, IITM"`, `active_is_online` reflects
    ONLY the final/active round while `round1_is_online` records Round 1.
    """
    if not raw_venue or not str(raw_venue).strip():
        return "", False, False

    raw = str(raw_venue).strip()
    matches = list(_VENUE_ROUND_RE.finditer(raw))
    if matches:
        round_map: dict[int, str] = {}
        for m in matches:
            rnum = int(m.group("num"))
            rtext = m.group("text").strip().strip(",;")
            round_map[rnum] = rtext

        r1_text = round_map.get(1, "").strip().lower()
        round1_is_online = r1_text in _ONLINE_EXACT_TOKENS or r1_text.startswith("online")

        final_num = max(round_map.keys())
        active_text = round_map[final_num]
        active_lower = active_text.strip().lower()
        active_is_online = active_lower in _ONLINE_EXACT_TOKENS
        return active_text, active_is_online, round1_is_online

    cleaned = raw.strip().lower()
    is_online = cleaned in _ONLINE_EXACT_TOKENS
    return raw, is_online, False


class VenueNormalizer:
    """Normalizes noisy production venue/building strings to canonical campus zones."""

    def __init__(self, zones_path: Path = Path("data/campus_zones.json")) -> None:
        data = json.loads(zones_path.read_text(encoding="utf-8"))
        self.zones: dict[str, dict] = data["zones"]
        self._aliases: list[tuple[str, str]] = []
        for zone_id, meta in self.zones.items():
            for alias in meta.get("aliases", []):
                self._aliases.append((self._clean(alias), zone_id))
        # Match longest aliases first so "new acadamic complex 2 - nac2 block" wins over "nac"
        self._aliases.sort(key=lambda pair: len(pair[0]), reverse=True)

    @staticmethod
    def _clean(raw: str) -> str:
        text = raw.strip().lower()
        text = re.sub(r"\s+", " ", text)
        return text

    def _match_zone(self, text: str) -> tuple[str, Coordinates | None]:
        cleaned = self._clean(text)
        compact = re.sub(r"[^a-z0-9]", "", cleaned)
        if not cleaned:
            return "unknown", None

        # Exact alias pass
        for alias, zone_id in self._aliases:
            if zone_id == "online":
                continue
            if cleaned == alias or compact == re.sub(r"[^a-z0-9]", "", alias):
                meta = self.zones[zone_id]
                coords = Coordinates(**meta["coordinates"]) if meta.get("coordinates") else None
                return zone_id, coords

        # Substring pass (longest first; never match "online" loosely)
        for alias, zone_id in self._aliases:
            if zone_id == "online":
                continue
            if alias and (alias in cleaned or re.sub(r"[^a-z0-9]", "", alias) in compact):
                meta = self.zones[zone_id]
                coords = Coordinates(**meta["coordinates"]) if meta.get("coordinates") else None
                return zone_id, coords

        return "unknown", None

    def normalize_with_round_info(
        self, raw_venue: str | None
    ) -> tuple[str, Coordinates | None, bool, bool, str]:
        """Return `(campus_zone_id, Coordinates | None, is_online, round1_is_online, active_venue)`."""
        active_venue, active_is_online, round1_is_online = parse_venue_with_rounds(raw_venue)
        if active_is_online:
            return "online", None, True, round1_is_online, active_venue
        zone_id, coords = self._match_zone(active_venue)
        return zone_id, coords, False, round1_is_online, active_venue

    def normalize(self, raw_venue: str | None) -> tuple[str, Coordinates | None, bool]:
        """Return `(campus_zone_id, Coordinates | None, is_online)`."""
        zone_id, coords, is_online, _r1, _active = self.normalize_with_round_info(raw_venue)
        return zone_id, coords, is_online
