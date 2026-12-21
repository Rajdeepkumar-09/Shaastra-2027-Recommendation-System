"""Strict enums and Postgres boolean parsers shared across schemas and ETL."""

from __future__ import annotations

from enum import Enum
from typing import Any


def parse_pg_bool(val: Any) -> bool:
    """Convert Postgres boolean representations ('t'/'f', 'true'/'false', bool) to bool.

    Raises ValueError on unrecognized or missing values.
    """
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        normalized = val.strip().lower()
        if normalized in {"t", "true", "yes", "y", "1"}:
            return True
        if normalized in {"f", "false", "no", "n", "0"}:
            return False
    raise ValueError(f"Invalid Postgres boolean value: {val!r}")


def parse_pg_bool_optional(val: Any, *, default: bool = False) -> bool:
    """Parse a Postgres boolean, returning `default` for None/empty/NaN values."""
    if val is None:
        return default
    if isinstance(val, float) and val != val:  # NaN check without importing math
        return default
    if isinstance(val, str) and val.strip().lower() in {"", "nan", "null", "none"}:
        return default
    return parse_pg_bool(val)


class Vertical(str, Enum):
    WORKSHOP = "workshop"
    EVENT = "event"
    IOH = "ioh"
    PASSPORT = "passport"
    MERCH = "merch"


class Audience(str, Enum):
    SCHOOL = "school"
    COLLEGE = "college"
    ALL = "all"


class SessionMode(str, Enum):
    ALL_REQUIRED = "all_required"
    CHOOSE_ONE = "choose_one"


class CrowdLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    VERY_HIGH = "very_high"

    @classmethod
    def _missing_(cls, value: object) -> CrowdLevel | None:
        if isinstance(value, str):
            norm = value.strip().lower().replace(" ", "_")
            for member in cls:
                if member.value == norm:
                    return member
        return None


class Role(str, Enum):
    SCHOOL_STUDENT = "school_student"
    COLLEGE_STUDENT = "college_student"
    ACADEMICIAN = "academician"
    INDUSTRY = "industry"
    GENERAL_PUBLIC = "general_public"


class EventType(str, Enum):
    PAGE_VIEW = "page_view"
    BOOKMARK = "bookmark"
    ADD_TO_CART = "add_to_cart"
    REGISTER = "register"
    PURCHASE = "purchase"


class TelemetryEventType(str, Enum):
    """Telemetry event types emitted by the frontend client."""

    PAGE_VIEW = "page_view"
    BOOKMARK = "bookmark"
    ADD_TO_CART = "add_to_cart"
    REGISTER = "register"


class EventCategory(str, Enum):
    WORKSHOPS = "WORKSHOPS"
    EVENTS = "EVENTS"


class WorkshopDomain(str, Enum):
    AI_AND_BIOTECHNOLOGIES = "AI & BIOTECHNOLOGIES"
    ARTIFICIAL_INTELLIGENCE = "ARTIFICIAL INTELLIGENCE"
    CYBERSECURITY_AND_TECHNOLOGY = "CYBERSECURITY & TECHNOLOGY"
    DESIGN_ENGINEERING = "DESIGN ENGINEERING"
    ELECTRONICS_AND_EMBEDDED_ENGINEERING = "ELECTRONICS & EMBEDDED ENGINEERING"
    FINANCE_AND_MARKETING = "FINANCE & MARKETING"
    HACKATHON_WORKSHOP = "Hackathon + workshop"
    KIDS_SECTION = "KIDS SECTION"
    QUANTUM_WORKSHOPS = "QUANTUM WORKSHOPS"
    ROCKETRY_AND_ROBOTICS = "ROCKETRY & ROBOTICS"


class ShowCategory(str, Enum):
    AEROFEST = "AEROFEST"
    BIOGEN = "BIOGEN"
    CODING_AND_LOGIC = "CODING & LOGIC"
    DESIGN_AND_BUILD = "DESIGN & BUILD"
    ELECFEST = "ELECFEST"
    IGNITE = "IGNITE"


class RegistrationStatus(str, Enum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"


class ComboEnum(str, Enum):
    SINGLE = "SINGLE"
    TWO_WORKSHOPS = "2_WORKSHOPS"
    THREE_WORKSHOPS = "3_WORKSHOPS"


class PassportType(str, Enum):
    STANDARD = "STANDARD"
    SILVER = "SILVER"
    GOLD = "GOLD"
    PLATINUM = "PLATINUM"


class PaymentState(str, Enum):
    INITIATED = "INITIATED"
    PENDING = "PENDING"
    SUCCESS = "SUCCESS"
    CANCELLED = "CANCELLED"


class UserClass(str, Enum):
    COLLEGE = "COLLEGE"
    SCHOOL = "SCHOOL"
    PROFESSIONAL = "PROFESSIONAL"


class SelectedSlot(str, Enum):
    JAN2_FORENOON = "2jan_forenoon"
    JAN2_AFTERNOON = "2jan_afternoon"
    JAN3_FORENOON = "3jan_forenoon"
    JAN3_AFTERNOON = "3jan_afternoon"
    JAN4_FORENOON = "4jan_forenoon"
    JAN4_AFTERNOON = "4jan_afternoon"


class RegisterType(str, Enum):
    GROUP = "GROUP"
    INDIVIDUAL = "INDIVIDUAL"


class IndividualCategory(str, Enum):
    ACADEMICIAN = "ACADEMICIAN"
    COLLEGE_STUDENT = "COLLEGE_STUDENT"
    INDUSTRY_PROFESSIONAL = "INDUSTRY_PROFESSIONAL"
    OTHERS = "OTHERS"


class GroupType(str, Enum):
    FAMILY = "FAMILY"
    INSTITUTE = "INSTITUTE"


def map_user_class_to_role(user_class: UserClass | str | None) -> Role:
    """Map User.csv `class` values to canonical recommendation roles."""
    if user_class is None:
        return Role.GENERAL_PUBLIC
    value = user_class.value if isinstance(user_class, UserClass) else str(user_class).strip().upper()
    if value == UserClass.COLLEGE.value:
        return Role.COLLEGE_STUDENT
    if value == UserClass.SCHOOL.value:
        return Role.SCHOOL_STUDENT
    if value == UserClass.PROFESSIONAL.value:
        return Role.INDUSTRY
    return Role.GENERAL_PUBLIC
