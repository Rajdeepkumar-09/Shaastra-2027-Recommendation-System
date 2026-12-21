"""User profile, interaction record, and event telemetry Pydantic v2 schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.schemas.common import (
    ComboEnum,
    EventType,
    GroupType,
    IndividualCategory,
    PassportType,
    PaymentState,
    RegisterType,
    Role,
    SelectedSlot,
    TelemetryEventType,
    UserClass,
    map_user_class_to_role,
    parse_pg_bool,
    parse_pg_bool_optional,
)


class TelemetryEvent(BaseModel):
    """Schema for frontend event telemetry (`POST /api/v1/events/log`)."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, description="HMAC-SHA256 hashed surrogate user ID")
    item_id: str = Field(min_length=1)
    event_type: TelemetryEventType
    timestamp_iso: str

    @field_validator("timestamp_iso", mode="after")
    @classmethod
    def validate_tz_aware(cls, v: str) -> str:
        dt = datetime.fromisoformat(v)
        if dt.tzinfo is None:
            raise ValueError("timestamp_iso must be timezone-aware ISO-8601")
        return v


class InteractionRecord(BaseModel):
    """Normalized weighted interaction row stored in interactions.parquet."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, description="Hashed shaastraID or email_hash")
    item_id: str = Field(min_length=1)
    event_type: EventType
    weight: float = Field(gt=0.0)
    is_confirmed_ownership: bool
    source_table: str = Field(min_length=1)
    payment_state: PaymentState | None = None
    combo: ComboEnum | None = None
    passport_type: PassportType | None = None
    timestamp_iso: str | None = None

    @field_validator("is_confirmed_ownership", mode="before")
    @classmethod
    def coerce_bool(cls, v: Any) -> bool:
        return parse_pg_bool(v)


class UserProfile(BaseModel):
    """Anonymized user profile assembled from User, Passport, Accommodation, and IOHReg."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1)
    email_hash: str | None = None
    user_class: UserClass | None = None
    role: Role = Role.GENERAL_PUBLIC
    course: str | None = None
    specialization: str | None = None
    profession: str | None = None
    is_iitm: bool = False
    attending_days: list[str] = Field(default_factory=list)
    passport_tier_rank: int = Field(default=0, ge=0, le=4)
    pending_passport_type: PassportType | None = None
    registered_item_ids: list[str] = Field(default_factory=list)
    pending_workshop_ids: list[str] = Field(default_factory=list)
    ioh_selected_slot: SelectedSlot | None = None
    is_person_with_disability: bool = False
    ioh_register_type: RegisterType | None = None
    ioh_individual_category: IndividualCategory | None = None
    ioh_group_type: GroupType | None = None

    @field_validator("is_iitm", "is_person_with_disability", mode="before")
    @classmethod
    def coerce_pg_bools(cls, v: Any) -> bool:
        return parse_pg_bool_optional(v, default=False)

    @field_validator("role", mode="before")
    @classmethod
    def derive_role(cls, v: Any) -> Role:
        if isinstance(v, Role):
            return v
        if v is None:
            return Role.GENERAL_PUBLIC
        if isinstance(v, str):
            norm = v.strip().lower()
            for member in Role:
                if member.value == norm:
                    return member
            return map_user_class_to_role(v)
        return Role.GENERAL_PUBLIC

    def zero_click_profile_text(self) -> str:
        """Build the zero-click cold-start embedding text from User.csv attributes."""
        parts = [
            self.user_class.value if self.user_class else "",
            self.course or "",
            self.specialization or "",
            self.profession or "",
        ]
        return " | ".join(p.strip() for p in parts if p and p.strip())
