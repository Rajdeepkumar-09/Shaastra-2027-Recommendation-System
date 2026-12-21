"""Unified catalog item Pydantic v2 schemas matching DATA_CONTRACT.md."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.schemas.common import (
    Audience,
    CrowdLevel,
    PassportType,
    RegistrationStatus,
    SessionMode,
    ShowCategory,
    Vertical,
    WorkshopDomain,
    parse_pg_bool,
)


class Coordinates(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)


class Session(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    start_iso: str
    end_iso: str
    duration_estimated: bool = False

    @model_validator(mode="after")
    def validate_times(self) -> Session:
        start_dt = datetime.fromisoformat(self.start_iso)
        end_dt = datetime.fromisoformat(self.end_iso)
        if start_dt.tzinfo is None or end_dt.tzinfo is None:
            raise ValueError("Session timestamps must be timezone-aware ISO-8601 strings")
        if end_dt <= start_dt:
            raise ValueError(
                f"Session end_iso ({self.end_iso}) must be after start_iso ({self.start_iso})"
            )
        return self


class IOHMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    department: str | None = None
    crowd_level: CrowdLevel = CrowdLevel.LOW
    is_hands_on: bool = True
    capacity: int | None = Field(default=None, ge=0)

    @field_validator("crowd_level", mode="before")
    @classmethod
    def normalize_crowd_level(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and not v.strip()):
            return CrowdLevel.LOW
        if isinstance(v, str):
            return v.strip().lower().replace(" ", "_")
        return v

    @field_validator("is_hands_on", mode="before")
    @classmethod
    def coerce_pg_bool(cls, v: Any) -> bool:
        return parse_pg_bool(v)


class PassportMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passport_type: PassportType
    tier_rank: int = Field(ge=1, le=4)
    perks: list[str] = Field(default_factory=list)


class CatalogItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    vertical: Vertical
    title: str = Field(min_length=1)
    category: str = Field(min_length=1)
    domain: WorkshopDomain | None = None
    show_category: ShowCategory | None = None
    tags: list[str] = Field(default_factory=list)
    description: str = ""
    audience: Audience = Audience.ALL
    price_original_inr: float = Field(default=0.0, ge=0.0)
    price_discounted_inr: float = Field(default=0.0, ge=0.0)
    passport_required: bool = False
    combo_eligible: bool = False
    is_online: bool = False
    round1_is_online: bool = False
    prerequisite_ids: list[str] = Field(default_factory=list)
    registration_status: RegistrationStatus = RegistrationStatus.OPEN
    registration_deadline_iso: str | None = None
    spectator_open: bool = False
    seats_remaining: int | None = Field(default=None, ge=0)
    is_active: bool = True
    venue: str | None = None
    campus_zone: str | None = None
    coordinates: Coordinates | None = None
    session_mode: SessionMode = SessionMode.ALL_REQUIRED
    sessions: list[Session] = Field(default_factory=list)
    ioh_metadata: IOHMetadata | None = None
    passport_metadata: PassportMetadata | None = None

    @field_validator(
        "passport_required",
        "combo_eligible",
        "is_online",
        "round1_is_online",
        "spectator_open",
        "is_active",
        mode="before",
    )
    @classmethod
    def coerce_pg_bools(cls, v: Any) -> bool:
        return parse_pg_bool(v)

    @field_validator("registration_status", mode="before")
    @classmethod
    def normalize_reg_status(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().upper()
        return v

    @field_validator("registration_deadline_iso", mode="after")
    @classmethod
    def validate_deadline_tz(cls, v: str | None) -> str | None:
        if v is not None:
            dt = datetime.fromisoformat(v)
            if dt.tzinfo is None:
                raise ValueError("registration_deadline_iso must be timezone-aware IST ISO-8601")
        return v

    @model_validator(mode="after")
    def validate_vertical_metadata(self) -> CatalogItem:
        if self.vertical == Vertical.IOH and self.ioh_metadata is None:
            raise ValueError("IOH catalog items must include ioh_metadata")
        if self.vertical == Vertical.PASSPORT and self.passport_metadata is None:
            raise ValueError("Passport catalog items must include passport_metadata")
        return self
