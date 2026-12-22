"""FastAPI request/response contract schemas matching API_SPEC.md (no routes in Phase 1)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.catalog import Session
from src.schemas.common import PassportType, Role, SelectedSlot, Vertical


class HomeRecommendRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1)
    role: Role = Role.GENERAL_PUBLIC
    specialization: str | None = None
    course: str | None = None
    profession: str | None = None
    interests: list[str] = Field(default_factory=list)
    attending_days: list[str] = Field(default_factory=list)
    registered_item_ids: list[str] = Field(default_factory=list)
    cart_item_ids: list[str] = Field(default_factory=list)
    pending_workshop_ids: list[str] = Field(default_factory=list)
    viewed_item_ids: list[str] = Field(default_factory=list)
    bookmarked_item_ids: list[str] = Field(default_factory=list)
    passport_tier_rank: int = Field(default=0, ge=0, le=4)
    pending_passport_type: PassportType | None = None
    ioh_selected_slot: SelectedSlot | None = None
    is_person_with_disability: bool = False
    selected_session_labels: dict[str, str] = Field(default_factory=dict)
    allow_unknown_batch_soft_warning: bool = False
    top_k_per_rail: int = Field(default=5, ge=1, le=20)


class ItineraryRecommendRequest(HomeRecommendRequest):
    active_day: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


class RecommendedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str
    title: str
    vertical: Vertical
    score: float
    reason: str
    available_sessions: list[Session] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class RecommendationRails(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workshops: list[RecommendedItem] = Field(default_factory=list)
    events: list[RecommendedItem] = Field(default_factory=list)
    ioh_labs: list[RecommendedItem] = Field(default_factory=list)
    upsells: list[RecommendedItem] = Field(default_factory=list)


class HomeRecommendResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    strategy: str = "hybrid_v1"
    rails: RecommendationRails


class EventLogResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str = "queued"


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str = "ok"
    catalog_count: int = Field(ge=0)
    faiss_indexed: bool
    cf_loaded: bool
    cache_backend: str
    last_refresh_iso: str
