"""Application configuration loaded via pydantic-settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

IST = ZoneInfo("Asia/Kolkata")
FESTIVAL_YEAR = 2027
FESTIVAL_DATES: tuple[str, ...] = (
    "2027-01-02",
    "2027-01-03",
    "2027-01-04",
    "2027-01-05",
    "2027-01-06",
)
IOH_DATES: tuple[str, ...] = (
    "2027-01-02",
    "2027-01-03",
    "2027-01-04",
)

# Deterministic business-rule weights (see deterministic_business_rules.md)
SIGNAL_WEIGHTS: dict[str, float] = {
    "purchase": 10.0,
    "register": 10.0,
    "add_to_cart": 5.0,
    "bookmark": 3.0,
    "page_view": 1.0,
}

CROWD_MULTIPLIERS: dict[str, float] = {
    "low": 1.10,
    "moderate": 1.00,
    "high": 0.80,
    "very_high": 0.50,
}

# Phase-3 scoring, routing & diversity parameters
MMR_LAMBDA: float = 0.75
MAX_SAME_CATEGORY_PER_RAIL: int = 2
PROXIMITY_SAME_ZONE_BOOST: float = 1.20
PROXIMITY_NEARBY_METERS: float = 400.0
PROXIMITY_GAP_MINUTES: float = 90.0
PROXIMITY_OFF_CAMPUS_PENALTY: float = 0.70
ACCESSIBILITY_BOOST: float = 1.25
IOH_SLOT_BOOST: float = 1.20
RECENCY_DECAY_LAMBDA_DAYS: float = 0.05
RECENCY_DECAY_LAMBDA_HOURS: float = 0.05
CONFIRMED_DECAY_FLOOR: float = 0.25

# IOHReg selectedSlot half-day IST windows (overlap matching, not strict containment)
IOH_SLOT_WINDOWS: dict[str, tuple[str, str, str]] = {
    "2jan_forenoon": ("2027-01-02", "09:00", "13:00"),
    "2jan_afternoon": ("2027-01-02", "13:00", "17:30"),
    "3jan_forenoon": ("2027-01-03", "09:00", "13:00"),
    "3jan_afternoon": ("2027-01-03", "13:00", "17:30"),
    "4jan_forenoon": ("2027-01-04", "09:00", "13:00"),
    "4jan_afternoon": ("2027-01-04", "13:00", "17:30"),
}

PASSPORT_TIERS: dict[str, dict[str, object]] = {
    "STANDARD": {
        "item_id": "passport-standard",
        "title": "Shaastra Standard Passport",
        "price_inr": 549,
        "tier_rank": 1,
        "perks": ["Base fest entry", "Mandatory for paid workshops"],
        "description": "Base fest entry to Shaastra 2027 and mandatory pass for paid workshops.",
    },
    "SILVER": {
        "item_id": "passport-silver",
        "title": "Shaastra Silver Passport",
        "price_inr": 599,
        "tier_rank": 2,
        "perks": ["Base fest entry", "Mandatory for paid workshops", "Envisage", "Robowars"],
        "description": "Includes Standard perks plus flagship tech shows Envisage and Robowars.",
    },
    "GOLD": {
        "item_id": "passport-gold",
        "title": "Shaastra Gold Passport",
        "price_inr": 799,
        "tier_rank": 3,
        "perks": [
            "Base fest entry",
            "Envisage",
            "Robowars",
            "Comedy Night",
            "Spotlight Lectures",
            "Non-cloth merch",
        ],
        "description": "Includes Silver perks plus Comedy Night, Spotlight Lectures, and non-cloth merch.",
    },
    "PLATINUM": {
        "item_id": "passport-platinum",
        "title": "Shaastra Platinum Passport",
        "price_inr": 899,
        "tier_rank": 4,
        "perks": [
            "Base fest entry",
            "Envisage",
            "Robowars",
            "Comedy Night",
            "Spotlight Lectures",
            "1 Clothing Merchandise item",
        ],
        "description": "Full access including Gold show/lecture perks plus 1 Clothing Merchandise item.",
    },
}

COMBO_MEDIAN_PRICES_INR: dict[str, int] = {
    "SINGLE": 666,
    "2_WORKSHOPS": 1331,
    "3_WORKSHOPS": 1996,
}

# Optional per-eventID overrides for session_mode ("all_required" | "choose_one")
# Overrides the default heuristic (same-day 2-session workshops -> "choose_one").
SESSION_MODE_OVERRIDES: dict[str, str] = {}

# Deterministic prerequisite chains (item_id -> required prerequisite item_ids)
PREREQUISITE_MAP: dict[str, list[str]] = {
    "d2e3454b-d93e-426d-a360-bd639b885f5b": ["832a7733-4747-4dd1-b473-e4d1687f2b4c"],  # PCB DESIGN -2 -> PCB DESIGN - 1
}


def resolve_device(requested: str | None = None) -> str:
    """Return a safe PyTorch device string; 'auto' picks 'cuda' if available else 'cpu'."""
    target = (requested if requested is not None else settings.device).strip().lower()
    if target == "auto" or target.startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda" if target == "auto" else target
        except ImportError:
            pass
        return "cpu"
    return target or "cpu"


class Settings(BaseSettings):
    """Runtime settings populated from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    cache_backend: Literal["memory", "redis"] = Field(
        default="memory", validation_alias="CACHE_BACKEND"
    )
    accuracy_profile: Literal["fast", "max"] = Field(
        default="max", validation_alias="ACCURACY_PROFILE"
    )
    max_use_cross_encoder: bool = Field(
        default=True, validation_alias="MAX_USE_CROSS_ENCODER"
    )
    redis_url: str = Field(
        default="redis://localhost:6379/0", validation_alias="REDIS_URL"
    )
    device: str = Field(default="cuda", validation_alias="DEVICE")
    anonymize_salt: str = Field(
        default="change-me-locally", validation_alias="ANONYMIZE_SALT"
    )
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5", validation_alias="EMBEDDING_MODEL"
    )
    catalog_path: Path = Field(
        default=Path("data/processed/unified_catalog.json"),
        validation_alias="CATALOG_PATH",
    )
    interactions_path: Path = Field(
        default=Path("data/processed/interactions.parquet"),
        validation_alias="INTERACTIONS_PATH",
    )
    campus_zones_path: Path = Field(
        default=Path("data/campus_zones.json"),
        validation_alias="CAMPUS_ZONES_PATH",
    )
    artifacts_dir: Path = Field(
        default=Path("data/artifacts"),
        validation_alias="ARTIFACTS_DIR",
    )
    retrieval_timeout_ms: int = Field(
        default=150,
        ge=10,
        validation_alias="RETRIEVAL_TIMEOUT_MS",
    )
    max_concurrent_compute: int = Field(
        default=8,
        ge=1,
        validation_alias="MAX_CONCURRENT_COMPUTE",
    )
    ab_test_enabled: bool = Field(
        default=False,
        validation_alias="AB_TEST_ENABLED",
    )
    ab_test_salt: str = Field(
        default="shaastra27-ab",
        validation_alias="AB_TEST_SALT",
    )
    telemetry_log_path: Path | None = Field(
        default=None,
        validation_alias="TELEMETRY_LOG_PATH",
    )
    cors_origins: str = Field(
        default="",
        validation_alias="CORS_ORIGINS",
    )
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")


settings = Settings()
