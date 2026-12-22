"""Canonical Phase 2.2 taxonomy shared by enriched catalog items and normalized user profiles."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CanonicalBranch(str, Enum):
    CSE_AI = "CSE_AI"
    ECE_EE = "ECE_EE"
    MECH_AUTO = "MECH_AUTO"
    AERO = "AERO"
    BIOTECH_BIO = "BIOTECH_BIO"
    CHEM_MAT = "CHEM_MAT"
    CIVIL_ENV = "CIVIL_ENV"
    PHYSICS_QUANTUM = "PHYSICS_QUANTUM"
    MATH_STATS = "MATH_STATS"
    MGMT_FIN = "MGMT_FIN"
    HUMANITIES_DESIGN = "HUMANITIES_DESIGN"
    SCHOOL = "SCHOOL"
    GENERAL = "GENERAL"


BRANCH_LABELS: dict[CanonicalBranch, str] = {
    CanonicalBranch.CSE_AI: "Computer Science & AI",
    CanonicalBranch.ECE_EE: "Electronics & Electrical",
    CanonicalBranch.MECH_AUTO: "Mechanical & Automotive",
    CanonicalBranch.AERO: "Aerospace",
    CanonicalBranch.BIOTECH_BIO: "Biotechnology & Life Sciences",
    CanonicalBranch.CHEM_MAT: "Chemical & Materials",
    CanonicalBranch.CIVIL_ENV: "Civil & Environmental",
    CanonicalBranch.PHYSICS_QUANTUM: "Physics & Quantum",
    CanonicalBranch.MATH_STATS: "Mathematics & Statistics",
    CanonicalBranch.MGMT_FIN: "Management & Finance",
    CanonicalBranch.HUMANITIES_DESIGN: "Humanities & Design",
    CanonicalBranch.SCHOOL: "School (K-12)",
    CanonicalBranch.GENERAL: "Multidisciplinary",
}


class YearTier(str, Enum):
    SCHOOL = "school"
    UG_JUNIOR = "ug_junior"
    UG_SENIOR = "ug_senior"
    PG_PHD = "pg_phd"
    PROFESSIONAL = "professional"
    UNKNOWN = "unknown"


class DifficultyLevel(str, Enum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


EnrichmentSource = Literal["gemini", "openai", "ollama", "heuristic", "mock"]


def _dedup_strings(vals: Any, *, lowercase: bool) -> Any:
    if not isinstance(vals, list):
        return vals
    seen: set[str] = set()
    cleaned: list[str] = []
    for v in vals:
        s = str(v).strip()
        if not s:
            continue
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(key if lowercase else s)
    return cleaned


class EnrichedCatalogEntry(BaseModel):
    """Strict Pydantic v2 schema for `data/processed/catalog_enriched.json`."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    clean_title: str = Field(min_length=1)
    technical_summary: str = Field(min_length=10)
    skills_taught: list[str] = Field(min_length=3, max_length=8)
    topics: list[str] = Field(min_length=2, max_length=6)
    target_branches: list[CanonicalBranch] = Field(min_length=1)
    difficulty: DifficultyLevel
    inferred_prerequisites: list[str] = Field(default_factory=list)
    ideal_attendee: str = Field(min_length=5)
    syllabus_excerpt: str = ""
    enrichment_source: EnrichmentSource

    @field_validator("skills_taught", "topics", mode="before")
    @classmethod
    def clean_lowercase_list(cls, vals: Any) -> Any:
        return _dedup_strings(vals, lowercase=True)

    @field_validator("inferred_prerequisites", mode="before")
    @classmethod
    def clean_prereq_list(cls, vals: Any) -> Any:
        return _dedup_strings(vals, lowercase=False)

    @field_validator("target_branches", mode="before")
    @classmethod
    def dedup_branches(cls, vals: Any) -> Any:
        if not isinstance(vals, list):
            return vals
        seen: set[str] = set()
        out: list[Any] = []
        for b in vals:
            key = b.value if isinstance(b, CanonicalBranch) else str(b).strip().upper()
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(b)
        return out
