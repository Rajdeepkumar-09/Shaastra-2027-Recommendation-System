"""Unit tests for Phase 2.2 taxonomy, profile normalization & offline catalog enrichment."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.etl.enrich_catalog import (
    _fetch_syllabus_excerpt,
    _truncate_cleanly,
    enrich_heuristic,
    enrich_mock,
    fix_display_title,
    load_enriched_catalog,
    run_enrichment,
)
from src.etl.normalize_profile import (
    build_profile_query_text,
    normalize_branch,
    normalize_degree,
    normalize_user_profile,
    normalize_year_tier,
)
from src.etl.taxonomy import CanonicalBranch, DifficultyLevel, EnrichedCatalogEntry, YearTier
from src.models.retriever import build_item_text, strip_embedding_boilerplate
from src.schemas import CatalogItem, IOHMetadata, PassportMetadata, PassportType, Vertical


def test_taxonomy_schema_validation_and_dedup() -> None:
    entry = EnrichedCatalogEntry(
        item_id="ws-1",
        clean_title="AI Voice Agents",
        technical_summary="Hands-on workshop building conversational voice AI pipelines in Python.",
        skills_taught=["python", "Python", "asr", "llm prompting"],
        topics=["ai", "voice", "AI"],
        target_branches=[CanonicalBranch.CSE_AI, CanonicalBranch.CSE_AI, CanonicalBranch.ECE_EE],
        difficulty=DifficultyLevel.INTERMEDIATE,
        inferred_prerequisites=["basic python"],
        ideal_attendee="College students building voice AI applications.",
        enrichment_source="mock",
    )
    assert entry.skills_taught == ["python", "asr", "llm prompting"]
    assert entry.topics == ["ai", "voice"]
    assert entry.target_branches == [CanonicalBranch.CSE_AI, CanonicalBranch.ECE_EE]

    # Rejects too few skills (<3) or unknown branch
    with pytest.raises(ValidationError):
        EnrichedCatalogEntry(
            item_id="ws-bad",
            clean_title="Bad",
            technical_summary="Valid summary text long enough.",
            skills_taught=["only-one"],
            topics=["ai", "ml"],
            target_branches=[CanonicalBranch.CSE_AI],
            difficulty=DifficultyLevel.BEGINNER,
            ideal_attendee="Everyone here.",
            enrichment_source="mock",
        )
    with pytest.raises(ValidationError):
        EnrichedCatalogEntry(
            item_id="ws-bad2",
            clean_title="Bad",
            technical_summary="Valid summary text long enough.",
            skills_taught=["a", "b", "c"],
            topics=["ai", "ml"],
            target_branches=["NOT_A_BRANCH"],  # type: ignore[list-item]
            difficulty=DifficultyLevel.BEGINNER,
            ideal_attendee="Everyone here.",
            enrichment_source="mock",
        )


@pytest.mark.parametrize(
    ("spec", "course", "prof", "uclass", "expected_primary"),
    [
        ("CS", "B.Tech", "", "COLLEGE", "CSE_AI"),
        ("CSE", "B.Tech", "", "COLLEGE", "CSE_AI"),
        ("Comp. Sci.", "BE", "", "COLLEGE", "CSE_AI"),
        ("AIML", "BTech", "", "COLLEGE", "CSE_AI"),
        ("AI&DS", "B.Tech", "", "COLLEGE", "CSE_AI"),
        ("ECE", "B.E.", "", "COLLEGE", "ECE_EE"),
        ("EEE", "B.Tech", "", "COLLEGE", "ECE_EE"),
        ("EE", "B.Tech", "", "COLLEGE", "ECE_EE"),
        ("ME", "B.Tech", "", "COLLEGE", "MECH_AUTO"),
        ("Mech Engg", "B.Tech", "", "COLLEGE", "MECH_AUTO"),
        ("BT", "B.Tech", "", "COLLEGE", "BIOTECH_BIO"),
        ("ChE", "B.Tech", "", "COLLEGE", "CHEM_MAT"),
        ("AE", "B.Tech", "", "COLLEGE", "AERO"),
        ("CE", "B.Tech", "", "COLLEGE", "CIVIL_ENV"),
        ("NAOE", "B.Tech", "", "COLLEGE", "CIVIL_ENV"),
        ("", "", "Data Scientist", "PROFESSIONAL", "CSE_AI"),
        ("Science", "", "", "SCHOOL", "SCHOOL"),
        ("", "", "", "COLLEGE", "GENERAL"),
        (None, None, None, None, "GENERAL"),
    ],
)
def test_normalize_branch_mappings(
    spec: str | None,
    course: str | None,
    prof: str | None,
    uclass: str | None,
    expected_primary: str,
) -> None:
    primary, _secondary = normalize_branch(spec, course, prof, uclass)
    assert primary == expected_primary


def test_bioinformatics_multi_branch_degree_and_year_tier() -> None:
    primary, secondary = normalize_branch("Bioinformatics", "M.Tech", "", "COLLEGE")
    assert primary == "BIOTECH_BIO"
    assert "CSE_AI" in secondary

    assert normalize_degree("btech") == "B.Tech"
    assert normalize_degree("b.tech") == "B.Tech"
    assert normalize_degree("B.E.") == "B.Tech"
    assert normalize_degree("BE") == "B.Tech"
    assert normalize_degree("m.sc") == "M.Sc"
    assert normalize_degree("Ph.D.") == "PhD"
    assert normalize_degree("") == ""

    assert normalize_year_tier("2029", "B.Tech", "COLLEGE", "") == YearTier.UG_JUNIOR.value
    assert normalize_year_tier("2027", "B.Tech", "COLLEGE", "") == YearTier.UG_SENIOR.value
    assert normalize_year_tier("2028", "B.Tech", "COLLEGE", "") == YearTier.UG_SENIOR.value
    assert normalize_year_tier("2026", "B.Tech", "COLLEGE", "") == YearTier.PROFESSIONAL.value
    assert normalize_year_tier("2026", "M.Tech", "COLLEGE", "") == YearTier.PG_PHD.value
    assert normalize_year_tier("", "", "SCHOOL", "11") == YearTier.SCHOOL.value
    assert normalize_year_tier("", "B.Tech", "COLLEGE", "") == YearTier.UNKNOWN.value

    norm = normalize_user_profile(
        specialization="Biotechnology",
        course="btech",
        year_of_graduation="2029",
        user_class="COLLEGE",
        interests=["AI", "Healthcare"],
    )
    assert "B.Tech" in norm.query_text
    assert "BIOTECH_BIO" in norm.query_text
    assert "AI, Healthcare" in norm.query_text


def test_typo_fix_and_enrichment_heuristic_mock_and_checkpoint(tmp_path: Path) -> None:
    assert (
        fix_display_title("Mechanical Performance of Civil Engineering Materials (MPCEM)PCEM Lab")
        == "Mechanical Performance of Civil Engineering Materials (MPCEM) Lab"
    )

    cat_items = [
        CatalogItem(
            item_id="ws-ai",
            vertical=Vertical.WORKSHOP,
            title="AI Voice Agents",
            category="ARTIFICIAL INTELLIGENCE",
            description="Hands-on Python ASR and LLM prompting workshop. A Shaastra passport is MANDATORY.",
        ),
        CatalogItem(
            item_id="ev-robo",
            vertical=Vertical.EVENT,
            title="Robowars",
            category="DESIGN & BUILD",
            description="Flagship combat robotics competition.",
        ),
        CatalogItem(
            item_id="ioh-mpcem",
            vertical=Vertical.IOH,
            title="Mechanical Performance of Civil Engineering Materials (MPCEM)PCEM Lab",
            category="Civil Engineering",
            description="Concrete and structural material testing. How to reach: Ground floor.",
            ioh_metadata=IOHMetadata(department="Civil Engineering"),
        ),
        CatalogItem(
            item_id="passport-silver",
            vertical=Vertical.PASSPORT,
            title="Shaastra Silver Passport",
            category="PASSPORT",
            passport_metadata=PassportMetadata(passport_type=PassportType.SILVER, tier_rank=2),
        ),
    ]
    cat_path = tmp_path / "catalog.json"
    out_path = tmp_path / "catalog_enriched.json"
    cat_path.write_text(json.dumps([i.model_dump(mode="json") for i in cat_items]), encoding="utf-8")

    # Heuristic run skips Passport & fixes typo
    s1 = run_enrichment(catalog_path=cat_path, output_path=out_path, provider="heuristic")
    assert s1["total_targets"] == 3
    assert s1["enriched_total"] == 3
    assert s1["provider_counts"] == {"heuristic": 3}

    loaded = load_enriched_catalog(out_path)
    assert "passport-silver" not in loaded
    assert loaded["ioh-mpcem"].clean_title == "Mechanical Performance of Civil Engineering Materials (MPCEM) Lab"
    assert CanonicalBranch.CSE_AI in loaded["ws-ai"].target_branches

    # Second run without --force uses checkpoint cache
    s2 = run_enrichment(catalog_path=cat_path, output_path=out_path, provider="mock")
    assert s2["skipped_cached"] == 3
    assert s2["provider_counts"] == {"heuristic": 3}

    # --force overwrites with mock
    s3 = run_enrichment(catalog_path=cat_path, output_path=out_path, provider="mock", force=True)
    assert s3["skipped_cached"] == 0
    assert s3["provider_counts"] == {"mock": 3}

    # build_item_text preserves Part 1 text when enriched=None and enriches when provided
    fast_text = build_item_text(cat_items[0], enriched=None)
    max_text = build_item_text(cat_items[0], enriched=enrich_mock(cat_items[0]))
    assert "Branches:" not in fast_text
    assert "Branches:" in max_text
    assert "Skills:" in max_text
    assert "Difficulty:" in max_text
    assert enrich_heuristic(cat_items[1]).enrichment_source == "heuristic"


def test_audit_fixes_taxonomy_profile_heuristic_and_retry(tmp_path: Path) -> None:
    # 1. Pre-validation dedup & blank stripping fails min_length=3; lowercase enforced
    with pytest.raises(ValidationError):
        EnrichedCatalogEntry(
            item_id="ws-dup",
            clean_title="Dup Test",
            technical_summary="Valid summary text long enough.",
            skills_taught=["python", "Python", "  "],
            topics=["ai", "ml"],
            target_branches=[CanonicalBranch.CSE_AI],
            difficulty=DifficultyLevel.BEGINNER,
            ideal_attendee="College students.",
            enrichment_source="mock",
        )
    lowercased = EnrichedCatalogEntry(
        item_id="ws-lc",
        clean_title="Case Test",
        technical_summary="Valid summary text long enough.",
        skills_taught=["PID Control", "ROS2", "Sensor Fusion"],
        topics=["Robotics", "Control"],
        target_branches=[CanonicalBranch.MECH_AUTO],
        difficulty=DifficultyLevel.INTERMEDIATE,
        inferred_prerequisites=["Basic C++"],
        ideal_attendee="Engineering students.",
        enrichment_source="mock",
    )
    assert lowercased.skills_taught == ["pid control", "ros2", "sensor fusion"]
    assert lowercased.topics == ["robotics", "control"]
    assert lowercased.inferred_prerequisites == ["Basic C++"]

    # 2. school_class="NA" / "-" / "nil" do not trigger SCHOOL
    assert normalize_year_tier("2028", "B.Tech", "COLLEGE", "NA") == YearTier.UG_SENIOR.value
    assert normalize_year_tier("2028", "B.Tech", "COLLEGE", "-") == YearTier.UG_SENIOR.value
    assert normalize_year_tier("2028", "B.Tech", "COLLEGE", "nil") == YearTier.UG_SENIOR.value
    assert normalize_branch("", "B.Tech", "", "COLLEGE", "NA")[0] == "GENERAL"
    assert normalize_branch("", "", "", "COLLEGE", "11")[0] == "SCHOOL"

    # 3. PROFESSIONAL + M.Tech stays professional
    assert normalize_year_tier("2024", "M.Tech", "PROFESSIONAL", "") == YearTier.PROFESSIONAL.value

    # 4. Short 2-letter tokens do not fire on course="ME" or ordinary prose
    assert normalize_branch("", "ME", "", "COLLEGE")[0] == "GENERAL"
    assert normalize_branch("", "M.E.", "", "COLLEGE")[0] == "GENERAL"
    assert normalize_branch("ME", "B.Tech", "", "COLLEGE")[0] == "MECH_AUTO"
    assert normalize_branch("Engineering Design", "B.Tech", "", "COLLEGE")[0] == "MECH_AUTO"
    assert normalize_branch("ED", "Dual Degree", "", "COLLEGE")[0] == "MECH_AUTO"
    assert normalize_branch("Electronic Systems", "B.S.", "", "COLLEGE")[0] == "ECE_EE"
    assert normalize_branch("CSBS", "B.Tech", "", "COLLEGE")[0] == "CSE_AI"
    assert normalize_branch("ENTC", "B.E.", "", "COLLEGE")[0] == "ECE_EE"
    assert normalize_branch("MnC", "B.Tech", "", "COLLEGE")[0] == "MATH_STATS"
    assert normalize_branch("Energy Engineering", "B.Tech", "", "COLLEGE")[0] == "MECH_AUTO"

    # 5. Degree normalization handles dual degrees and avoids "To be decided" -> B.Tech
    assert normalize_degree("BS-MS") == "Dual Degree"
    assert normalize_degree("BTech/MTech") == "Dual Degree"
    assert normalize_degree("To be decided") == "To be decided"
    assert normalize_degree("BE in Mechanical") == "B.Tech"
    assert normalize_degree("B. E") == "B.Tech"
    assert normalize_degree("B E") == "B.Tech"
    assert normalize_degree("BS") == "B.Sc"
    assert normalize_degree("ME in CS") == "M.Tech"

    # 6. build_profile_query_text guards invalid branch in PROFESSIONAL branch
    q_prof = build_profile_query_text(
        primary_branch="UNKNOWN_BRANCH",
        year_tier=YearTier.PROFESSIONAL.value,
        profession="Engineer",
    )
    assert "UNKNOWN_BRANCH" in q_prof

    # 7. enrich_heuristic uses word-boundary matching & clean truncation
    bio_item = CatalogItem(
        item_id="ev-bio",
        vertical=Vertical.EVENT,
        title="Antibiotic Discovery Challenge",
        category="BIOGEN",
        description=(
            "Explore antibiotic resistance and biotechnologies in wet labs. "
            "Teams design microbial assays and analyze bacterial growth curves across multiple trials. "
            "This extended description exceeds three hundred and twenty characters so truncation must stop "
            "cleanly at a sentence or word boundary instead of splitting the final word halfway through."
        ),
    )
    bio_enriched = enrich_heuristic(bio_item)
    assert CanonicalBranch.ECE_EE not in bio_enriched.target_branches
    assert "iot" not in bio_enriched.skills_taught
    assert CanonicalBranch.BIOTECH_BIO in bio_enriched.target_branches
    assert not bio_enriched.technical_summary.endswith("hal")
    assert _truncate_cleanly("one two three four five", 12) == "one two"

    # KiCad / Tinkercad do not trigger CAD
    kicad_item = CatalogItem(
        item_id="ws-kicad",
        vertical=Vertical.WORKSHOP,
        title="Board Layout",
        category="ELECTRONICS & EMBEDDED ENGINEERING",
        description="Learn schematic capture using KiCad and Tinkercad simulations.",
    )
    kicad_enriched = enrich_heuristic(kicad_item)
    assert "cad" not in kicad_enriched.skills_taught

    # 8. strip_embedding_boilerplate collapses space before punctuation & build_item_text uses BRANCH_LABELS
    assert strip_embedding_boilerplate("Join Shaastra , today .") == "Join, today."
    enriched_text = build_item_text(bio_item, enriched=bio_enriched)
    assert "Biotechnology & Life Sciences (BIOTECH_BIO)" in enriched_text

    # 9. --retry-heuristic skips already-cached non-heuristic entries
    cat_items = [bio_item, kicad_item]
    cat_path = tmp_path / "cat.json"
    out_path = tmp_path / "enriched.json"
    cat_path.write_text(json.dumps([i.model_dump(mode="json") for i in cat_items]), encoding="utf-8")

    # Seed one gemini entry and one heuristic entry
    gemini_entry = enrich_mock(bio_item).model_copy(update={"enrichment_source": "gemini"})
    heur_entry = enrich_heuristic(kicad_item)
    out_path.write_text(
        json.dumps([gemini_entry.model_dump(mode="json"), heur_entry.model_dump(mode="json")]),
        encoding="utf-8",
    )

    summary = run_enrichment(
        catalog_path=cat_path,
        output_path=out_path,
        provider="mock",
        retry_heuristic=True,
    )
    assert summary["skipped_cached"] == 1
    assert summary["provider_counts"] == {"gemini": 1, "mock": 1}
    reloaded = load_enriched_catalog(out_path)
    assert reloaded["ev-bio"].enrichment_source == "gemini"
    assert reloaded["ws-kicad"].enrichment_source == "mock"

    # 10. _fetch_syllabus_excerpt discards filename stubs early
    assert _fetch_syllabus_excerpt("Voice_Agents_Workshop_Plan.docx") == ""

