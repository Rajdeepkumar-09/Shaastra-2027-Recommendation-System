"""Deterministic user profile normalization matching `src/etl/taxonomy.py`.

Callable both offline (aggregate User.csv stats / Phase 2.4 priors) and online
inside FastAPI requests. Never prints or transmits raw user data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.config import FESTIVAL_YEAR
from src.etl.taxonomy import BRANCH_LABELS, CanonicalBranch, YearTier

# Long / unambiguous keyword patterns (checked against specialization, course, and profession)
_BRANCH_PATTERNS: list[tuple[re.Pattern[str], CanonicalBranch]] = [
    (
        re.compile(r"\b(?:bioinformatics|computational\s+bio(?:logy)?)\b"),
        CanonicalBranch.BIOTECH_BIO,
    ),
    (
        re.compile(
            r"\b(?:biotech(?:nology)?|biomedical|bioeng(?:ineering)?|life\s*sciences?|"
            r"biology|biosciences?|microbiology|biochem(?:istry)?|genetics|"
            r"neuroscience|immunology|pharma(?:cy)?|bt|bme|biological)\b"
        ),
        CanonicalBranch.BIOTECH_BIO,
    ),
    (
        re.compile(
            r"\b(?:computer\s*science|comp\.?\s*sci\.?|cse|cs\s*&\s*e|csbs|aids|csd|csm|ise|"
            r"information\s+science|ict|computational\s+eng(?:ineering)?|"
            r"ai\s*&\s*ds|ai\s*&\s*ml|aiml|ai/ml|ai\s+ml|artificial\s+intelligence|"
            r"machine\s+learning|deep\s+learning|data\s*science|data\s+scien(?:tist|ce)|"
            r"data\s+analytics|data\s+engineer|software\s+engineer|developer|programmer|"
            r"information\s*tech(?:nology)?|software|cyber\s*security|computing|"
            r"computer\s*applications?|bca|mca|ai|ml)\b"
        ),
        CanonicalBranch.CSE_AI,
    ),
    (
        re.compile(
            r"\b(?:electronics?|electrical|ece|eee|ee|e\s*&\s*i|eie|eni|etc|entc|"
            r"e\s*&\s*tc|ice|vlsi|embedded|instrumentation|telecom(?:munication)?|"
            r"communication\s+eng|microelectronics|signal\s+processing|"
            r"power\s+electronics|mechatronics\s+and\s+electronics)\b"
        ),
        CanonicalBranch.ECE_EE,
    ),
    (
        re.compile(
            r"\b(?:aerospace|aeronautical|avionics|aero|space\s+eng|rocketry|uav)\b"
        ),
        CanonicalBranch.AERO,
    ),
    (
        re.compile(
            r"\b(?:mechanical|mech|automobile|automotive|mechatronics|"
            r"manufacturing|production|industrial|robotics|cad|thermal|"
            r"engineering\s+design|design\s+eng(?:ineering)?|energy\s+eng(?:ineering)?)\b"
        ),
        CanonicalBranch.MECH_AUTO,
    ),
    (
        re.compile(
            r"\b(?:chemical|chem|che|metallurg(?:y|ical)|materials?\s*science|"
            r"mme|polymer|ceramic|nanotech(?:nology)?|chemistry|corrosion)\b"
        ),
        CanonicalBranch.CHEM_MAT,
    ),
    (
        re.compile(
            r"\b(?:civil|ocean|naoe|naval|marine|environmental|env|"
            r"architecture|b\.?arch|structural|geotech|transportation)\b"
        ),
        CanonicalBranch.CIVIL_ENV,
    ),
    (
        re.compile(
            r"\b(?:quantum|physics|engineering\s+physics|astrophysics|"
            r"astronomy|optics|photonics|phy)\b"
        ),
        CanonicalBranch.PHYSICS_QUANTUM,
    ),
    (
        re.compile(
            r"\b(?:mathematics|maths?|statistics|stats|quantitative\s+finance|"
            r"applied\s+math|computational\s+math|m\.?sc\s*math|actuarial|mnc)\b"
        ),
        CanonicalBranch.MATH_STATS,
    ),
    (
        re.compile(
            r"\b(?:finance|fin|marketing|economics|econ|mba|bba|b\.?com|m\.?com|"
            r"business|management|mgmt|commerce|entrepreneurship|accounting|"
            r"consulting|product\s+management|strategy|operations|hr)\b"
        ),
        CanonicalBranch.MGMT_FIN,
    ),
    (
        re.compile(
            r"\b(?:humanities|psychology|cognitive|sociology|english|literature|"
            r"law|arts|history|philosophy|media|visual\s+design|product\s+design|"
            r"industrial\s+design|ui/ux|ux|b\.?des|m\.?des|design)\b"
        ),
        CanonicalBranch.HUMANITIES_DESIGN,
    ),
]

# Short 2-letter tokens matched ONLY against `specialization` (avoids course="ME" or prose misfires)
_SHORT_SPEC_PATTERNS: list[tuple[re.Pattern[str], CanonicalBranch]] = [
    (re.compile(r"\b(?:cs|it|ds)\b"), CanonicalBranch.CSE_AI),
    (re.compile(r"\b(?:ec)\b"), CanonicalBranch.ECE_EE),
    (re.compile(r"\b(?:me|ed)\b"), CanonicalBranch.MECH_AUTO),
    (re.compile(r"\b(?:ae)\b"), CanonicalBranch.AERO),
    (re.compile(r"\b(?:ce)\b"), CanonicalBranch.CIVIL_ENV),
    (re.compile(r"\b(?:ep)\b"), CanonicalBranch.PHYSICS_QUANTUM),
]

_DEGREE_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:ph[-.\s]*d|doctorate|doctoral)\b", re.I), "PhD"),
    (
        re.compile(
            r"\b(?:dual\s*degree|b[-.\s]*tech[-+/\s]+m[-.\s]*tech|b\.?s\.?[-+/\s]+m\.?s\.?)\b",
            re.I,
        ),
        "Dual Degree",
    ),
    (
        re.compile(
            r"(?:\b(?:m[-.\s]*tech|mtech|master\s+of\s+technology)\b|"
            r"^(?:m\.e\.?|m\s+e)(?:\s+|$)|"
            r"^(?:m\.?\s*e\.?)(?:\s+(?:in|of|cs|cse|ece|eee|ee|me|ce|ae|it|ai|ds|bt|che|civil|mech|computer|electrical|electronics|aerospace|chemical|biotech|information)\b|\s*[/(-]|$))",
            re.I,
        ),
        "M.Tech",
    ),
    (re.compile(r"\b(?:m[-.\s]*s\.?|ms\s+by\s+research)\b", re.I), "MS"),
    (re.compile(r"\b(?:m[-.\s]*sc|msc|master\s+of\s+science)\b", re.I), "M.Sc"),
    (re.compile(r"\b(?:mba|pgdm|master\s+of\s+business)\b", re.I), "MBA"),
    (re.compile(r"\b(?:mca|master\s+of\s+computer)\b", re.I), "MCA"),
    (re.compile(r"\b(?:m[-.\s]*des|mdes)\b", re.I), "M.Des"),
    (
        re.compile(
            r"(?:\b(?:m\.a\.?|master\s+of\s+arts)\b|"
            r"^(?:m\.?\s*a\.?)(?:\s+(?:in|of)\b|\s*[/(-]|$))",
            re.I,
        ),
        "M.A.",
    ),
    (re.compile(r"\b(?:m[-.\s]*com|mcom)\b", re.I), "M.Com"),
    (
        re.compile(
            r"(?:\b(?:b[-.\s]*tech|btech|bachelor\s+of\s+technology|bachelor\s+of\s+engineering)\b|"
            r"^(?:b\.e\.?|b\s+e)(?:\s+|$)|"
            r"^(?:b\.?\s*e\.?)(?:\s+(?:in|of|cs|cse|ece|eee|ee|me|ce|ae|it|ai|ds|bt|che|civil|mech|computer|electrical|electronics|aerospace|chemical|biotech|information)\b|\s*[/(-]|$))",
            re.I,
        ),
        "B.Tech",
    ),
    (
        re.compile(
            r"(?:\b(?:b[-.\s]*sc|bsc|bachelor\s+of\s+science)\b|"
            r"^(?:b\.s\.?|b\s+s)(?:\s+|$)|"
            r"^(?:b\.?\s*s\.?)(?:\s+(?:in|of|data|computer|electronic|electronics|physics|math|mathematics|bio|biology|chemistry|ai|cs|ds)\b|\s*[/(-]|$))",
            re.I,
        ),
        "B.Sc",
    ),
    (re.compile(r"\b(?:bca|bachelor\s+of\s+computer)\b", re.I), "BCA"),
    (re.compile(r"\b(?:bba|bbm|bachelor\s+of\s+business)\b", re.I), "BBA"),
    (re.compile(r"\b(?:b[-.\s]*com|bcom)\b", re.I), "B.Com"),
    (re.compile(r"\b(?:b[-.\s]*des|bdes)\b", re.I), "B.Des"),
    (re.compile(r"\b(?:b[-.\s]*arch|barch)\b", re.I), "B.Arch"),
    (
        re.compile(
            r"(?:\b(?:b\.a\.?|bachelor\s+of\s+arts)\b|"
            r"^(?:b\.?\s*a\.?)(?:\s+(?:in|of)\b|\s*[/(-]|$))",
            re.I,
        ),
        "B.A.",
    ),
    (re.compile(r"\b(?:diploma)\b", re.I), "Diploma"),
]

_PG_DEGREES: frozenset[str] = frozenset(
    {"PhD", "M.Tech", "MS", "M.Sc", "MBA", "MCA", "M.Des", "M.A.", "M.Com"}
)


def _clean_text(val: str | None) -> str:
    if not val:
        return ""
    s = str(val).strip()
    if s.lower() in {"nan", "null", "none", "na", "n/a", "-", "nil", "0"}:
        return ""
    return re.sub(r"[_/,;|]+", " ", s.lower()).strip()


def normalize_degree(course: str | None) -> str:
    """Normalize messy degree strings (`btech`, `B.E.`, `BE`, `m.sc`) into canonical labels."""
    raw = str(course or "").strip()
    if not raw or raw.lower() in {"nan", "null", "none", "na", "n/a", "-", "nil", "0"}:
        return ""
    for pattern, canonical in _DEGREE_RULES:
        if pattern.search(raw):
            return canonical
    return raw


def normalize_branch(
    specialization: str | None = None,
    course: str | None = None,
    profession: str | None = None,
    user_class: str | None = None,
    school_class: str | None = None,
) -> tuple[str, list[str]]:
    """Map raw profile fields to `(primary_branch, secondary_branches)` using canonical values."""
    uclass = str(user_class or "").strip().upper()
    if uclass == "SCHOOL" or bool(_clean_text(school_class)):
        return CanonicalBranch.SCHOOL.value, []

    spec_clean = _clean_text(specialization)
    course_clean = _clean_text(course)
    prof_clean = _clean_text(profession)

    # Search specialization first (highest signal), then course, then profession
    ordered_fields = [
        (True, spec_clean),
        (False, course_clean),
        (False, prof_clean),
    ]
    matched: list[CanonicalBranch] = []

    for is_spec, text in ordered_fields:
        if not text:
            continue
        # Special cross-disciplinary mappings
        if "bioinformatics" in text or "computational bio" in text:
            for b in (CanonicalBranch.BIOTECH_BIO, CanonicalBranch.CSE_AI):
                if b not in matched:
                    matched.append(b)
        if "quantitative finance" in text or "quant finance" in text:
            for b in (CanonicalBranch.MATH_STATS, CanonicalBranch.MGMT_FIN):
                if b not in matched:
                    matched.append(b)
        if "ai" in text.split() and ("health" in text or "bio" in text):
            for b in (CanonicalBranch.BIOTECH_BIO, CanonicalBranch.CSE_AI):
                if b not in matched:
                    matched.append(b)
        if "robotics" in text and "mechatronics" not in text:
            for b in (CanonicalBranch.MECH_AUTO, CanonicalBranch.ECE_EE):
                if b not in matched:
                    matched.append(b)

        for pattern, branch in _BRANCH_PATTERNS:
            if pattern.search(text) and branch not in matched:
                matched.append(branch)

        if is_spec:
            for pattern, branch in _SHORT_SPEC_PATTERNS:
                if pattern.search(text) and branch not in matched:
                    matched.append(branch)

    if not matched:
        return CanonicalBranch.GENERAL.value, []

    primary = matched[0].value
    secondary = [b.value for b in matched[1:]]
    return primary, secondary


def normalize_year_tier(
    year_of_graduation: str | int | None = None,
    course: str | None = None,
    user_class: str | None = None,
    school_class: str | None = None,
    *,
    festival_year: int = FESTIVAL_YEAR,
) -> str:
    """Derive canonical `YearTier` string from User.csv academic fields."""
    uclass = str(user_class or "").strip().upper()
    sclass = _clean_text(school_class)

    if uclass == "SCHOOL" or bool(sclass):
        return YearTier.SCHOOL.value

    if uclass == "PROFESSIONAL":
        return YearTier.PROFESSIONAL.value

    deg = normalize_degree(course)
    if deg in _PG_DEGREES:
        return YearTier.PG_PHD.value

    yog: int | None = None
    if year_of_graduation is not None:
        raw_y = str(year_of_graduation).strip()
        m = re.search(r"\b(20\d{2})\b", raw_y)
        if m:
            yog = int(m.group(1))

    if yog is not None:
        if yog >= festival_year + 2:  # >= 2029 (1st/2nd year UG)
            return YearTier.UG_JUNIOR.value
        if yog in {festival_year, festival_year + 1}:  # 2027, 2028 (3rd/4th year UG)
            return YearTier.UG_SENIOR.value
        if yog <= festival_year - 1:  # <= 2026 and not PG
            return YearTier.PROFESSIONAL.value

    return YearTier.UNKNOWN.value


@dataclass
class NormalizedProfile:
    primary_branch: str
    secondary_branches: list[str]
    degree: str
    year_tier: str
    query_text: str


def normalize_user_profile(
    *,
    specialization: str | None = None,
    course: str | None = None,
    profession: str | None = None,
    user_class: str | None = None,
    year_of_graduation: str | int | None = None,
    school_class: str | None = None,
    interests: list[str] | None = None,
) -> NormalizedProfile:
    primary_branch, secondary_branches = normalize_branch(
        specialization=specialization,
        course=course,
        profession=profession,
        user_class=user_class,
        school_class=school_class,
    )
    degree = normalize_degree(course)
    year_tier = normalize_year_tier(
        year_of_graduation=year_of_graduation,
        course=course,
        user_class=user_class,
        school_class=school_class,
    )
    query_text = build_profile_query_text(
        primary_branch=primary_branch,
        secondary_branches=secondary_branches,
        degree=degree,
        year_tier=year_tier,
        specialization=specialization,
        profession=profession,
        school_class=school_class,
        interests=interests,
    )
    return NormalizedProfile(
        primary_branch=primary_branch,
        secondary_branches=secondary_branches,
        degree=degree,
        year_tier=year_tier,
        query_text=query_text,
    )


def build_profile_query_text(
    *,
    primary_branch: str,
    secondary_branches: list[str] | None = None,
    degree: str = "",
    year_tier: str = YearTier.UNKNOWN.value,
    specialization: str | None = None,
    profession: str | None = None,
    school_class: str | None = None,
    interests: list[str] | None = None,
) -> str:
    """Build clean natural-language query summary for dense embedders & cross-encoders."""
    tier_prefix = {
        YearTier.SCHOOL.value: "School student",
        YearTier.UG_JUNIOR.value: "1st/2nd year undergraduate",
        YearTier.UG_SENIOR.value: "3rd/4th year undergraduate",
        YearTier.PG_PHD.value: "Postgraduate / PhD student",
        YearTier.PROFESSIONAL.value: "Working professional",
    }.get(year_tier, "Student")

    branch_enum = (
        CanonicalBranch(primary_branch)
        if primary_branch in CanonicalBranch._value2member_map_
        else CanonicalBranch.GENERAL
    )

    parts: list[str] = []
    if year_tier == YearTier.SCHOOL.value:
        sc = f" (Class {school_class.strip()})" if school_class and _clean_text(school_class) else ""
        parts.append(f"School student{sc}.")
    elif year_tier == YearTier.PROFESSIONAL.value and profession and profession.strip():
        label = BRANCH_LABELS.get(branch_enum, primary_branch)
        parts.append(f"Working professional ({profession.strip()}) in {label} ({primary_branch}).")
    else:
        deg_str = f" {degree}" if degree else ""
        spec_clean = (specialization or "").strip()
        branch_label = spec_clean or BRANCH_LABELS.get(branch_enum, primary_branch)
        sec = f", also {', '.join(secondary_branches)}" if secondary_branches else ""
        parts.append(f"{tier_prefix}{deg_str} in {branch_label} ({primary_branch}{sec}).")

    clean_ints = [i.strip() for i in (interests or []) if i and i.strip()]
    if clean_ints:
        parts.append(f"Interests: {', '.join(clean_ints)}.")

    return " ".join(parts)
