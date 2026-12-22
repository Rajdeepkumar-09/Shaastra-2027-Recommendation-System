"""Offline catalog enrichment for the 88 non-passport items (Phase 2.2).

SECURITY INVARIANT:
  ONLY reads public non-PII catalog fields (`data/processed/unified_catalog.json`
  and optional `contentDocumentUrl` from `MasterEvents.csv`). NEVER reads, logs,
  or transmits `User.csv` or any user/order table to an external API.

Supports `--provider gemini|openai|ollama|heuristic|mock` with strict Pydantic v2
validation, atomic per-item checkpointing, `--retry-heuristic`, reused Gemini
client, rate-limit backoff, optional `--fetch-syllabus`, and non-destructive
title typo fixes (e.g., `(MPCEM)PCEM Lab`).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from src.config import settings
from src.etl.taxonomy import CanonicalBranch, DifficultyLevel, EnrichedCatalogEntry
from src.models.build_index import load_catalog
from src.models.retriever import strip_embedding_boilerplate
from src.schemas.catalog import CatalogItem
from src.schemas.common import Vertical

DEFAULT_OUTPUT_PATH = Path("data/processed/catalog_enriched.json")
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"

# Non-destructive display typo corrections for enriched `clean_title`
TITLE_TYPO_FIXES: dict[str, str] = {
    "Mechanical Performance of Civil Engineering Materials (MPCEM)PCEM Lab": (
        "Mechanical Performance of Civil Engineering Materials (MPCEM) Lab"
    ),
}

_FILENAME_STUB_RE = re.compile(r"\.(?:docx?|pdf|pptx?)$", re.IGNORECASE)


class _LLMEnrichmentPayload(BaseModel):
    """Structured JSON schema requested from Gemini/OpenAI/Ollama."""

    clean_title: str = Field(min_length=1)
    technical_summary: str = Field(min_length=10)
    skills_taught: list[str] = Field(min_length=3, max_length=8)
    topics: list[str] = Field(min_length=2, max_length=6)
    target_branches: list[CanonicalBranch] = Field(min_length=1)
    difficulty: DifficultyLevel
    inferred_prerequisites: list[str] = Field(default_factory=list)
    ideal_attendee: str = Field(min_length=5)


def fix_display_title(raw_title: str) -> str:
    """Collapse whitespace and apply known typo fixes (e.g. `(MPCEM)PCEM Lab`)."""
    cleaned = re.sub(r"\s+", " ", raw_title.strip())
    if cleaned in TITLE_TYPO_FIXES:
        return TITLE_TYPO_FIXES[cleaned]
    cleaned = cleaned.replace("(MPCEM)PCEM Lab", "(MPCEM) Lab")
    return cleaned


def _truncate_cleanly(text: str, max_chars: int = 320) -> str:
    """Truncate on a sentence or word boundary (never mid-word)."""
    s = text.strip()
    if len(s) <= max_chars:
        return s
    window = s[:max_chars]
    # Prefer ending cleanly at the last sentence boundary inside the window
    sent_matches = list(re.finditer(r"[.!?](?:\s|$)", window))
    if sent_matches and sent_matches[-1].end() >= max_chars // 2:
        return window[: sent_matches[-1].end()].strip()
    # Otherwise cut at the last word boundary
    last_space = window.rfind(" ")
    if last_space > 0:
        return window[:last_space].rstrip(" ,;:-")
    return window.rstrip()


def _fetch_syllabus_excerpt(
    url: str, *, timeout_s: float = 5.0, max_bytes: int = 5 * 1024 * 1024
) -> str:
    """Safely fetch plain text excerpt (<= 2,000 chars) from a public syllabus URL."""
    if not url or not url.startswith(("http://", "https://")):
        return ""
    if "drive.google.com" in url or "docs.google.com" in url:
        return ""  # Skip links that typically require auth or return HTML viewer wrappers
    try:
        with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
            with client.stream("GET", url) as resp:
                if resp.status_code != 200:
                    return ""
                ctype = resp.headers.get("content-type", "").lower()
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        return ""
                    chunks.append(chunk)
                data = b"".join(chunks)
    except Exception:
        return ""

    if "text/html" in ctype or "text/plain" in ctype:
        text = data.decode("utf-8", errors="ignore")
        text = re.sub(r"<script.*?</script>", " ", text, flags=re.I | re.S)
        text = re.sub(r"<style.*?</style>", " ", text, flags=re.I | re.S)
        text = re.sub(r"<[^>]+>", " ", text)
        text = html.unescape(text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 80 or _FILENAME_STUB_RE.search(text):
            return ""
        return text[:2000]
    return ""


def _load_syllabus_url_map(master_events_path: Path) -> dict[str, str]:
    if not master_events_path.exists():
        return {}
    df = pd.read_csv(master_events_path, dtype=str, keep_default_na=False)
    if "eventID" not in df.columns or "contentDocumentUrl" not in df.columns:
        return {}
    out: dict[str, str] = {}
    for eid, url in zip(df["eventID"].astype(str), df["contentDocumentUrl"].astype(str)):
        eid_c = eid.strip()
        url_c = url.strip()
        if eid_c and url_c:
            out[eid_c] = url_c
    return out


def _compile_terms(terms: tuple[str, ...]) -> list[re.Pattern[str]]:
    return [re.compile(rf"\b{re.escape(t)}\b", re.IGNORECASE) for t in terms]


_HEURISTIC_BRANCH_RULES: list[tuple[list[re.Pattern[str]], CanonicalBranch]] = [
    (
        _compile_terms((
            "voice", "llm", "genai", "generative ai", "deep learning", "agentic",
            "machine learning", "neural", "ai", "data science", "computer vision",
            "cyber", "cybersecurity", "hack", "hackathon", "ctf", "cloud",
            "full stack", "web", "coding", "programming", "game dev", "algorithm", "software",
        )),
        CanonicalBranch.CSE_AI,
    ),
    (
        _compile_terms((
            "iot", "arduino", "raspberry", "pcb", "embedded", "verilog", "circuit",
            "analog", "signal", "electronic", "electronics", "electrical",
            "cardiovascular", "motors and controls", "ev", "kicad", "tinkercad",
        )),
        CanonicalBranch.ECE_EE,
    ),
    (
        _compile_terms((
            "bio", "biotech", "biotechnology", "biotechnologies", "antibiotic",
            "microbial", "immuno", "molequest", "petri", "cell", "health care",
            "healthcare", "mri", "glioma", "brain", "eeg", "rehabilitation", "biomimicry",
        )),
        CanonicalBranch.BIOTECH_BIO,
    ),
    (
        _compile_terms((
            "cad", "cfd", "fluid", "mechanical", "thermodynamics", "combustion",
            "tdcec", "manufacturing", "3d print", "3d printing", "automotive",
            "nitro", "robo", "robotics", "mechatron", "mechatronics",
            "optomechatron", "optomechatronics",
        )),
        CanonicalBranch.MECH_AUTO,
    ),
    (
        _compile_terms((
            "aero", "aerospace", "drone", "drones", "uav", "rocket", "rocketry",
            "flight", "glideator", "boeing", "aerial", "wave basin", "ocean",
        )),
        CanonicalBranch.AERO,
    ),
    (
        _compile_terms(("quantum", "physics", "microwave", "optics", "photon", "photonics")),
        CanonicalBranch.PHYSICS_QUANTUM,
    ),
    (
        _compile_terms((
            "material", "materials", "metallurgy", "metallurgical", "nanostructure",
            "nanochemistry", "battery", "catalysis", "organic synthesis",
            "chemistry", "sustainable", "sustainability", "recycling",
        )),
        CanonicalBranch.CHEM_MAT,
    ),
    (
        _compile_terms(("civil", "mpcem", "sadac", "concrete", "structural", "ocean")),
        CanonicalBranch.CIVIL_ENV,
    ),
    (
        _compile_terms((
            "finance", "invest", "investing", "marketing", "quant", "career",
            "entrepreneur", "entrepreneurship", "innovator", "inturn",
        )),
        CanonicalBranch.MGMT_FIN,
    ),
    (
        _compile_terms((
            "humanities", "lc - lab", "quiz", "chess", "escape room",
            "cube", "mindshift", "upsc",
        )),
        CanonicalBranch.HUMANITIES_DESIGN,
    ),
    (
        _compile_terms(("kids", "junior", "juniors", "jee", "class 12")),
        CanonicalBranch.SCHOOL,
    ),
]

_CANDIDATE_SKILL_TERMS: tuple[str, ...] = (
    "python", "machine learning", "deep learning", "generative ai", "llm", "voice agents",
    "computer vision", "cybersecurity", "web security", "cloud computing", "full stack",
    "game development", "arduino", "raspberry pi", "iot", "pcb design", "embedded systems",
    "electric vehicles", "robotics", "autonomous systems", "drones", "rocketry", "cad",
    "cfd", "fluid dynamics", "quantum computing", "biotechnology", "healthcare ai",
    "medical imaging", "signal processing", "digital marketing", "investing", "finance",
    "entrepreneurship", "materials science", "battery testing", "catalysis", "sustainability",
    "assistive technology", "thermodynamics", "aerodynamics", "competitive programming",
)
_CANDIDATE_SKILL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (term, re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE))
    for term in _CANDIDATE_SKILL_TERMS
]


def enrich_heuristic(item: CatalogItem, syllabus_excerpt: str = "") -> EnrichedCatalogEntry:
    """Deterministic zero-network enrichment fallback using word-boundary regexes."""
    clean_title = fix_display_title(item.title)
    clean_desc = strip_embedding_boilerplate(item.description)
    haystack = f"{clean_title} {item.category} {clean_desc} {syllabus_excerpt}".lower()

    branches: list[CanonicalBranch] = []
    if item.audience.value == "school":
        branches.append(CanonicalBranch.SCHOOL)
    for patterns, branch in _HEURISTIC_BRANCH_RULES:
        if any(p.search(haystack) for p in patterns) and branch not in branches:
            branches.append(branch)
    if not branches:
        branches = [CanonicalBranch.GENERAL]

    # Difficulty
    if item.audience.value == "school" or any(
        re.search(rf"\b{re.escape(k)}\b", haystack)
        for k in ("beginner", "intro", "101", "jee", "kids")
    ):
        difficulty = DifficultyLevel.BEGINNER
    elif item.prerequisite_ids or any(
        k in haystack for k in ("pcb design -2", "pcb design - 2", "advanced", "research", "phd", "glioma", "verilog")
    ):
        difficulty = DifficultyLevel.ADVANCED
    else:
        difficulty = DifficultyLevel.INTERMEDIATE

    matched_terms = [term for term, pat in _CANDIDATE_SKILL_PATTERNS if pat.search(haystack)]
    if len(matched_terms) < 3:
        fallback_words = [
            w.lower()
            for w in re.findall(r"[A-Za-z][A-Za-z0-9+#-]{2,}", f"{clean_title} {item.category}")
            if w.lower() not in {"the", "and", "for", "with", "from", "lab", "workshop", "challenge", "competition"}
        ]
        for w in fallback_words:
            if w not in matched_terms:
                matched_terms.append(w)
            if len(matched_terms) >= 4:
                break
    while len(matched_terms) < 3:
        matched_terms.append(item.vertical.value)

    skills = matched_terms[:6]
    topics = [item.category.lower().strip()] if item.category.strip() else []
    for t in matched_terms:
        if t not in topics:
            topics.append(t)
        if len(topics) >= 5:
            break
    while len(topics) < 2:
        topics.append(item.vertical.value)

    summary = (
        _truncate_cleanly(clean_desc, 320)
        if clean_desc
        else f"{item.vertical.value.title()} covering {clean_title} ({item.category})."
    )
    if len(summary) < 10:
        summary = f"Shaastra {item.vertical.value} session: {clean_title}."

    prereqs = ["Completion of prerequisite workshop"] if item.prerequisite_ids else []
    ideal = (
        "School students exploring STEM and innovation."
        if item.audience.value == "school"
        else f"College students and enthusiasts interested in {', '.join(topics[:2])}."
    )

    return EnrichedCatalogEntry(
        item_id=item.item_id,
        clean_title=clean_title,
        technical_summary=summary,
        skills_taught=skills,
        topics=topics,
        target_branches=branches[:3],
        difficulty=difficulty,
        inferred_prerequisites=prereqs,
        ideal_attendee=ideal,
        syllabus_excerpt=syllabus_excerpt,
        enrichment_source="heuristic",
    )


def enrich_mock(item: CatalogItem, syllabus_excerpt: str = "") -> EnrichedCatalogEntry:
    """Deterministic stub used strictly for pytest (zero network)."""
    entry = enrich_heuristic(item, syllabus_excerpt=syllabus_excerpt)
    return entry.model_copy(update={"enrichment_source": "mock"})


def _build_prompt(item: CatalogItem, syllabus_excerpt: str) -> str:
    clean_desc = strip_embedding_boilerplate(item.description)
    branch_list = ", ".join(b.value for b in CanonicalBranch)
    diff_list = ", ".join(d.value for d in DifficultyLevel)
    syllabus_block = f"\nSyllabus Excerpt:\n{syllabus_excerpt}\n" if syllabus_excerpt else ""
    return (
        "You are enriching public, non-PII catalog metadata for an IIT Madras tech festival "
        "recommendation system. Return STRICT JSON matching the requested schema.\n\n"
        f"Vertical: {item.vertical.value}\n"
        f"Original Title: {fix_display_title(item.title)}\n"
        f"Category/Department: {item.category}\n"
        f"Audience: {item.audience.value}\n"
        f"Has Explicit Prerequisite: {bool(item.prerequisite_ids)}\n"
        f"Description: {clean_desc}\n"
        f"{syllabus_block}\n"
        "Constraints:\n"
        "- clean_title: fix obvious typos/formatting while keeping the item's recognizable name "
        "and keeping part numbers like '- 1' or '- 2'.\n"
        "- technical_summary: 2-3 concise, concrete sentences (no boilerplate, no passport/location directions).\n"
        "- skills_taught: 3 to 8 concrete technical skills or hands-on takeaways (lowercase short phrases).\n"
        "- topics: 2 to 6 topical keywords (lowercase short phrases).\n"
        f"- target_branches: 1 to 3 values strictly from [{branch_list}]. Use SCHOOL for K-12/JEE/Kids items.\n"
        f"- difficulty: strictly one of [{diff_list}].\n"
        "- inferred_prerequisites: 0 to 3 brief academic/skill prerequisites (empty list if beginner/none). "
        "Omit logistics such as 'laptop with internet access'.\n"
        "- ideal_attendee: 1 concise sentence describing who benefits most.\n"
    )


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "resource_exhausted" in msg or "rate limit" in msg or "quota" in msg


def _call_gemini(
    item: CatalogItem,
    syllabus_excerpt: str,
    *,
    model: str,
    client: Any,
) -> EnrichedCatalogEntry:
    from google.genai import types

    prompt = _build_prompt(item, syllabus_excerpt)
    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_LLMEnrichmentPayload,
            temperature=0.2,
        ),
    )
    raw_text = (resp.text or "").strip()
    payload = _LLMEnrichmentPayload.model_validate_json(raw_text)
    return EnrichedCatalogEntry(
        item_id=item.item_id,
        **payload.model_dump(),
        syllabus_excerpt=syllabus_excerpt,
        enrichment_source="gemini",
    )


def _call_openai(
    item: CatalogItem,
    syllabus_excerpt: str,
    *,
    model: str,
    api_key: str,
) -> EnrichedCatalogEntry:
    prompt = _build_prompt(item, syllabus_excerpt)
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "Return valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
            },
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
    payload = _LLMEnrichmentPayload.model_validate_json(content)
    return EnrichedCatalogEntry(
        item_id=item.item_id,
        **payload.model_dump(),
        syllabus_excerpt=syllabus_excerpt,
        enrichment_source="openai",
    )


def _call_ollama(
    item: CatalogItem,
    syllabus_excerpt: str,
    *,
    model: str,
    base_url: str = "http://localhost:11434",
) -> EnrichedCatalogEntry:
    prompt = _build_prompt(item, syllabus_excerpt)
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            f"{base_url.rstrip('/')}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "format": "json",
                "stream": False,
            },
        )
        resp.raise_for_status()
        content = resp.json()["response"]
    payload = _LLMEnrichmentPayload.model_validate_json(content)
    return EnrichedCatalogEntry(
        item_id=item.item_id,
        **payload.model_dump(),
        syllabus_excerpt=syllabus_excerpt,
        enrichment_source="ollama",
    )


def load_enriched_catalog(path: Path = DEFAULT_OUTPUT_PATH) -> dict[str, EnrichedCatalogEntry]:
    """Load `catalog_enriched.json` keyed by `item_id` (empty dict if missing)."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {row["item_id"]: EnrichedCatalogEntry.model_validate(row) for row in raw}
    if isinstance(raw, dict):
        return {k: EnrichedCatalogEntry.model_validate(v) for k, v in raw.items()}
    return {}


def _save_checkpoint(entries_by_id: dict[str, EnrichedCatalogEntry], output_path: Path) -> None:
    """Atomically write checkpoint JSON via temp file + `os.replace()`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = [entries_by_id[k].model_dump(mode="json") for k in sorted(entries_by_id.keys())]
    tmp_path = output_path.with_name(f"{output_path.name}.tmp")
    tmp_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    os.replace(tmp_path, output_path)


def run_enrichment(
    *,
    catalog_path: Path = settings.catalog_path,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    provider: str = "heuristic",
    model: str | None = None,
    force: bool = False,
    retry_heuristic: bool = False,
    fetch_syllabus: bool = False,
    master_events_path: Path = Path("data/anonymized/MasterEvents.csv"),
    max_retries: int = 4,
    delay_s: float = 1.5,
) -> dict[str, Any]:
    """Enrich strictly the non-passport items and checkpoint atomically after every item."""
    load_dotenv(override=False)

    catalog = load_catalog(catalog_path)
    targets = [
        item
        for item in catalog
        if item.vertical in {Vertical.WORKSHOP, Vertical.EVENT, Vertical.IOH}
    ]

    existing = {} if force else load_enriched_catalog(output_path)
    syllabus_urls = _load_syllabus_url_map(master_events_path) if fetch_syllabus else {}

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

    gemini_client: Any = None
    if provider == "gemini" and gemini_key:
        from google import genai

        gemini_client = genai.Client(api_key=gemini_key)

    is_llm_provider = provider in {"gemini", "openai", "ollama"}
    effective_delay = max(0.0, delay_s) if is_llm_provider else 0.0

    counts: dict[str, int] = {"gemini": 0, "openai": 0, "ollama": 0, "heuristic": 0, "mock": 0}
    skipped_cached = 0
    fallback_count = 0
    llm_calls_made = 0

    for item in targets:
        cached = existing.get(item.item_id)
        if cached is not None and not force:
            if not (retry_heuristic and cached.enrichment_source == "heuristic"):
                src = cached.enrichment_source
                counts[src] = counts.get(src, 0) + 1
                skipped_cached += 1
                continue

        if llm_calls_made > 0 and effective_delay > 0.0:
            time.sleep(effective_delay)

        excerpt = ""
        if fetch_syllabus and item.item_id in syllabus_urls:
            excerpt = _fetch_syllabus_excerpt(syllabus_urls[item.item_id])
        elif cached is not None and cached.syllabus_excerpt:
            excerpt = cached.syllabus_excerpt

        entry: EnrichedCatalogEntry | None = None
        if provider == "heuristic":
            entry = enrich_heuristic(item, syllabus_excerpt=excerpt)
        elif provider == "mock":
            entry = enrich_mock(item, syllabus_excerpt=excerpt)
        elif provider == "gemini":
            if gemini_client is None:
                entry = enrich_heuristic(item, syllabus_excerpt=excerpt)
                fallback_count += 1
            else:
                use_model = model or DEFAULT_GEMINI_MODEL
                llm_calls_made += 1
                for attempt in range(max_retries):
                    try:
                        entry = _call_gemini(item, excerpt, model=use_model, client=gemini_client)
                        break
                    except Exception as exc:
                        print(
                            f"  [WARN] Gemini error for {item.item_id} (attempt {attempt + 1}/{max_retries}): {type(exc).__name__}",
                            file=sys.stderr,
                        )
                        if attempt + 1 < max_retries:
                            wait = (
                                max(15.0, 5.0 * (2**attempt))
                                if _is_rate_limit_error(exc)
                                else 2.0 * (2**attempt)
                            )
                            time.sleep(wait)
                if entry is None:
                    entry = enrich_heuristic(item, syllabus_excerpt=excerpt)
                    fallback_count += 1
        elif provider == "openai":
            if not openai_key:
                entry = enrich_heuristic(item, syllabus_excerpt=excerpt)
                fallback_count += 1
            else:
                use_model = model or DEFAULT_OPENAI_MODEL
                llm_calls_made += 1
                for attempt in range(max_retries):
                    try:
                        entry = _call_openai(item, excerpt, model=use_model, api_key=openai_key)
                        break
                    except Exception as exc:
                        print(
                            f"  [WARN] OpenAI error for {item.item_id} (attempt {attempt + 1}/{max_retries}): {type(exc).__name__}",
                            file=sys.stderr,
                        )
                        if attempt + 1 < max_retries:
                            wait = (
                                max(15.0, 5.0 * (2**attempt))
                                if _is_rate_limit_error(exc)
                                else 2.0 * (2**attempt)
                            )
                            time.sleep(wait)
                if entry is None:
                    entry = enrich_heuristic(item, syllabus_excerpt=excerpt)
                    fallback_count += 1
        elif provider == "ollama":
            use_model = model or DEFAULT_OLLAMA_MODEL
            llm_calls_made += 1
            for attempt in range(max_retries):
                try:
                    entry = _call_ollama(item, excerpt, model=use_model)
                    break
                except Exception as exc:
                    print(
                        f"  [WARN] Ollama error for {item.item_id} (attempt {attempt + 1}/{max_retries}): {type(exc).__name__}",
                        file=sys.stderr,
                    )
                    if attempt + 1 < max_retries:
                        time.sleep(2.0 * (2**attempt))
            if entry is None:
                entry = enrich_heuristic(item, syllabus_excerpt=excerpt)
                fallback_count += 1
        else:
            raise ValueError(f"Unsupported enrichment provider: {provider!r}")

        existing[item.item_id] = entry
        counts[entry.enrichment_source] = counts.get(entry.enrichment_source, 0) + 1
        _save_checkpoint(existing, output_path)

    _save_checkpoint(existing, output_path)
    return {
        "total_targets": len(targets),
        "enriched_total": len(existing),
        "skipped_cached": skipped_cached,
        "fallback_to_heuristic": fallback_count,
        "provider_counts": {k: v for k, v in counts.items() if v > 0},
        "output_path": str(output_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enrich the 88 non-passport catalog items.")
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai", "ollama", "heuristic", "mock"],
        default="heuristic",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--catalog", type=Path, default=settings.catalog_path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--retry-heuristic",
        action="store_true",
        help="Re-enrich only entries whose enrichment_source == 'heuristic'.",
    )
    parser.add_argument("--fetch-syllabus", action="store_true")
    parser.add_argument("--delay-s", type=float, default=1.5)
    parser.add_argument("--max-retries", type=int, default=4)
    args = parser.parse_args(argv)

    summary = run_enrichment(
        catalog_path=args.catalog,
        output_path=args.output,
        provider=args.provider,
        model=args.model,
        force=args.force,
        retry_heuristic=args.retry_heuristic,
        fetch_syllabus=args.fetch_syllabus,
        max_retries=args.max_retries,
        delay_s=args.delay_s,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
