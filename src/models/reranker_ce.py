"""Phase 2.5 Full-Catalog Cross-Encoder Reranker (`ACCURACY_PROFILE=max` only).

Supports `BAAI/bge-reranker-v2-m3` (default) and `BAAI/bge-reranker-large` using
FP16 on CUDA (safe FP32 fallback on CPU), guarded by `threading.Lock()`, with a
zero-PII deterministic SHA-256 disk/in-memory cache (`ce_scores_cache.json`).

SECURITY INVARIANT:
  User cards and cache keys NEVER include `user_id`, emails, or hashes.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from src.config import resolve_device
from src.etl.normalize_profile import normalize_user_profile
from src.etl.taxonomy import BRANCH_LABELS, CanonicalBranch
from src.models.retriever import strip_embedding_boilerplate
from src.ranking.scorer import zscore_sigmoid
from src.schemas.catalog import CatalogItem

DEFAULT_CE_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_CE_CACHE_PATH = Path("data/artifacts/max/ce_scores_cache.json")

_ROLE_TO_CLASS = {
    "school_student": "SCHOOL",
    "industry": "PROFESSIONAL",
    "college_student": "COLLEGE",
    "general_public": None,
}


def _branch_label(branch: object) -> str:
    raw = branch.value if hasattr(branch, "value") else str(branch)
    if raw in CanonicalBranch._value2member_map_:
        label = BRANCH_LABELS.get(CanonicalBranch(raw))
        if label:
            return f"{label} ({raw})"
    return raw


def _extract_missing_acronyms(raw_title: str, clean_title: str) -> list[str]:
    """Return uppercase acronyms like `MPCEM` present in raw_title but omitted from clean_title."""
    import re

    clean_low = clean_title.lower()
    out: list[str] = []
    for tok in re.findall(r"\b[A-Z]{2,}[A-Z0-9]*\b", raw_title or ""):
        if tok in {"II", "III", "IV", "IN", "TO", "ON", "OF", "AT", "FOR", "AND", "THE", "LAB"}:
            continue
        if tok.lower() not in clean_low and tok not in out:
            out.append(tok)
    return out


def build_item_card(item: CatalogItem, enriched: object | None = None) -> str:
    """Build a rich, zero-PII natural-language item card for cross-encoder scoring."""
    vertical_label = (
        "Institute Open House research lab"
        if item.vertical.value == "ioh"
        else item.vertical.value
    )
    extra_parts: list[str] = []
    if item.vertical.value == "ioh" and item.ioh_metadata is not None:
        if item.ioh_metadata.department and item.ioh_metadata.department.strip():
            extra_parts.append(f"Department: {item.ioh_metadata.department.strip()}.")
        if item.ioh_metadata.is_hands_on:
            extra_parts.append("Format: hands-on.")
    extra_str = (" " + " ".join(extra_parts)) if extra_parts else ""

    if enriched is not None:
        title = str(getattr(enriched, "clean_title", item.title) or item.title)
        missing_acr = _extract_missing_acronyms(item.title, title)
        if missing_acr:
            title = f"{title} ({', '.join(missing_acr)})"
        diff = getattr(enriched, "difficulty", "")
        diff_str = diff.value if hasattr(diff, "value") else str(diff)
        branches = ", ".join(
            _branch_label(b) for b in (getattr(enriched, "target_branches", []) or [])
        )
        summary = str(getattr(enriched, "technical_summary", "") or "")
        skills = ", ".join(getattr(enriched, "skills_taught", []) or [])
        topics = ", ".join(getattr(enriched, "topics", []) or [])
        ideal = str(getattr(enriched, "ideal_attendee", "") or "")
        return (
            f"{title} ({vertical_label}, {diff_str}).{extra_str} "
            f"Branches: {branches}. "
            f"Summary: {summary} "
            f"Skills: {skills}. "
            f"Topics: {topics}. "
            f"For: {ideal}"
        )

    clean_desc = strip_embedding_boilerplate(item.description)
    return f"{item.title} ({vertical_label}, {item.category}).{extra_str} {clean_desc}"


def build_user_card(
    *,
    role: str | None = None,
    specialization: str | None = None,
    course: str | None = None,
    profession: str | None = None,
    user_class: str | None = None,
    year_of_graduation: str | int | None = None,
    school_class: str | None = None,
    interests: Iterable[str] = (),
    seed_items: Iterable[CatalogItem] = (),
    enriched_by_id: Mapping[str, object] | None = None,
    is_person_with_disability: bool = False,
) -> str:
    """Build a zero-PII natural-language user summary for cross-encoder pair scoring.

    NEVER includes `user_id`, hashes, emails, or any identifying metadata.
    `seed_items` are sorted deterministically by `item_id` so `[A, B]` == `[B, A]`.
    """
    parts: list[str] = []
    clean_ints = [s.strip() for s in interests if s and s.strip()]
    eff_class = user_class or _ROLE_TO_CLASS.get((role or "").strip().lower())

    has_profile = any(
        val and str(val).strip()
        for val in (specialization, course, profession, year_of_graduation, school_class)
    )
    if has_profile or clean_ints or (eff_class == "SCHOOL"):
        norm = normalize_user_profile(
            specialization=specialization,
            course=course,
            profession=profession,
            user_class=eff_class,
            year_of_graduation=year_of_graduation,
            school_class=school_class,
            interests=clean_ints,
        )
        if norm.query_text.strip():
            parts.append(norm.query_text.strip())

    seed_phrases: list[str] = []
    seen_seed_ids: set[str] = set()
    sorted_seeds = sorted(seed_items, key=lambda i: i.item_id)
    for item in sorted_seeds:
        if item.item_id in seen_seed_ids or item.vertical.value == "passport":
            continue
        seen_seed_ids.add(item.item_id)
        en = enriched_by_id.get(item.item_id) if enriched_by_id else None
        if en is not None:
            title = str(getattr(en, "clean_title", item.title) or item.title)
            topics = ", ".join((getattr(en, "topics", []) or [])[:4])
            skills = ", ".join((getattr(en, "skills_taught", []) or [])[:4])
            detail = f"{title} ({topics}" + (f"; skills: {skills}" if skills else "") + ")"
        else:
            detail = f"{item.title} ({item.category})"
        seed_phrases.append(detail)

    if seed_phrases:
        parts.append("Registered or explored sessions: " + " | ".join(seed_phrases) + ".")

    if is_person_with_disability:
        parts.append("Prefers wheelchair-accessible / ground-floor venues.")

    if not parts:
        return "General attendee exploring IIT Madras tech festival workshops, competitions, and research labs."
    return " ".join(parts)


def make_ce_cache_key(
    model_name: str,
    user_card: str,
    item_id: str,
    *,
    item_card_hash: str | None = None,
) -> str:
    """Deterministic zero-PII SHA-256 cache key for `(model_name, user_card, item_id)`."""
    base = f"{model_name}\x1f{user_card}\x1f{item_id}"
    if item_card_hash:
        base = f"{base}\x1f{item_card_hash}"
    return hashlib.sha256(base.encode("utf-8")).hexdigest()


class CrossEncoderReranker:
    """Lazy-friendly thread-safe cross-encoder wrapper with persistent SHA-256 logit cache."""

    def __init__(
        self,
        model_name: str = DEFAULT_CE_MODEL,
        *,
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 512,
        cache_path: Path | None = None,
        use_fp16_on_cuda: bool = True,
        _model_override: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_device(device)
        self.batch_size = max(1, int(batch_size))
        self.max_length = int(max_length)
        self.cache_path = cache_path
        self.use_fp16_on_cuda = use_fp16_on_cuda
        self._model = _model_override
        self._lock = threading.Lock()
        self._cache: dict[str, float] = {}
        self._cache_dirty = False
        self.cache_hits = 0
        self.cache_misses = 0

        if cache_path is not None and cache_path.exists():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._cache = {str(k): float(v) for k, v in loaded.items()}
            except Exception:
                self._cache = {}

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        from sentence_transformers import CrossEncoder

        kwargs: dict[str, object] = {
            "device": self.device,
            "max_length": self.max_length,
        }
        if self.use_fp16_on_cuda and self.device.startswith("cuda"):
            import torch

            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        try:
            self._model = CrossEncoder(self.model_name, **kwargs)
        except TypeError:
            # Older sentence-transformers compatibility
            kwargs.pop("model_kwargs", None)
            self._model = CrossEncoder(self.model_name, **kwargs)
        return self._model

    def save_cache(self, path: Path | None = None) -> None:
        """Merge with existing on-disk JSON and atomically persist `(sha256_key -> raw_logit)`."""
        target = path or self.cache_path
        if target is None:
            return
        with self._lock:
            if not self._cache_dirty and target.exists():
                return
            merged: dict[str, float] = {}
            if target.exists():
                try:
                    existing = json.loads(target.read_text(encoding="utf-8"))
                    if isinstance(existing, dict):
                        merged.update({str(k): float(v) for k, v in existing.items()})
                except Exception:
                    pass
            merged.update(self._cache)
            self._cache = merged
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f"{target.name}.tmp")
            tmp.write_text(json.dumps(merged), encoding="utf-8")
            os.replace(tmp, target)
            self._cache_dirty = False

    def score_candidates(
        self,
        user_card: str,
        candidates: list[CatalogItem],
        enriched_by_id: Mapping[str, object] | None = None,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Score 100% of `candidates`, returning `(raw_logits_by_id, calibrated_01_by_id)`."""
        if not candidates:
            return {}, {}

        raw_logits: dict[str, float] = {}
        missing_items: list[tuple[str, str, str]] = []  # (item_id, cache_key, item_card)

        with self._lock:
            for item in candidates:
                card_hash: str | None = None
                card: str | None = None
                if item.vertical.value == "ioh":
                    en = enriched_by_id.get(item.item_id) if enriched_by_id else None
                    card = build_item_card(item, en)
                    card_hash = hashlib.sha256(card.encode("utf-8")).hexdigest()[:8]
                key = make_ce_cache_key(
                    self.model_name, user_card, item.item_id, item_card_hash=card_hash
                )
                if key in self._cache:
                    raw_logits[item.item_id] = float(self._cache[key])
                    self.cache_hits += 1
                else:
                    if card is None:
                        en = enriched_by_id.get(item.item_id) if enriched_by_id else None
                        card = build_item_card(item, en)
                    missing_items.append((item.item_id, key, card))
                    self.cache_misses += 1

        if missing_items:
            pairs = [(user_card, card) for _, _, card in missing_items]
            with self._lock:
                model = self._ensure_loaded()
                preds = model.predict(
                    pairs,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                )
            preds_arr = np.asarray(preds, dtype=np.float64).reshape(-1)
            if len(preds_arr) != len(missing_items):
                raise RuntimeError("Cross-encoder returned mismatched prediction count")
            with self._lock:
                for (iid, key, _card), score in zip(missing_items, preds_arr.tolist()):
                    val = float(score)
                    raw_logits[iid] = val
                    self._cache[key] = val
                self._cache_dirty = True

        ordered_ids = [item.item_id for item in candidates]
        logit_arr = np.asarray([raw_logits[iid] for iid in ordered_ids], dtype=np.float64)
        cal_arr = zscore_sigmoid(logit_arr)
        cal_scores = {iid: float(cal_arr[i]) for i, iid in enumerate(ordered_ids)}
        return raw_logits, cal_scores
