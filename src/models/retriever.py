"""Stage-1 FAISS semantic retrieval and dynamic user-vector builder.

Invariants:
- Passport items are NEVER indexed or pooled into semantic interest vectors.
- All indexed and query vectors are L2-normalized float32 for exact cosine similarity.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np

# Disable OpenMP multi-threading: 88 vectors gain nothing from threads and suffer spin-lock thrashing
if hasattr(faiss, "omp_set_num_threads"):
    faiss.omp_set_num_threads(1)

from src.config import CONFIRMED_DECAY_FLOOR, RECENCY_DECAY_LAMBDA_HOURS
from src.etl.taxonomy import BRANCH_LABELS, CanonicalBranch
from src.models.embedder import TextEmbedder, l2_normalize
from src.schemas.catalog import CatalogItem
from src.schemas.common import Vertical

RETRIEVABLE_VERTICALS: frozenset[Vertical] = frozenset(
    {Vertical.WORKSHOP, Vertical.EVENT, Vertical.IOH}
)

# Boilerplate patterns stripped ONLY from embedding text (kept in catalog metadata)
_HOW_TO_REACH_RE = re.compile(r"\s*how\s+to\s+reach\s*:.*$", re.IGNORECASE | re.DOTALL)
_PASSPORT_SENTENCE_RE = re.compile(
    r"(?:notice\s*:\s*)?[^.!?\n]*\b(?:shaastra\s+)?passport\b[^.!?\n]*\bmandatory\b[^.!?\n]*[.!?]?",
    re.IGNORECASE,
)
_PASSPORT_PORTAL_RE = re.compile(
    r"[^.!?\n]*\bpassport\s+on\s+the\s+shaastra\s+sales\s+portal\b[^.!?\n]*[.!?]?",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")


def strip_embedding_boilerplate(text: str) -> str:
    """Remove repetitive campus directions & mandatory-passport notices before embedding."""
    if not text:
        return ""
    cleaned = _HOW_TO_REACH_RE.sub("", text)
    cleaned = _PASSPORT_SENTENCE_RE.sub(" ", cleaned)
    cleaned = _PASSPORT_PORTAL_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\bshaastra\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    return cleaned


def _format_branch_label(branch: object) -> str:
    raw = branch.value if hasattr(branch, "value") else str(branch)
    if raw in CanonicalBranch._value2member_map_:
        label = BRANCH_LABELS.get(CanonicalBranch(raw))
        if label:
            return f"{label} ({raw})"
    return raw


def build_item_text(item: CatalogItem, enriched: object | None = None) -> str:
    """Canonical boilerplate-free text representation for semantic embedding.

    When `enriched` (an `EnrichedCatalogEntry`) is supplied (e.g. under
    `ACCURACY_PROFILE=max`), builds a richer structured representation using
    `clean_title`, `technical_summary`, `skills_taught`, `topics`,
    `target_branches`, `difficulty`, and `ideal_attendee`.
    When `enriched is None` (`ACCURACY_PROFILE=fast`), preserves Part 1 text verbatim.
    """
    if enriched is not None:
        branches = ", ".join(
            _format_branch_label(b) for b in getattr(enriched, "target_branches", [])
        )
        skills = ", ".join(getattr(enriched, "skills_taught", []))
        topics = ", ".join(getattr(enriched, "topics", []))
        diff = getattr(enriched, "difficulty", "")
        diff_str = diff.value if hasattr(diff, "value") else str(diff)
        clean_title = getattr(enriched, "clean_title", item.title)
        summary = getattr(enriched, "technical_summary", "")
        ideal = getattr(enriched, "ideal_attendee", "")
        return (
            f"{item.vertical.value} | {clean_title} | Branches: {branches} | "
            f"Difficulty: {diff_str} | Topics: {topics} | Skills: {skills} | "
            f"Audience: {ideal} | {summary}"
        )

    tags_str = ", ".join(item.tags)
    clean_title = strip_embedding_boilerplate(item.title) or item.title
    clean_desc = strip_embedding_boilerplate(item.description)
    return (
        f"{item.vertical.value} | {item.category} | {clean_title} | "
        f"Tags: {tags_str} | Audience: {item.audience.value} | {clean_desc}"
    )


@dataclass
class InteractionSignal:
    """Lightweight interaction signal used when building a dynamic user vector."""

    item_id: str
    weight: float
    hours_ago: float = 0.0
    source_table: str = ""


class SemanticRetriever:
    """In-memory FAISS IndexFlatIP retriever over non-passport catalog items."""

    def __init__(
        self,
        items: list[CatalogItem],
        embeddings: np.ndarray,
        index: faiss.IndexFlatIP,
    ) -> None:
        self.items = items
        self.embeddings = l2_normalize(embeddings)
        self.index = index
        self.item_id_to_pos: dict[str, int] = {
            item.item_id: pos for pos, item in enumerate(items)
        }
        self.item_by_id: dict[str, CatalogItem] = {item.item_id: item for item in items}

    @classmethod
    def from_catalog(
        cls,
        catalog: list[CatalogItem],
        embedder: TextEmbedder,
        *,
        enriched_by_id: dict[str, object] | None = None,
        use_passage_prefix: bool = False,
    ) -> SemanticRetriever:
        """Build a fresh FAISS IndexFlatIP excluding Passport and Merch items."""
        retrievable = [item for item in catalog if item.vertical in RETRIEVABLE_VERTICALS]
        texts = [
            build_item_text(item, enriched_by_id.get(item.item_id) if enriched_by_id else None)
            for item in retrievable
        ]
        if use_passage_prefix and hasattr(embedder, "encode_passages"):
            embeddings = embedder.encode_passages(texts)
        else:
            embeddings = embedder.encode(texts)
        if embeddings.shape[0] == 0:
            dim = embedder.dimension
            index = faiss.IndexFlatIP(dim)
            return cls(retrievable, np.zeros((0, dim), dtype=np.float32), index)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return cls(retrievable, embeddings, index)

    def save(self, artifacts_dir: Path) -> None:
        """Persist FAISS index, embedding matrix, and item_id mapping."""
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(artifacts_dir / "faiss_index.bin"))
        np.save(artifacts_dir / "item_embeddings.npy", self.embeddings)
        id_map = [item.item_id for item in self.items]
        (artifacts_dir / "item_id_map.json").write_text(
            json.dumps(id_map, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(
        cls,
        catalog: list[CatalogItem],
        artifacts_dir: Path,
    ) -> SemanticRetriever:
        """Load precomputed FAISS artifacts and bind them to validated CatalogItem objects."""
        index_path = artifacts_dir / "faiss_index.bin"
        emb_path = artifacts_dir / "item_embeddings.npy"
        map_path = artifacts_dir / "item_id_map.json"
        if not (index_path.exists() and emb_path.exists() and map_path.exists()):
            raise FileNotFoundError(f"Missing FAISS artifacts in {artifacts_dir}")

        index = faiss.read_index(str(index_path))
        embeddings = np.load(emb_path).astype(np.float32)
        id_map: list[str] = json.loads(map_path.read_text(encoding="utf-8"))
        catalog_by_id = {item.item_id: item for item in catalog}
        items = [catalog_by_id[item_id] for item_id in id_map if item_id in catalog_by_id]
        if len(items) != len(id_map) or len(items) != embeddings.shape[0]:
            raise ValueError(
                "FAISS artifacts are out of sync with unified_catalog.json; rebuild via build_index.py"
            )
        return cls(items, embeddings, index)

    def build_user_vector(
        self,
        *,
        embedder: TextEmbedder | None = None,
        interests: Iterable[str] = (),
        role: str | None = None,
        specialization: str | None = None,
        course: str | None = None,
        profession: str | None = None,
        user_class: str | None = None,
        year_of_graduation: str | int | None = None,
        school_class: str | None = None,
        interactions: Iterable[InteractionSignal] = (),
        recency_lambda: float = RECENCY_DECAY_LAMBDA_HOURS,
        use_query_prefix: bool = False,
        use_normalized_profile: bool = False,
    ) -> tuple[np.ndarray | None, str]:
        """Build a dynamic L2-normalized user vector and return `(vector_or_none, signal_mode)`.

        Deduplicates retried checkouts per `item_id` keeping MAX weight (e.g. `10.0` confirmed
        beats `5.0` pending) and strictly excludes `passport` items.

        Priority:
        1. Active session / confirmed non-passport interactions.
        2. Explicit onboarding interests (+ optional role/profile terms).
        3. Zero-click User.csv profile text (`specialization + course + profession`,
           or `normalize_user_profile().query_text` when `use_normalized_profile=True`).
        4. None -> caller uses curated/trending fallback.
        """
        # 1. Deduplicate interactions per item_id keeping MAX weight (ties broken by recency)
        deduped: dict[str, InteractionSignal] = {}
        for sig in interactions:
            if sig.source_table.strip().lower() == "passport":
                continue
            item = self.item_by_id.get(sig.item_id)
            if item is None or item.vertical == Vertical.PASSPORT:
                continue
            if sig.item_id not in self.item_id_to_pos:
                continue
            prev = deduped.get(sig.item_id)
            if (
                prev is None
                or sig.weight > prev.weight
                or (sig.weight == prev.weight and sig.hours_ago < prev.hours_ago)
            ):
                deduped[sig.item_id] = sig

        weighted_sum = np.zeros(self.embeddings.shape[1], dtype=np.float32)
        total_weight = 0.0
        for item_id, sig in deduped.items():
            pos = self.item_id_to_pos[item_id]
            decay = math.exp(-recency_lambda * max(sig.hours_ago, 0.0))
            if sig.weight >= 10.0:
                decay = max(decay, CONFIRMED_DECAY_FLOOR)
            w = float(sig.weight) * decay
            if w <= 0.0:
                continue
            weighted_sum += w * self.embeddings[pos]
            total_weight += w

        if total_weight > 0.0 and float(np.linalg.norm(weighted_sum)) > 0.0:
            return l2_normalize(weighted_sum), "interaction_vector"

        if embedder is None:
            return None, "fallback_trending"

        def _enc(texts: list[str]) -> np.ndarray:
            if use_query_prefix and hasattr(embedder, "encode_queries"):
                return embedder.encode_queries(texts)
            return embedder.encode(texts)

        def _role_to_user_class(r: str | None) -> str | None:
            mapping = {
                "school_student": "SCHOOL",
                "industry": "PROFESSIONAL",
                "college_student": "COLLEGE",
                "general_public": None,
            }
            if not r:
                return None
            low = r.strip().lower()
            return mapping[low] if low in mapping else r.strip().upper()

        # 2. Onboarding interests
        clean_interests = [s.strip() for s in interests if s and s.strip()]
        if clean_interests:
            if use_normalized_profile:
                from src.etl.normalize_profile import normalize_user_profile

                norm = normalize_user_profile(
                    specialization=specialization,
                    course=course,
                    profession=profession,
                    user_class=user_class or _role_to_user_class(role),
                    year_of_graduation=year_of_graduation,
                    school_class=school_class,
                    interests=clean_interests,
                )
                return l2_normalize(_enc([norm.query_text])[0]), "onboarding_chips"
            query_parts = list(clean_interests)
            if specialization and specialization.strip():
                query_parts.append(specialization.strip())
            if course and course.strip():
                query_parts.append(course.strip())
            if role and role.strip():
                query_parts.append(role.replace("_", " ").strip())
            vecs = _enc(query_parts)
            return l2_normalize(vecs.mean(axis=0)), "onboarding_chips"

        # 3. Zero-click User.csv profile text
        profile_parts = [
            p.strip()
            for p in (specialization or "", course or "", profession or "")
            if p and p.strip()
        ]
        if profile_parts or (use_normalized_profile and (year_of_graduation or school_class)):
            if use_normalized_profile:
                from src.etl.normalize_profile import normalize_user_profile

                norm = normalize_user_profile(
                    specialization=specialization,
                    course=course,
                    profession=profession,
                    user_class=user_class or _role_to_user_class(role),
                    year_of_graduation=year_of_graduation,
                    school_class=school_class,
                )
                vec = _enc([norm.query_text])[0]
            else:
                profile_text = " | ".join(profile_parts)
                vec = _enc([profile_text])[0]
            return l2_normalize(vec), "zero_click_profile"

        # 4. Pure cold-start -> fall back to curated trending
        return None, "fallback_trending"

    def search(
        self,
        query_vector: np.ndarray,
        *,
        verticals: set[Vertical] | None = None,
        top_k: int | None = None,
    ) -> list[tuple[CatalogItem, float]]:
        """Return `(CatalogItem, cosine_similarity)` pairs filtered by vertical."""
        if self.index.ntotal == 0:
            return []
        q = l2_normalize(query_vector).reshape(1, -1)
        scores, indices = self.index.search(q, self.index.ntotal)

        results: list[tuple[CatalogItem, float]] = []
        allowed = verticals if verticals is not None else RETRIEVABLE_VERTICALS
        for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
            if idx < 0:
                continue
            item = self.items[idx]
            if item.vertical == Vertical.PASSPORT or item.vertical not in allowed:
                continue
            results.append((item, float(score)))
            if top_k is not None and len(results) >= top_k:
                break
        return results

    def similar_to_item(
        self,
        item_id: str,
        *,
        verticals: set[Vertical] | None = None,
        top_k: int | None = None,
    ) -> list[tuple[CatalogItem, float]]:
        """Find semantically similar items to an existing indexed item."""
        pos = self.item_id_to_pos.get(item_id)
        if pos is None:
            return []
        results = self.search(self.embeddings[pos], verticals=verticals)
        filtered = [(item, score) for item, score in results if item.item_id != item_id]
        return filtered[:top_k] if top_k is not None else filtered

    def score_candidates_multi_interest(
        self,
        seed_weights: dict[str, float],
        candidate_ids: Iterable[str],
        *,
        tau: float = 0.1,
    ) -> dict[str, dict[str, float]]:
        """Compute per-seed multi-interest similarities (`sim_mean`, `sim_max`, `sim_lse`).

        Avoids collapsing multi-topic users into a single mean vector.
        Uses exact normalized recency-decayed weights `w_tilde`:
          - `sim_mean` = sum(w_tilde_s * cos(e_s, e_j))
          - `sim_max`  = max_s(cos(e_s, e_j))
          - `sim_lse`  = tau * log(sum(w_tilde_s * exp(cos(e_s, e_j) / tau)))
        """
        valid_seeds = [
            (sid, float(w))
            for sid, w in seed_weights.items()
            if float(w) > 0.0 and sid in self.item_id_to_pos
        ]
        cand_list = list(candidate_ids)
        if not valid_seeds or not cand_list:
            return {
                cid: {"sim_mean": 0.0, "sim_max": 0.0, "sim_lse": 0.0}
                for cid in cand_list
            }

        seed_pos = [self.item_id_to_pos[sid] for sid, _ in valid_seeds]
        raw_w = np.asarray([w for _, w in valid_seeds], dtype=np.float64)
        w_norm = raw_w / raw_w.sum()
        seed_embs = self.embeddings[seed_pos].astype(np.float64)  # (S, D)

        eff_tau = max(1e-4, float(tau))
        log_w = np.log(np.maximum(w_norm, 1e-12))

        present_ids = [cid for cid in cand_list if cid in self.item_id_to_pos]
        out: dict[str, dict[str, float]] = {
            cid: {"sim_mean": 0.0, "sim_max": 0.0, "sim_lse": 0.0}
            for cid in cand_list
        }
        if not present_ids:
            return out

        cand_pos = [self.item_id_to_pos[cid] for cid in present_ids]
        cand_embs = self.embeddings[cand_pos].astype(np.float64)  # (C, D)
        sim_mat = cand_embs @ seed_embs.T  # (C, S), cosine similarities in [-1, 1]

        sim_mean_arr = sim_mat @ w_norm
        sim_max_arr = sim_mat.max(axis=1)

        scaled = sim_mat / eff_tau + log_w[None, :]
        row_max = scaled.max(axis=1, keepdims=True)
        sim_lse_arr = eff_tau * (
            row_max[:, 0] + np.log(np.exp(scaled - row_max).sum(axis=1))
        )

        for idx, cid in enumerate(present_ids):
            out[cid] = {
                "sim_mean": float(sim_mean_arr[idx]),
                "sim_max": float(sim_max_arr[idx]),
                "sim_lse": float(sim_lse_arr[idx]),
            }
        return out
