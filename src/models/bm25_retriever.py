"""BM25 lexical retriever & Reciprocal Rank Fusion (Phase 2.3).

Preserves technical acronyms and symbols (`c++`, `c#`, `ai/ml`, `3d`, `pcb`,
`ros`, `ros2`, `eeg`, `mri`, `iot`, `ev`, `fpga`, `cfd`, `uav`, `mpcem`).
Always indexes the raw `CatalogItem.title` alongside `clean_title` so acronyms
that an LLM might expand remain searchable.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Iterable, Mapping

from rank_bm25 import BM25Okapi

from src.schemas.catalog import CatalogItem
from src.schemas.common import Vertical

RETRIEVABLE_VERTICALS: frozenset[Vertical] = frozenset(
    {Vertical.WORKSHOP, Vertical.EVENT, Vertical.IOH}
)

# Stopwords kept intentionally minimal so technical short tokens (`ai`, `ev`, `vr`, `ar`) survive
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
        "into", "is", "it", "of", "on", "or", "that", "the", "their", "this",
        "to", "with", "will", "who", "you", "your",
    }
)

# Match technical tokens like c++, c#, ai/ml, 3d, ros2, e-learning, keeping hyphen/slash acronyms
_TOKEN_RE = re.compile(r"(?:c\+\+|c#|[a-z0-9]+(?:/[a-z0-9]+)+|[a-z0-9]+(?:[-][a-z0-9]+)*)", re.I)


def tokenize_technical(text: str) -> list[str]:
    """Lowercase tokenizer preserving technical symbols & acronyms (`c++`, `ai/ml`, `3d`, `pcb`)."""
    if not text:
        return []
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        if len(raw) == 1 and not raw.isdigit():
            continue
        tokens.append(raw)
        # Also index slash and hyphen components (e.g. "ai/ml" -> "ai", "ml"; "full-stack" -> "full", "stack")
        for sep in ("/", "-"):
            if sep in raw:
                for part in raw.split(sep):
                    if part and part not in _STOPWORDS and (len(part) > 1 or part.isdigit()):
                        if part != raw:
                            tokens.append(part)
    return tokens


def build_bm25_document_tokens(
    item: CatalogItem,
    enriched: object | None = None,
) -> list[str]:
    """Build weighted BM25 token list including raw `item.title` + enriched fields."""
    raw_title = item.title or ""
    if enriched is not None:
        clean_title = str(getattr(enriched, "clean_title", "") or "")
        skills = " ".join(getattr(enriched, "skills_taught", []) or [])
        topics = " ".join(getattr(enriched, "topics", []) or [])
        branches = " ".join(
            b.value if hasattr(b, "value") else str(b)
            for b in (getattr(enriched, "target_branches", []) or [])
        )
        summary = str(getattr(enriched, "technical_summary", "") or "")
        ideal = str(getattr(enriched, "ideal_attendee", "") or "")
        # Repeat high-signal fields twice (including raw item.title so acronyms like MPCEM stay strong)
        doc_text = " ".join(
            [
                raw_title, raw_title,
                clean_title, clean_title,
                skills, skills,
                topics, topics,
                item.category,
                branches,
                summary,
                ideal,
            ]
        )
    else:
        tags = " ".join(item.tags)
        doc_text = " ".join(
            [raw_title, raw_title, item.category, item.category, tags, item.description]
        )
    return tokenize_technical(doc_text)


def rrf_fuse(
    dense_ranks: Mapping[str, int],
    bm25_ranks: Mapping[str, int],
    *,
    k: int = 60,
    w_dense: float = 1.0,
    w_bm25: float = 1.0,
) -> dict[str, float]:
    """Reciprocal Rank Fusion over 1-indexed rank maps (higher is better)."""
    all_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
    fused: dict[str, float] = {}
    for iid in all_ids:
        score = 0.0
        if iid in dense_ranks:
            score += w_dense / (k + max(1, dense_ranks[iid]))
        if iid in bm25_ranks:
            score += w_bm25 / (k + max(1, bm25_ranks[iid]))
        fused[iid] = score
    return fused


def scores_to_ranks(
    scores: Mapping[str, float],
    *,
    drop_zero: bool = False,
) -> dict[str, int]:
    """Convert `{item_id: score}` (higher is better) to 1-indexed rank map.

    When `drop_zero=True`, excludes items with `score <= 0.0` so non-matching
    BM25 documents are never arbitrarily ranked by UUID alphabetical order.
    """
    filtered = [(iid, s) for iid, s in scores.items() if (s > 0.0 or not drop_zero)]
    ordered = sorted(filtered, key=lambda x: (-x[1], x[0]))
    return {iid: rank for rank, (iid, _s) in enumerate(ordered, start=1)}


class BM25Retriever:
    """BM25Okapi index over non-passport catalog items."""

    def __init__(self, item_ids: list[str], tokenized_corpus: list[list[str]]) -> None:
        self.item_ids = item_ids
        self.tokenized_corpus = tokenized_corpus
        self.item_id_to_pos: dict[str, int] = {iid: idx for idx, iid in enumerate(item_ids)}
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    @classmethod
    def from_catalog(
        cls,
        catalog: Iterable[CatalogItem],
        *,
        enriched_by_id: Mapping[str, object] | None = None,
    ) -> BM25Retriever:
        items = [item for item in catalog if item.vertical in RETRIEVABLE_VERTICALS]
        item_ids = [item.item_id for item in items]
        corpus = [
            build_bm25_document_tokens(
                item,
                enriched_by_id.get(item.item_id) if enriched_by_id else None,
            )
            for item in items
        ]
        return cls(item_ids, corpus)

    def score_query(
        self,
        query_text: str,
        item_ids: Iterable[str] | None = None,
    ) -> dict[str, float]:
        """Return `{item_id: bm25_score}` (non-negative float) for requested items."""
        if self._bm25 is None or not query_text.strip():
            target_ids = list(item_ids) if item_ids is not None else self.item_ids
            return {iid: 0.0 for iid in target_ids}
        q_tokens = tokenize_technical(query_text)
        if not q_tokens:
            target_ids = list(item_ids) if item_ids is not None else self.item_ids
            return {iid: 0.0 for iid in target_ids}
        raw_scores = self._bm25.get_scores(q_tokens)
        if item_ids is None:
            return {
                iid: max(0.0, float(raw_scores[pos]))
                for pos, iid in enumerate(self.item_ids)
            }
        return {
            iid: max(0.0, float(raw_scores[self.item_id_to_pos[iid]]))
            if iid in self.item_id_to_pos
            else 0.0
            for iid in item_ids
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(
                {"item_ids": self.item_ids, "tokenized_corpus": self.tokenized_corpus},
                fh,
            )

    @classmethod
    def load(cls, path: Path) -> BM25Retriever:
        with path.open("rb") as fh:
            payload = pickle.load(fh)
        return cls(list(payload["item_ids"]), list(payload["tokenized_corpus"]))
