"""CLI script to build FAISS index, embeddings, and fallback_trending.json."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import IST, resolve_device, settings
from src.models.embedder import SentenceTransformerEmbedder
from src.models.retriever import RETRIEVABLE_VERTICALS, SemanticRetriever
from src.schemas.catalog import CatalogItem
from src.schemas.common import RegistrationStatus, Vertical


def load_catalog(catalog_path: Path) -> list[CatalogItem]:
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    return [CatalogItem.model_validate(row) for row in raw]


CURATED_FLAGSHIP_EVENTS: tuple[str, ...] = (
    "robowars",
    "shaastra programming contest",
    "neurohack",
    "pixels to prognosis",
    "caterpillar autonomy challenge",
    "quantathon",
)

CURATED_FLAGSHIP_IOH: tuple[str, ...] = (
    "unmanned air vehicles (uavs/drone) lab",
    "wave basin",
    "computational systems biology lab",
    "motors and controls laboratory",
    "optomechatronics laboratory",
    "lc - lab",
)


def _flagship_rank(title: str, curated: tuple[str, ...]) -> int | None:
    t = title.strip().lower()
    for idx, name in enumerate(curated):
        if t == name or name in t:
            return idx
    return None


def build_fallback_trending(
    catalog: list[CatalogItem],
    interactions_path: Path | None = None,
    *,
    now: datetime | None = None,
) -> dict[str, list[dict[str, object]]]:
    """Generate fallback rails excluding Passport, CLOSED & expired items.

    Zero-interaction verticals (events, ioh_labs) use curated flagship ordering
    followed by a flat 0.5 baseline (no alphabetical rank-decay bias).
    """
    current_time = now if now is not None else datetime.now(IST)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=IST)

    pop_counts: Counter[str] = Counter()
    if interactions_path and interactions_path.exists():
        df = pd.read_parquet(interactions_path)
        if not df.empty and "item_id" in df.columns:
            non_passport = df[df["source_table"] != "Passport"]
            deduped = (
                non_passport.groupby(["user_id", "item_id"], as_index=False)["weight"].max()
                if "user_id" in non_passport.columns
                else non_passport[["item_id", "weight"]]
            )
            for item_id, weight in zip(
                deduped["item_id"].astype(str),
                deduped["weight"].astype(float),
            ):
                pop_counts[item_id] += weight

    rails: dict[str, list[dict[str, object]]] = {
        "workshops": [],
        "events": [],
        "ioh_labs": [],
    }
    vertical_to_rail = {
        Vertical.WORKSHOP: "workshops",
        Vertical.EVENT: "events",
        Vertical.IOH: "ioh_labs",
    }
    curated_by_vertical: dict[Vertical, tuple[str, ...]] = {
        Vertical.EVENT: CURATED_FLAGSHIP_EVENTS,
        Vertical.IOH: CURATED_FLAGSHIP_IOH,
    }

    def _is_expired_closed(item: CatalogItem) -> bool:
        if item.registration_deadline_iso is None:
            return False
        deadline = datetime.fromisoformat(item.registration_deadline_iso)
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=IST)
        return deadline <= current_time and not item.spectator_open

    for vertical, rail_name in vertical_to_rail.items():
        candidates = [
            item
            for item in catalog
            if item.vertical == vertical
            and item.vertical in RETRIEVABLE_VERTICALS
            and item.is_active
            and item.registration_status != RegistrationStatus.CLOSED
            and (item.seats_remaining is None or item.seats_remaining > 0)
            and not _is_expired_closed(item)
        ]
        max_pop = max((float(pop_counts.get(i.item_id, 0.0)) for i in candidates), default=0.0)
        curated = curated_by_vertical.get(vertical, ())

        if max_pop > 0.0:
            def _pop_sort_key(item: CatalogItem) -> tuple[float, int, int, str]:
                fr = _flagship_rank(item.title, curated)
                return (
                    -float(pop_counts.get(item.item_id, 0.0)),
                    0 if fr is not None else 1,
                    fr if fr is not None else 999,
                    item.title,
                )

            candidates.sort(key=_pop_sort_key)
            for item in candidates:
                raw_pop = float(pop_counts.get(item.item_id, 0.0))
                norm_score = round(0.5 + 0.5 * (raw_pop / max_pop), 4)
                rails[rail_name].append(
                    {
                        "item_id": item.item_id,
                        "title": item.title,
                        "vertical": item.vertical.value,
                        "score": norm_score,
                        "reason": "Popular at Shaastra 2027",
                    }
                )
        else:
            def _curated_sort_key(item: CatalogItem) -> tuple[int, int, str]:
                fr = _flagship_rank(item.title, curated)
                return (0, fr, item.title) if fr is not None else (1, 999, item.title)

            candidates.sort(key=_curated_sort_key)
            for item in candidates:
                fr = _flagship_rank(item.title, curated)
                if fr is not None:
                    score = round(max(0.60, 0.90 - fr * 0.04), 4)
                    reason = "Featured at Shaastra 2027"
                else:
                    score = 0.5
                    reason = "Explore at Shaastra 2027"
                rails[rail_name].append(
                    {
                        "item_id": item.item_id,
                        "title": item.title,
                        "vertical": item.vertical.value,
                        "score": score,
                        "reason": reason,
                    }
                )
    return rails


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build FAISS IndexFlatIP & fallback_trending.json")
    parser.add_argument("--catalog", type=Path, default=settings.catalog_path)
    parser.add_argument("--interactions", type=Path, default=settings.interactions_path)
    parser.add_argument("--artifacts-dir", type=Path, default=settings.artifacts_dir)
    parser.add_argument("--model", default=settings.embedding_model)
    parser.add_argument("--device", default=None)
    parser.add_argument("--profile", choices=["fast", "max"], default="fast")
    parser.add_argument("--enriched", type=Path, default=Path("data/processed/catalog_enriched.json"))
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    catalog = load_catalog(args.catalog)

    enriched_by_id = None
    target_dir = args.artifacts_dir
    use_prefix = False
    if args.profile == "max":
        from src.etl.enrich_catalog import load_enriched_catalog
        from src.models.bm25_retriever import BM25Retriever

        enriched_by_id = load_enriched_catalog(args.enriched)
        if args.artifacts_dir == settings.artifacts_dir:
            target_dir = settings.artifacts_dir / "max"
        use_prefix = True

        bm25 = BM25Retriever.from_catalog(catalog, enriched_by_id=enriched_by_id)
        bm25.save(target_dir / "bm25_index.pkl")

    embedder = SentenceTransformerEmbedder(model_name=args.model, device=device)
    retriever = SemanticRetriever.from_catalog(
        catalog,
        embedder,
        enriched_by_id=enriched_by_id,
        use_passage_prefix=use_prefix,
    )
    retriever.save(target_dir)

    fallback = build_fallback_trending(catalog, args.interactions)
    fallback_path = target_dir / "fallback_trending.json"
    fallback_path.write_text(json.dumps(fallback, indent=2), encoding="utf-8")

    print(
        f"Indexed {retriever.index.ntotal} non-passport items on device={device} "
        f"(profile={args.profile}, model={args.model}, dim={embedder.dimension}) -> {target_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
