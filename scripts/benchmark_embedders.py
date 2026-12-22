"""Phase 2.3 Embedder & Retrieval Ablation Benchmark (`MODELING_AND_RANKING_SPEC.md`).

Benchmarks candidate dense embedders on GPU (FP16, batch_size=16) using the
enriched catalog (`catalog_enriched.json`) and asymmetric query/passage prefixes,
then evaluates `+BM25 (RRF)` and `+multi-interest pooling (max / lse)` without
modifying `ACCURACY_PROFILE=fast` artifacts or `src/ranking/scorer.py`.

Outputs:
  - Appends every run to `data/artifacts/ablation_log.csv`
  - Saves winning `max` artifacts to `data/artifacts/max/`
  - Saves comparison summary to `data/artifacts/embedder_benchmark.json`
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path
from typing import Any

from scripts.evaluate_part2 import ABLATION_LOG_PATH, DEFAULT_NOW_ISO, run_part2_evaluation
from src.config import resolve_device, settings
from src.etl.enrich_catalog import load_enriched_catalog
from src.models.bm25_retriever import BM25Retriever
from src.models.build_index import build_fallback_trending, load_catalog
from src.models.embedder import SentenceTransformerEmbedder
from src.models.retriever import SemanticRetriever

DEFAULT_CANDIDATE_MODELS: tuple[str, ...] = (
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-large-en-v1.5",
    "BAAI/bge-m3",
    "intfloat/e5-large-v2",
)


def _short_tag(model_name: str) -> str:
    return model_name.split("/")[-1].lower().replace(".", "_").replace("-", "_")


def _macro_selection_score(report: dict[str, Any]) -> float:
    """Selection criterion from spec: macro avg of Zero-Click, Graded Cross-Vertical & Warm NDCG@5."""
    zc = report["slice_b_zero_click_profile"].get("hybrid_zeroclick", {}).get("ndcg5", {}).get("mean", 0.0)
    sc = report["slice_c_graded_benchmark"]
    graded_avg = (
        sc["workshops"]["ndcg5"]["mean"]
        + sc["events"]["ndcg5"]["mean"]
        + sc["ioh_labs"]["ndcg5"]["mean"]
    ) / 3.0
    warm = report["slice_a_warm_workshops_loo"]["hybrid_pre_mmr"]["ndcg5"]["mean"]
    return round((zc + graded_avg + warm) / 3.0, 4)


def _release_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _summarize(tag: str, model_name: str, report: dict[str, Any]) -> dict[str, Any]:
    sa = report["slice_a_warm_workshops_loo"]
    sb = report["slice_b_zero_click_profile"].get("hybrid_zeroclick", {})
    sc = report["slice_c_graded_benchmark"]
    return {
        "tag": tag,
        "model": model_name,
        "macro_score": _macro_selection_score(report),
        "warm_hr5_pre": sa["hybrid_pre_mmr"]["hr5"],
        "warm_ndcg5_pre": sa["hybrid_pre_mmr"]["ndcg5"],
        "warm_tail_ndcg5": sa["hybrid_pre_mmr"]["long_tail_ndcg5"],
        "zeroclick_hr5": sb.get("hr5", {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}),
        "zeroclick_ndcg5": sb.get("ndcg5", {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}),
        "graded_ws_ndcg5": sc["workshops"]["ndcg5"],
        "graded_ev_ndcg5": sc["events"]["ndcg5"],
        "graded_ioh_ndcg5": sc["ioh_labs"]["ndcg5"],
        "coverage": sc["catalog_coverage"],
        "conflict_rate": sc["schedule_conflict_rate"],
        "leakage": sc["closed_or_expired_leakage"],
    }


def run_benchmark(
    *,
    models: list[str],
    enriched_path: Path = Path("data/processed/catalog_enriched.json"),
    max_artifacts_dir: Path = Path("data/artifacts/max"),
    now_iso: str = DEFAULT_NOW_ISO,
    bootstrap_samples: int = 1000,
    seed: int = 42,
    skip_log: bool = False,
) -> dict[str, Any]:
    catalog = load_catalog(settings.catalog_path)
    enriched_by_id = load_enriched_catalog(enriched_path)
    device = resolve_device()
    print(f"Benchmarking {len(models)} embedders on device={device} (enriched={len(enriched_by_id)} items)")

    # Build BM25 index once (independent of dense embedder)
    bm25 = BM25Retriever.from_catalog(catalog, enriched_by_id=enriched_by_id)
    max_artifacts_dir.mkdir(parents=True, exist_ok=True)
    bm25.save(max_artifacts_dir / "bm25_index.pkl")
    fallback = build_fallback_trending(catalog, settings.interactions_path)
    (max_artifacts_dir / "fallback_trending.json").write_text(
        json.dumps(fallback, indent=2), encoding="utf-8"
    )

    results: list[dict[str, Any]] = []
    best_model: str | None = None
    best_score = -1.0

    for model_name in models:
        tag = f"p23_emb_{_short_tag(model_name)}"
        print(f"\n--- Evaluating {model_name} (tag={tag}) ---")
        try:
            embedder = SentenceTransformerEmbedder(
                model_name=model_name,
                device=device,
                use_fp16_on_cuda=True,
                batch_size=16,
            )
            embedder.encode_queries(["warmup"])
            retriever = SemanticRetriever.from_catalog(
                catalog,
                embedder,
                enriched_by_id=enriched_by_id,
                use_passage_prefix=True,
            )
            tmp_dir = max_artifacts_dir / f"_bench_{_short_tag(model_name)}"
            retriever.save(tmp_dir)
            (tmp_dir / "bm25_index.pkl").write_bytes((max_artifacts_dir / "bm25_index.pkl").read_bytes())
            (tmp_dir / "fallback_trending.json").write_text(
                json.dumps(fallback, indent=2), encoding="utf-8"
            )

            report = run_part2_evaluation(
                tag=tag,
                profile="max",
                now_iso=now_iso,
                bootstrap_samples=bootstrap_samples,
                seed=seed,
                use_embedder=True,
                skip_log=skip_log,
                max_artifacts_dir=tmp_dir,
                embedder_override=embedder,
                retriever_override=retriever,
                bm25_override=bm25,
                use_bm25=False,
                pooling_mode="mean",
                pooling_tau=0.1,
                report_path=Path("data/artifacts/eval_report_part2.json"),
                ablation_log_path=ABLATION_LOG_PATH,
            )
            row = _summarize(tag, model_name, report)
            results.append(row)
            print(
                f"  macro={row['macro_score']:.4f} | warm_ndcg5={row['warm_ndcg5_pre']['mean']:.4f} "
                f"| zc_ndcg5={row['zeroclick_ndcg5']['mean']:.4f} "
                f"| ws={row['graded_ws_ndcg5']['mean']:.4f} ev={row['graded_ev_ndcg5']['mean']:.4f} "
                f"ioh={row['graded_ioh_ndcg5']['mean']:.4f}"
            )
            if row["macro_score"] > best_score:
                best_score = row["macro_score"]
                best_model = model_name
                retriever.save(max_artifacts_dir)
                (max_artifacts_dir / "model_meta.json").write_text(
                    json.dumps(
                        {
                            "model_name": model_name,
                            "dimension": embedder.dimension,
                            "macro_score": best_score,
                            "enriched_count": len(enriched_by_id),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            del retriever, embedder
            shutil.rmtree(tmp_dir, ignore_errors=True)
            _release_gpu_memory()
        except Exception as exc:
            print(f"  [SKIP] {model_name} failed: {type(exc).__name__}: {exc}")
            _release_gpu_memory()

    if best_model is None:
        raise RuntimeError("No candidate embedder completed benchmarking")

    print(f"\n=== Winning Embedder: {best_model} (macro={best_score:.4f}) ===")
    winner_embedder = SentenceTransformerEmbedder(
        model_name=best_model,
        device=device,
        use_fp16_on_cuda=True,
        batch_size=16,
    )
    winner_embedder.encode_queries(["warmup"])
    winner_retriever = SemanticRetriever.load(catalog, max_artifacts_dir)

    # Ablations on winner: +BM25, +max pooling, +lse pooling (tau=0.05, 0.1, 0.2)
    ablation_configs = [
        ("p23_win_bm25", True, "mean", 0.1),
        ("p23_win_pool_max", False, "max", 0.1),
        ("p23_win_pool_lse_t01", False, "lse", 0.1),
        ("p23_win_bm25_pool_max", True, "max", 0.1),
        ("p23_win_bm25_pool_lse_t005", True, "lse", 0.05),
        ("p23_win_bm25_pool_lse_t01", True, "lse", 0.1),
        ("p23_win_bm25_pool_lse_t02", True, "lse", 0.2),
    ]
    ablation_results: list[dict[str, Any]] = []
    for ab_tag, use_bm25, pmode, tau in ablation_configs:
        print(f"--- Ablation {ab_tag} (bm25={use_bm25}, pool={pmode}, tau={tau}) ---")
        rep = run_part2_evaluation(
            tag=ab_tag,
            profile="max",
            now_iso=now_iso,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
            use_embedder=True,
            skip_log=skip_log,
            max_artifacts_dir=max_artifacts_dir,
            embedder_override=winner_embedder,
            retriever_override=winner_retriever,
            bm25_override=bm25,
            use_bm25=use_bm25,
            pooling_mode=pmode,
            pooling_tau=tau,
            report_path=Path("data/artifacts/eval_report_part2.json"),
            ablation_log_path=ABLATION_LOG_PATH,
        )
        row = _summarize(ab_tag, best_model, rep)
        ablation_results.append(row)
        print(
            f"  macro={row['macro_score']:.4f} | warm_ndcg5={row['warm_ndcg5_pre']['mean']:.4f} "
            f"| zc_ndcg5={row['zeroclick_ndcg5']['mean']:.4f} "
            f"| ws={row['graded_ws_ndcg5']['mean']:.4f} ev={row['graded_ev_ndcg5']['mean']:.4f} "
            f"ioh={row['graded_ioh_ndcg5']['mean']:.4f}"
        )

    summary = {
        "device": device,
        "winner_model": best_model,
        "winner_macro_score": best_score,
        "embedder_results": results,
        "ablation_results": ablation_results,
    }
    out_path = Path("data/artifacts/embedder_benchmark.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark summary -> {out_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Phase 2.3 embedders & retrieval ablations.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_CANDIDATE_MODELS),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-log", action="store_true")
    args = parser.parse_args(argv)

    run_benchmark(
        models=args.models,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        skip_log=args.skip_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
