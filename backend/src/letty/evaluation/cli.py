"""Command-line runner for the offline MovieLens holdout benchmark."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from letty.artifacts import (
    ArtifactStore,
    FileSystemArtifactStore,
    S3ArtifactStore,
)
from letty.catalogue import load_catalogue_artifact
from letty.cf import load_movielens_dataset, load_svdpp_item_factors
from letty.config import Settings
from letty.evaluation import BenchmarkResult, EvaluationConfig, run_offline_benchmark
from letty.modeling.calibration import load_reliability_curve


def artifact_store_from_settings(settings: Settings) -> ArtifactStore:
    if settings.artifact_store == "s3":
        if not settings.artifact_s3_bucket:
            raise ValueError("LETTY_ARTIFACT_S3_BUCKET is required when artifact_store=s3")
        return S3ArtifactStore(
            settings.artifact_s3_bucket,
            prefix=settings.artifact_s3_prefix,
            endpoint_url=settings.artifact_s3_endpoint_url,
            region_name=settings.artifact_s3_region,
        )
    return FileSystemArtifactStore(settings.artifact_dir)


def _parse_c_grid(raw: str) -> tuple[float, ...]:
    values = tuple(float(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("c-grid must contain at least one value")
    return values


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the offline MovieLens holdout benchmark for popularity, content-only, "
            "CF-only, and hybrid models and report NDCG@10, Recall@20, Brier, and ECE."
        )
    )
    parser.add_argument(
        "--movielens-dir",
        type=Path,
        required=True,
        help="Directory containing MovieLens ratings.csv and links.csv",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=None,
        help="Artifact root (defaults to LETTY_ARTIFACT_DIR or ./artifacts)",
    )
    parser.add_argument("--catalogue-version", default=None)
    parser.add_argument("--svdpp-version", default=None)
    parser.add_argument("--reliability-curve-version", default=None)
    parser.add_argument("--max-users", type=int, default=100)
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ndcg-k", type=int, default=10)
    parser.add_argument("--recall-k", type=int, default=20)
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument("--min-ratings", type=int, default=20)
    parser.add_argument("--min-per-class", type=int, default=5)
    parser.add_argument(
        "--c-grid",
        type=_parse_c_grid,
        default=None,
        help="Comma-separated regularisation grid (default: 0.01,0.1,1,10)",
    )
    parser.add_argument(
        "--skip-cf",
        action="store_true",
        help="Skip CF-only and hybrid benchmarks (only popularity and content-only)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the full JSON report to this path",
    )
    return parser.parse_args(argv)


def _format_model_label(model: str) -> str:
    return model.replace("_", "-")


def _print_report(result: BenchmarkResult) -> None:
    print(
        f"Evaluated {result.user_count} users, {result.rating_count} held-out ratings "
        f"({result.positive_count} liked at >=3.5 stars)."
    )
    header = f"{'model':<14} {'NDCG@10':>9} {'Recall@20':>10} {'Brier':>9} {'ECE':>9}"
    print(header)
    print("-" * len(header))
    for name, metrics in result.metrics.items():
        print(
            f"{_format_model_label(name):<14} "
            f"{metrics.ndcg_at_10:>9.4f} "
            f"{metrics.recall_at_20:>10.4f} "
            f"{metrics.brier:>9.4f} "
            f"{metrics.ece:>9.4f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    settings = Settings()
    if args.artifact_dir is not None:
        settings = settings.model_copy(update={"artifact_dir": args.artifact_dir})
    store = artifact_store_from_settings(settings)

    dataset = load_movielens_dataset(args.movielens_dir)
    catalogue = load_catalogue_artifact(store, version=args.catalogue_version)
    reliability = load_reliability_curve(
        store, version=args.reliability_curve_version
    )
    svdpp = None
    if not args.skip_cf:
        svdpp = load_svdpp_item_factors(store, version=args.svdpp_version)

    config = EvaluationConfig(
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
        max_users=args.max_users,
        min_ratings=args.min_ratings,
        min_per_class=args.min_per_class,
        c_grid=args.c_grid if args.c_grid is not None else EvaluationConfig().c_grid,
        ndcg_k=args.ndcg_k,
        recall_k=args.recall_k,
        ece_bins=args.ece_bins,
    )
    result = run_offline_benchmark(
        dataset,
        catalogue,
        svdpp_item_factors=svdpp,
        reliability_curve=reliability.curve,
        config=config,
    )
    _print_report(result)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote JSON report to {args.output}")
    return 0
