"""Build local catalogue and MovieLens reliability artifacts for recommendations."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from letty.artifacts import ArtifactStore, FileSystemArtifactStore, S3ArtifactStore
from letty.catalogue import build_catalogue_artifact, load_catalogue_artifact
from letty.cf import build_svdpp_item_factors_artifact, load_movielens_dataset
from letty.config import Settings
from letty.modeling.calibration import publish_reliability_curve
from letty.modeling.calibration_builder import build_reliability_curve_from_movielens
from letty.tmdb import build_tmdb_client
from letty.tmdb_cache import catalogue_config_from_settings


def _artifact_store(settings: Settings) -> ArtifactStore:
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


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a versioned TMDB film catalogue and MovieLens-derived reliability curve. "
            "Run from backend/ so .env and relative artifact paths resolve correctly."
        )
    )
    parser.add_argument(
        "--movielens-dir",
        type=Path,
        required=True,
        help="Directory containing MovieLens ratings.csv and links.csv",
    )
    parser.add_argument(
        "--max-discover-pages",
        type=int,
        default=500,
        help="TMDB discover pages to fetch (20 movies/page; default: 500)",
    )
    parser.add_argument("--vote-floor", type=int, default=50)
    parser.add_argument(
        "--max-calibration-users",
        type=int,
        default=100,
        help="Maximum eligible MovieLens users used for nested OOF calibration (default: 100)",
    )
    parser.add_argument(
        "--with-svdpp",
        action="store_true",
        help=(
            "Also train and publish the MovieLens SVD++ item-factor artifact "
            "for offline evaluation"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    settings = Settings()
    tmdb_client = build_tmdb_client(settings)
    if tmdb_client is None:
        raise SystemExit(
            "TMDB is not configured. Set LETTY_TMDB_API_KEY or LETTY_TMDB_BEARER_TOKEN."
        )

    dataset = load_movielens_dataset(args.movielens_dir)
    store = _artifact_store(settings)

    print(
        f"Building TMDB catalogue (up to {args.max_discover_pages * 20:,} movie records); "
        "candidate-edge API calls are disabled for this local bootstrap."
    )
    catalogue_manifest = build_catalogue_artifact(
        store,
        tmdb_client,
        config=catalogue_config_from_settings(
            settings,
            vote_floor=args.vote_floor,
            max_discover_pages=args.max_discover_pages,
            edge_source_ids=(),
        ),
    )
    catalogue = load_catalogue_artifact(store, version=catalogue_manifest.version)

    print("Generating nested out-of-fold MovieLens predictions for the reliability curve.")
    calibration = build_reliability_curve_from_movielens(
        dataset,
        catalogue,
        max_users=args.max_calibration_users,
    )
    curve_manifest = publish_reliability_curve(store, calibration.curve)

    svdpp_manifest = None
    if args.with_svdpp:
        print("Training MovieLens SVD++ item factors.")
        svdpp_manifest = build_svdpp_item_factors_artifact(store, dataset)

    location = settings.artifact_dir if settings.artifact_store == "filesystem" else "S3"
    print(
        f"Published catalogue {catalogue_manifest.version} "
        f"({len(catalogue.films):,} films) and reliability curve {curve_manifest.version} "
        f"({calibration.user_count:,} users, {calibration.rating_count:,} held-out ratings) "
        f"to {location}."
    )
    if svdpp_manifest is not None:
        print(f"Published SVD++ item factors {svdpp_manifest.version} to {location}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
