"""Refresh and prune the expiry-limited TMDB catalogue cache.

TMDB content is cached only in the versioned ``tmdb_film_catalogue`` artifact. The artifact
manifest records an ``expires_at`` no later than 180 days after creation; loaders refuse
expired versions. This module provides the operational job that rebuilds the catalogue
when it is missing, expired, or close to expiry, and deletes expired TMDB catalogue versions
so cached metadata is not retained indefinitely.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from letty.artifacts import (
    ArtifactStore,
    FileSystemArtifactStore,
    S3ArtifactStore,
)
from letty.catalogue import (
    CATALOGUE_ARTIFACT_KIND,
    CatalogueConfig,
    TmdbCatalogueClient,
    build_catalogue_artifact,
)
from letty.config import Settings
from letty.tmdb import TmdbNotConfiguredError, build_tmdb_client

DEFAULT_REFRESH_BEFORE = timedelta(days=7)


@dataclass(frozen=True)
class CatalogueRefreshResult:
    """Outcome of one TMDB catalogue cache refresh check."""

    status: Literal["fresh", "refreshed"]
    version: str
    expires_at: datetime
    film_count: int
    previous_version: str | None
    pruned_versions: tuple[str, ...]


def artifact_store_from_settings(settings: Settings) -> ArtifactStore:
    """Build the configured artifact store for operational jobs and CLIs."""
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


def catalogue_config_from_settings(
    settings: Settings,
    *,
    max_discover_pages: int = 500,
    vote_floor: int = 50,
    min_df: int = 3,
    edge_source_ids: tuple[int, ...] | None = (),
) -> CatalogueConfig:
    """Create a catalogue build config that honours ``LETTY_TMDB_CACHE_DAYS``."""
    return CatalogueConfig(
        vote_floor=vote_floor,
        min_df=min_df,
        expiry_days=settings.tmdb_cache_days,
        max_discover_pages=max_discover_pages,
        edge_source_ids=edge_source_ids,
    )


def _require_aware_utc(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


def _film_count(metadata: dict[str, object]) -> int:
    value = metadata.get("film_count", 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _delete_expired_versions(
    store: ArtifactStore,
    manifests: Sequence[tuple[str, datetime | None]],
    now: datetime,
) -> tuple[str, ...]:
    deleted: list[str] = []
    for version, expires_at in manifests:
        if (
            expires_at is not None
            and now >= expires_at
            and store.delete(CATALOGUE_ARTIFACT_KIND, version)
        ):
            deleted.append(version)
    return tuple(sorted(deleted))


def refresh_catalogue_if_due(
    store: ArtifactStore,
    client: TmdbCatalogueClient | None,
    *,
    settings: Settings,
    now: datetime | None = None,
    refresh_before: timedelta = DEFAULT_REFRESH_BEFORE,
    config: CatalogueConfig | None = None,
    force: bool = False,
) -> CatalogueRefreshResult:
    """Refresh the TMDB catalogue only when missing, expiring, expired, or forced.

    Expired catalogue versions are deleted after a fresh check or successful refresh, so
    TMDB-derived catalogue metadata is not retained beyond its configured expiry.
    """
    if refresh_before < timedelta(0):
        raise ValueError("refresh_before must be non-negative")
    current = (
        datetime.now(UTC) if now is None else _require_aware_utc(now, field_name="now")
    )
    manifests = store.list_manifests(CATALOGUE_ARTIFACT_KIND)
    latest = manifests[0] if manifests else None
    if (
        not force
        and latest is not None
        and latest.expires_at is not None
        and current < latest.expires_at
        and latest.expires_at - current > refresh_before
    ):
        pruned = _delete_expired_versions(
            store,
            [(item.version, item.expires_at) for item in manifests],
            current,
        )
        return CatalogueRefreshResult(
            status="fresh",
            version=latest.version,
            expires_at=latest.expires_at,
            film_count=_film_count(latest.metadata),
            previous_version=None,
            pruned_versions=pruned,
        )

    if client is None:
        raise TmdbNotConfiguredError(
            "TMDB is not configured. Set LETTY_TMDB_API_KEY or "
            "LETTY_TMDB_BEARER_TOKEN to refresh the catalogue cache."
        )
    resolved_config = (
        config
        if config is not None
        else catalogue_config_from_settings(settings)
    )
    manifest = build_catalogue_artifact(
        store,
        client,
        config=resolved_config,
        created_at=current,
    )
    if manifest.expires_at is None:
        raise RuntimeError("catalogue artifact must have an expiry timestamp")
    remaining = store.list_manifests(CATALOGUE_ARTIFACT_KIND)
    pruned = _delete_expired_versions(
        store,
        [(item.version, item.expires_at) for item in remaining],
        current,
    )
    return CatalogueRefreshResult(
        status="refreshed",
        version=manifest.version,
        expires_at=manifest.expires_at,
        film_count=_film_count(manifest.metadata),
        previous_version=latest.version if latest is not None else None,
        pruned_versions=pruned,
    )


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Refresh the expiry-limited TMDB catalogue cache when it is missing, expiring, "
            "or expired, and delete expired catalogue versions."
        )
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild the catalogue even if the current version is still fresh",
    )
    parser.add_argument(
        "--refresh-before-days",
        type=int,
        default=DEFAULT_REFRESH_BEFORE.days,
        help="Refresh when the current version expires within this many days (default: 7)",
    )
    parser.add_argument("--max-discover-pages", type=int, default=500)
    parser.add_argument("--vote-floor", type=int, default=50)
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=None,
        help="Artifact root (defaults to LETTY_ARTIFACT_DIR)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    if args.refresh_before_days < 0:
        raise SystemExit("--refresh-before-days must be >= 0")
    settings = Settings()
    if args.artifact_dir is not None:
        settings = settings.model_copy(update={"artifact_dir": args.artifact_dir})
    store = artifact_store_from_settings(settings)
    client = build_tmdb_client(settings)
    try:
        result = refresh_catalogue_if_due(
            store,
            client,
            settings=settings,
            refresh_before=timedelta(days=args.refresh_before_days),
            config=catalogue_config_from_settings(
                settings,
                max_discover_pages=args.max_discover_pages,
                vote_floor=args.vote_floor,
                min_df=args.min_df,
            ),
            force=args.force,
        )
    except TmdbNotConfiguredError as exc:
        raise SystemExit(str(exc)) from exc
    if result.status == "fresh":
        print(
            f"TMDB catalogue cache is fresh: {result.version} "
            f"({result.film_count:,} films, expires {result.expires_at.isoformat()})."
        )
    else:
        previous = result.previous_version or "none"
        print(
            f"Refreshed TMDB catalogue: {result.version} "
            f"({result.film_count:,} films, previous {previous}, "
            f"expires {result.expires_at.isoformat()})."
        )
    if result.pruned_versions:
        print("Deleted expired catalogue versions: " + ", ".join(result.pruned_versions))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
