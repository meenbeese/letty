"""Build, publish, and load versioned TMDB film catalogue artifacts."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from letty.artifacts.errors import ArtifactExpiredError, ArtifactIntegrityError
from letty.artifacts.manifest import ArtifactManifest
from letty.artifacts.store import ArtifactStore
from letty.catalogue.models import (
    CATALOGUE_ARTIFACT_KIND,
    CATALOGUE_SCHEMA_VERSION,
    EDGES_FILENAME,
    FILMS_FILENAME,
    MATRIX_FILENAME,
    MAX_TMDB_CACHE_DAYS,
    VECTORIZER_FILENAME,
    CandidateEdge,
    CatalogueConfig,
    CatalogueError,
    CatalogueSnapshot,
    EdgeKind,
    LoadedCatalogue,
    TmdbCatalogueClient,
    decode_edges,
    decode_feature_matrix,
    decode_films,
    decode_vectorizer,
    default_catalogue_version,
    encode_edges,
    encode_feature_matrix,
    encode_films,
    encode_vectorizer,
    film_from_details,
    parse_json_bytes,
)
from letty.features import FilmFeatures, FilmFeatureVectorizer
from letty.tmdb import TmdbNotFoundError

logger = logging.getLogger(__name__)


def _require_aware_utc(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


def _candidate_edge(source: int, target: object, kind: EdgeKind) -> CandidateEdge | None:
    if (
        isinstance(target, bool)
        or not isinstance(target, int)
        or target <= 0
        or target == source
    ):
        return None
    return CandidateEdge(source_tmdb_id=source, target_tmdb_id=target, kind=kind)


def build_catalogue_snapshot(
    client: TmdbCatalogueClient,
    *,
    config: CatalogueConfig | None = None,
) -> CatalogueSnapshot:
    """Fetch catalogue metadata and build the feature matrix.

    Neighbour IDs are fetched only after the feature vectorizer is fitted and are stored as
    separate candidate edges, so they cannot enter film features or the matrix.
    """
    resolved = config if config is not None else CatalogueConfig()
    discovered = client.discover_movie_ids(
        resolved.vote_floor, max_pages=resolved.max_discover_pages
    )
    ids = sorted(
        {
            tmdb_id
            for tmdb_id in discovered
            if not isinstance(tmdb_id, bool) and isinstance(tmdb_id, int) and tmdb_id > 0
        }
    )
    if not ids:
        raise CatalogueError("TMDB discover returned no films for the configured vote floor")

    films: list[FilmFeatures] = []
    for tmdb_id in ids:
        try:
            details = client.movie_details(tmdb_id)
        except TmdbNotFoundError:
            logger.warning("Skipping TMDB movie %s: the details endpoint returned 404", tmdb_id)
            continue
        if details.tmdb_id != tmdb_id:
            raise CatalogueError(
                f"TMDB details returned id {details.tmdb_id} for requested id {tmdb_id}"
            )
        if details.vote_count is None or details.vote_count < resolved.vote_floor:
            continue
        if not details.title.strip():
            raise CatalogueError(f"TMDB details for {tmdb_id} has an empty title")
        films.append(film_from_details(details))
    if not films:
        raise CatalogueError("no films remain after applying the vote floor")

    films_tuple = tuple(films)
    vectorizer = FilmFeatureVectorizer(
        min_df=resolved.min_df,
        min_df_by_group=dict(resolved.min_df_by_group),
    )
    matrix = vectorizer.fit_transform(list(films_tuple))

    film_ids = {film.tmdb_id for film in films_tuple}
    if resolved.edge_source_ids is None:
        edge_sources = sorted(film_ids)
    else:
        unknown = sorted(set(resolved.edge_source_ids) - film_ids)
        if unknown:
            preview = ", ".join(str(item) for item in unknown[:5])
            raise CatalogueError(
                f"edge_source_ids contains films not in the catalogue: {preview}"
            )
        edge_sources = sorted(resolved.edge_source_ids)

    edges: set[CandidateEdge] = set()
    for source in edge_sources:
        for target in client.similar_movie_ids(source):
            edge = _candidate_edge(source, target, "similar")
            if edge is not None:
                edges.add(edge)
        for target in client.recommendation_movie_ids(source):
            edge = _candidate_edge(source, target, "recommendation")
            if edge is not None:
                edges.add(edge)
    ordered_edges = tuple(
        sorted(edges, key=lambda edge: (edge.source_tmdb_id, edge.target_tmdb_id, edge.kind))
    )

    return CatalogueSnapshot(
        films=films_tuple,
        vectorizer=vectorizer,
        feature_matrix=matrix,
        edges=ordered_edges,
        config=resolved,
    )


def _validate_snapshot(snapshot: CatalogueSnapshot) -> None:
    if not snapshot.films:
        raise ValueError("catalogue snapshot must contain at least one film")
    vote_floor = snapshot.config.vote_floor
    for film in snapshot.films:
        if isinstance(film.tmdb_id, bool) or film.tmdb_id <= 0:
            raise ValueError("catalogue films must have positive tmdb_ids")
        if not film.title.strip():
            raise ValueError(f"catalogue film {film.tmdb_id} has an empty title")
        if film.vote_count is None or film.vote_count < vote_floor:
            raise ValueError(
                f"catalogue film {film.tmdb_id} violates the vote floor {vote_floor}"
            )
    film_ids = [film.tmdb_id for film in snapshot.films]
    if film_ids != sorted(set(film_ids)):
        raise ValueError("catalogue films must be sorted with unique tmdb_ids")
    edge_keys: list[tuple[int, int, str]] = []
    for edge in snapshot.edges:
        if (
            isinstance(edge.source_tmdb_id, bool)
            or not isinstance(edge.source_tmdb_id, int)
            or edge.source_tmdb_id <= 0
            or isinstance(edge.target_tmdb_id, bool)
            or not isinstance(edge.target_tmdb_id, int)
            or edge.target_tmdb_id <= 0
            or edge.source_tmdb_id == edge.target_tmdb_id
            or edge.kind not in {"similar", "recommendation"}
        ):
            raise ValueError("catalogue edge is invalid")
        edge_keys.append((edge.source_tmdb_id, edge.target_tmdb_id, edge.kind))
    if edge_keys != sorted(set(edge_keys)):
        raise ValueError("catalogue edges must be sorted and unique")
    matrix = snapshot.feature_matrix
    if matrix.shape != (len(snapshot.films), snapshot.vectorizer.n_features):
        raise ValueError("feature matrix shape does not match films and vectorizer")
    if matrix.dtype.kind != "f":
        raise ValueError("feature matrix must have a floating-point dtype")
    if not np.isfinite(matrix.data).all():
        raise ValueError("feature matrix contains non-finite values")


def _metadata(snapshot: CatalogueSnapshot) -> dict[str, Any]:
    config = snapshot.config
    return {
        "schema_version": CATALOGUE_SCHEMA_VERSION,
        "source": "tmdb",
        "vote_floor": config.vote_floor,
        "film_count": len(snapshot.films),
        "edge_count": len(snapshot.edges),
        "n_features": snapshot.vectorizer.n_features,
        "vectorizer_version": snapshot.vectorizer.version,
        "min_df": config.min_df,
        "min_df_by_group": dict(config.min_df_by_group),
        "max_discover_pages": config.max_discover_pages,
        "tmdb_cache_days": config.expiry_days,
    }


def publish_catalogue_artifact(
    store: ArtifactStore,
    snapshot: CatalogueSnapshot,
    *,
    version: str | None = None,
    created_at: datetime | None = None,
) -> ArtifactManifest:
    """Publish a built snapshot as an immutable, expiry-limited artifact version."""
    _validate_snapshot(snapshot)
    created = (
        datetime.now(UTC)
        if created_at is None
        else _require_aware_utc(created_at, field_name="created_at")
    )
    expires_at = created + timedelta(days=snapshot.config.expiry_days)
    resolved_version = version if version is not None else default_catalogue_version(created)
    files = {
        FILMS_FILENAME: encode_films(snapshot.films),
        VECTORIZER_FILENAME: encode_vectorizer(snapshot.vectorizer),
        MATRIX_FILENAME: encode_feature_matrix(snapshot.feature_matrix),
        EDGES_FILENAME: encode_edges(snapshot.edges),
    }
    return store.publish(
        kind=CATALOGUE_ARTIFACT_KIND,
        version=resolved_version,
        files=files,
        metadata=_metadata(snapshot),
        media_types={
            FILMS_FILENAME: "application/json",
            VECTORIZER_FILENAME: "application/json",
            MATRIX_FILENAME: "application/octet-stream",
            EDGES_FILENAME: "application/json",
        },
        created_at=created,
        expires_at=expires_at,
    )


def build_catalogue_artifact(
    store: ArtifactStore,
    client: TmdbCatalogueClient,
    *,
    config: CatalogueConfig | None = None,
    version: str | None = None,
    created_at: datetime | None = None,
) -> ArtifactManifest:
    """Fetch TMDB catalogue data, fit the feature encoder, and publish a new version."""
    snapshot = build_catalogue_snapshot(client, config=config)
    return publish_catalogue_artifact(
        store,
        snapshot,
        version=version,
        created_at=created_at,
    )


def _metadata_int(metadata: Mapping[str, Any], key: str) -> int:
    value = metadata.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ArtifactIntegrityError(f"catalogue manifest has an invalid {key}")
    return value


def load_catalogue_artifact(
    store: ArtifactStore,
    *,
    version: str | None = None,
    now: datetime | None = None,
) -> LoadedCatalogue:
    """Load and verify the newest unexpired catalogue, or a specific version if given."""
    if version is None:
        manifest = store.resolve(CATALOGUE_ARTIFACT_KIND, now=now)
    else:
        manifest = store.get_manifest(CATALOGUE_ARTIFACT_KIND, version)
        current = datetime.now(UTC) if now is None else _require_aware_utc(now, field_name="now")
        if manifest.is_expired(current):
            raise ArtifactExpiredError(
                f"artifact {CATALOGUE_ARTIFACT_KIND!r} version {version!r} is expired"
            )

    metadata = manifest.metadata
    if metadata.get("schema_version") != CATALOGUE_SCHEMA_VERSION:
        raise ArtifactIntegrityError("catalogue manifest has an unexpected schema_version")
    if manifest.expires_at is None:
        raise ArtifactIntegrityError("catalogue artifact must have an expiry timestamp")
    if manifest.expires_at - manifest.created_at > timedelta(days=MAX_TMDB_CACHE_DAYS):
        raise ArtifactIntegrityError("catalogue artifact expiry exceeds the TMDB cache limit")

    expected_files = {FILMS_FILENAME, VECTORIZER_FILENAME, MATRIX_FILENAME, EDGES_FILENAME}
    actual_files = {entry.path for entry in manifest.files}
    if actual_files != expected_files:
        raise ArtifactIntegrityError(
            "catalogue artifact must contain exactly: " + ", ".join(sorted(expected_files))
        )

    stored_version = manifest.version
    films = decode_films(
        parse_json_bytes(
            store.read_bytes(CATALOGUE_ARTIFACT_KIND, stored_version, FILMS_FILENAME),
            label=FILMS_FILENAME,
        )
    )
    vectorizer = decode_vectorizer(
        parse_json_bytes(
            store.read_bytes(CATALOGUE_ARTIFACT_KIND, stored_version, VECTORIZER_FILENAME),
            label=VECTORIZER_FILENAME,
        )
    )
    matrix = decode_feature_matrix(
        store.read_bytes(CATALOGUE_ARTIFACT_KIND, stored_version, MATRIX_FILENAME)
    )
    edges = decode_edges(
        parse_json_bytes(
            store.read_bytes(CATALOGUE_ARTIFACT_KIND, stored_version, EDGES_FILENAME),
            label=EDGES_FILENAME,
        )
    )

    if _metadata_int(metadata, "film_count") != len(films):
        raise ArtifactIntegrityError("catalogue manifest film_count does not match films payload")
    if _metadata_int(metadata, "edge_count") != len(edges):
        raise ArtifactIntegrityError("catalogue manifest edge_count does not match edges payload")
    if matrix.shape != (len(films), vectorizer.n_features):
        raise ArtifactIntegrityError(
            f"feature matrix shape {matrix.shape} does not match "
            f"({len(films)}, {vectorizer.n_features})"
        )
    if _metadata_int(metadata, "n_features") != vectorizer.n_features:
        raise ArtifactIntegrityError("catalogue manifest n_features does not match vectorizer")
    if metadata.get("vectorizer_version") != vectorizer.version:
        raise ArtifactIntegrityError(
            "catalogue manifest vectorizer_version does not match vectorizer payload"
        )
    vote_floor = _metadata_int(metadata, "vote_floor")
    for film in films:
        if film.vote_count is None or film.vote_count < vote_floor:
            raise ArtifactIntegrityError(
                f"film {film.tmdb_id} violates the catalogue vote floor {vote_floor}"
            )

    return LoadedCatalogue(
        manifest=manifest,
        films=films,
        vectorizer=vectorizer,
        feature_matrix=matrix,
        edges=edges,
    )
