"""Catalogue configuration, schemas, and canonical artifact payload encoding."""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

import numpy as np
from scipy import sparse

from letty.artifacts.errors import ArtifactIntegrityError
from letty.artifacts.manifest import ArtifactManifest
from letty.config import MAX_TMDB_CACHE_DAYS as MAX_TMDB_CACHE_DAYS
from letty.features import FilmFeatures, FilmFeatureVectorizer
from letty.features.vectorizer import TOKEN_GROUPS
from letty.tmdb import TmdbMovieDetails

CATALOGUE_ARTIFACT_KIND = "tmdb_film_catalogue"
CATALOGUE_SCHEMA_VERSION = "tmdb-catalogue-v1"
FILMS_SCHEMA_VERSION = "tmdb-catalogue-films-v2"
_LEGACY_FILMS_SCHEMA_VERSION = "tmdb-catalogue-films-v1"
EDGES_SCHEMA_VERSION = "tmdb-catalogue-edges-v1"
FILMS_FILENAME = "films.json"
VECTORIZER_FILENAME = "vectorizer.json"
MATRIX_FILENAME = "features.npz"
EDGES_FILENAME = "edges.json"

EdgeKind = Literal["similar", "recommendation"]

_FILM_RECORD_KEYS = frozenset(
    {
        "tmdb_id",
        "title",
        "year",
        "genres",
        "keywords",
        "director",
        "top_cast",
        "collection",
        "runtime",
        "original_language",
        "certification",
        "vote_average",
        "vote_count",
        "poster_path",
    }
)
_LEGACY_FILM_RECORD_KEYS = _FILM_RECORD_KEYS - {"poster_path"}
_EDGE_RECORD_KEYS = frozenset({"source_tmdb_id", "target_tmdb_id", "kind"})


class CatalogueError(RuntimeError):
    """Raised when a catalogue snapshot cannot be built."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


@dataclass(frozen=True)
class CatalogueConfig:
    """Build settings for a TMDB catalogue snapshot."""

    vote_floor: int = 50
    min_df: int = 3
    min_df_by_group: Mapping[str, int] = field(default_factory=dict)
    expiry_days: int = MAX_TMDB_CACHE_DAYS
    max_discover_pages: int = 500
    edge_source_ids: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not _is_int(self.vote_floor) or self.vote_floor < 0:
            raise ValueError("vote_floor must be an integer >= 0")
        if not _is_int(self.min_df) or self.min_df < 0:
            raise ValueError("min_df must be an integer >= 0")
        if not isinstance(self.min_df_by_group, Mapping):
            raise ValueError("min_df_by_group must be a mapping")
        for group, floor in self.min_df_by_group.items():
            if group not in TOKEN_GROUPS:
                raise ValueError(f"unknown feature group: {group}")
            if not _is_int(floor) or floor < 0:
                raise ValueError("min_df_by_group values must be integers >= 0")
        object.__setattr__(self, "min_df_by_group", dict(self.min_df_by_group))
        if not _is_int(self.expiry_days) or not 1 <= self.expiry_days <= MAX_TMDB_CACHE_DAYS:
            raise ValueError(f"expiry_days must be between 1 and {MAX_TMDB_CACHE_DAYS}")
        if not _is_int(self.max_discover_pages) or not 1 <= self.max_discover_pages <= 500:
            raise ValueError("max_discover_pages must be between 1 and 500")
        if self.edge_source_ids is not None:
            if not isinstance(self.edge_source_ids, tuple):
                raise ValueError("edge_source_ids must be a tuple of positive integers")
            for tmdb_id in self.edge_source_ids:
                if not _is_int(tmdb_id) or tmdb_id <= 0:
                    raise ValueError("edge_source_ids must contain positive integers")
            if len(set(self.edge_source_ids)) != len(self.edge_source_ids):
                raise ValueError("edge_source_ids must not contain duplicates")


def default_catalogue_version(created_at: datetime) -> str:
    """Timestamp-based immutable version for a new catalogue build."""
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError("created_at must be timezone-aware")
    stamp = created_at.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"tmdb-{stamp}"


class TmdbCatalogueClient(Protocol):
    """TMDB operations required by the catalogue builder."""

    def discover_movie_ids(
        self, vote_floor: int, *, max_pages: int | None = None
    ) -> list[int]: ...

    def movie_details(self, tmdb_id: int) -> TmdbMovieDetails: ...

    def similar_movie_ids(self, tmdb_id: int) -> list[int]: ...

    def recommendation_movie_ids(self, tmdb_id: int) -> list[int]: ...


@dataclass(frozen=True)
class CandidateEdge:
    """A directed neighbour edge. Edges are candidate sources, never model features."""

    source_tmdb_id: int
    target_tmdb_id: int
    kind: EdgeKind

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_tmdb_id": self.source_tmdb_id,
            "target_tmdb_id": self.target_tmdb_id,
            "kind": self.kind,
        }


@dataclass(frozen=True)
class CatalogueSnapshot:
    """In-memory form of a built catalogue artifact."""

    films: tuple[FilmFeatures, ...]
    vectorizer: FilmFeatureVectorizer
    feature_matrix: sparse.csr_matrix
    edges: tuple[CandidateEdge, ...]
    config: CatalogueConfig


@dataclass(frozen=True)
class LoadedCatalogue:
    """Catalogue artifact loaded from an ``ArtifactStore``."""

    manifest: ArtifactManifest
    films: tuple[FilmFeatures, ...]
    vectorizer: FilmFeatureVectorizer
    feature_matrix: sparse.csr_matrix
    edges: tuple[CandidateEdge, ...]


def film_from_details(details: TmdbMovieDetails) -> FilmFeatures:
    """Keep only feature fields; neighbour lists are deliberately not part of this conversion."""
    return FilmFeatures(
        tmdb_id=details.tmdb_id,
        title=details.title,
        year=details.year,
        genres=details.genres,
        keywords=details.keywords,
        director=details.director,
        top_cast=details.top_cast[:5],
        collection=details.collection,
        runtime=details.runtime,
        original_language=details.original_language,
        certification=details.certification,
        vote_average=details.vote_average,
        vote_count=details.vote_count,
        poster_path=details.poster_path,
    )


def canonical_json_bytes(payload: Any) -> bytes:
    text = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return (text + "\n").encode("utf-8")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"JSON must not contain {value}")


def parse_json_bytes(data: bytes, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(data.decode("utf-8"), parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ArtifactIntegrityError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ArtifactIntegrityError(f"{label} must be a JSON object")
    return payload


def encode_films(films: Sequence[FilmFeatures]) -> bytes:
    return canonical_json_bytes(
        {
            "schema_version": FILMS_SCHEMA_VERSION,
            "films": [film.to_dict() for film in films],
        }
    )


def decode_films(payload: dict[str, Any]) -> tuple[FilmFeatures, ...]:
    schema_version = payload.get("schema_version")
    if schema_version not in {FILMS_SCHEMA_VERSION, _LEGACY_FILMS_SCHEMA_VERSION}:
        raise ArtifactIntegrityError("films payload has an unexpected schema_version")
    record_keys = (
        _LEGACY_FILM_RECORD_KEYS
        if schema_version == _LEGACY_FILMS_SCHEMA_VERSION
        else _FILM_RECORD_KEYS
    )
    raw_films = payload.get("films")
    if not isinstance(raw_films, list) or not raw_films:
        raise ArtifactIntegrityError("films payload must contain a non-empty films list")
    films: list[FilmFeatures] = []
    seen: set[int] = set()
    previous_id = 0
    for index, item in enumerate(raw_films):
        if not isinstance(item, dict):
            raise ArtifactIntegrityError(f"film record {index} must be an object")
        unknown = set(item) - record_keys
        if unknown:
            raise ArtifactIntegrityError(
                f"film record {index} has unexpected fields: {', '.join(sorted(unknown))}"
            )
        missing = record_keys - set(item)
        if missing:
            raise ArtifactIntegrityError(
                f"film record {index} is missing fields: {', '.join(sorted(missing))}"
            )
        try:
            film = FilmFeatures.from_dict(item)
        except (KeyError, TypeError, ValueError) as exc:
            raise ArtifactIntegrityError(f"film record {index} is invalid: {exc}") from exc
        if isinstance(item.get("tmdb_id"), bool) or film.tmdb_id <= 0:
            raise ArtifactIntegrityError(f"film record {index} has an invalid tmdb_id")
        if film.tmdb_id in seen:
            raise ArtifactIntegrityError(f"duplicate tmdb_id in catalogue: {film.tmdb_id}")
        if film.tmdb_id < previous_id:
            raise ArtifactIntegrityError("films payload must be sorted by tmdb_id")
        if not film.title.strip():
            raise ArtifactIntegrityError(f"film record {index} has an empty title")
        seen.add(film.tmdb_id)
        previous_id = film.tmdb_id
        films.append(film)
    return tuple(films)


def encode_edges(edges: Sequence[CandidateEdge]) -> bytes:
    return canonical_json_bytes(
        {
            "schema_version": EDGES_SCHEMA_VERSION,
            "edges": [edge.to_dict() for edge in edges],
        }
    )


def decode_edges(payload: dict[str, Any]) -> tuple[CandidateEdge, ...]:
    if payload.get("schema_version") != EDGES_SCHEMA_VERSION:
        raise ArtifactIntegrityError("edges payload has an unexpected schema_version")
    raw_edges = payload.get("edges")
    if not isinstance(raw_edges, list):
        raise ArtifactIntegrityError("edges payload must contain an edges list")
    edges: list[CandidateEdge] = []
    previous_key: tuple[int, int, str] | None = None
    for index, item in enumerate(raw_edges):
        if not isinstance(item, dict) or set(item) != _EDGE_RECORD_KEYS:
            raise ArtifactIntegrityError(f"edge record {index} has invalid fields")
        source = _positive_int(item.get("source_tmdb_id"))
        target = _positive_int(item.get("target_tmdb_id"))
        raw_kind = item.get("kind")
        if raw_kind == "similar":
            kind: EdgeKind = "similar"
        elif raw_kind == "recommendation":
            kind = "recommendation"
        else:
            raise ArtifactIntegrityError(f"edge record {index} has an invalid kind")
        if source is None or target is None or source == target:
            raise ArtifactIntegrityError(f"edge record {index} is invalid")
        key = (source, target, kind)
        if previous_key is not None and key <= previous_key:
            raise ArtifactIntegrityError("edges payload must be sorted and unique")
        previous_key = key
        edges.append(CandidateEdge(source_tmdb_id=source, target_tmdb_id=target, kind=kind))
    return tuple(edges)


def encode_vectorizer(vectorizer: FilmFeatureVectorizer) -> bytes:
    return canonical_json_bytes(vectorizer.to_state())


def decode_vectorizer(payload: dict[str, Any]) -> FilmFeatureVectorizer:
    try:
        return FilmFeatureVectorizer.from_state(payload)
    except ValueError as exc:
        raise ArtifactIntegrityError(f"vectorizer payload is invalid: {exc}") from exc


def encode_feature_matrix(matrix: sparse.csr_matrix) -> bytes:
    buffer = io.BytesIO()
    sparse.save_npz(buffer, matrix, compressed=True)
    return buffer.getvalue()


def decode_feature_matrix(data: bytes) -> sparse.csr_matrix:
    try:
        loaded = sparse.load_npz(io.BytesIO(data))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, TypeError) as exc:
        raise ArtifactIntegrityError(f"feature matrix payload is invalid: {exc}") from exc
    if not sparse.issparse(loaded):
        raise ArtifactIntegrityError("feature matrix payload is not a sparse matrix")
    if loaded.dtype.kind != "f":
        raise ArtifactIntegrityError("feature matrix must have a floating-point dtype")
    matrix = loaded.tocsr()
    if not np.isfinite(matrix.data).all():
        raise ArtifactIntegrityError("feature matrix contains non-finite values")
    return matrix
