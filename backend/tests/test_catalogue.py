from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from scipy import sparse

from letty.artifacts import (
    ArtifactAlreadyExistsError,
    ArtifactExpiredError,
    ArtifactIntegrityError,
    FileSystemArtifactStore,
)
from letty.catalogue import (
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
    build_catalogue_artifact,
    build_catalogue_snapshot,
    load_catalogue_artifact,
    publish_catalogue_artifact,
)
from letty.features import FilmFeatures
from letty.tmdb import TmdbMovieDetails, TmdbNotFoundError

CREATED = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
LOAD_NOW = CREATED + timedelta(days=1)
EXPIRES = CREATED + timedelta(days=MAX_TMDB_CACHE_DAYS)


def _details(
    tmdb_id: int,
    title: str,
    *,
    year: int = 2010,
    genres: tuple[str, ...] = ("Drama",),
    keywords: tuple[str, ...] = ("theme",),
    director: str | None = "Dir A",
    top_cast: tuple[str, ...] = ("Actor A",),
    collection: str | None = None,
    runtime: int | None = 110,
    original_language: str | None = "en",
    certification: str | None = "PG-13",
    vote_average: float | None = 7.5,
    vote_count: int | None = 1000,
    poster_path: str | None = "/sample-poster.jpg",
    overview: str | None = None,
) -> TmdbMovieDetails:
    return TmdbMovieDetails(
        tmdb_id=tmdb_id,
        title=title,
        original_title=title,
        year=year,
        genres=genres,
        keywords=keywords,
        director=director,
        top_cast=top_cast,
        collection=collection,
        runtime=runtime,
        original_language=original_language,
        certification=certification,
        vote_average=vote_average,
        vote_count=vote_count,
        poster_path=poster_path,
        overview=overview,
    )


def _catalogue_films() -> list[TmdbMovieDetails]:
    return [
        _details(
            1,
            "Alpha",
            year=2010,
            genres=("Sci-Fi", "Thriller"),
            keywords=("dream", "heist"),
            director="Dir A",
            top_cast=("Actor A", "Actor B"),
            collection="Saga",
            runtime=148,
            vote_average=8.4,
            vote_count=5000,
        ),
        _details(
            2,
            "Beta",
            year=2014,
            genres=("Sci-Fi", "Drama"),
            keywords=("dream",),
            director="Dir A",
            top_cast=("Actor B",),
            runtime=169,
            vote_average=8.0,
            vote_count=3000,
        ),
        _details(
            3,
            "Gamma",
            year=2008,
            genres=("Action", "Drama"),
            keywords=("war",),
            director="Dir B",
            top_cast=("Actor A",),
            collection="Saga",
            runtime=150,
            certification="R",
            vote_average=7.5,
            vote_count=2000,
        ),
        _details(
            4,
            "Delta",
            year=2020,
            genres=("Drama",),
            keywords=("theme",),
            director="Dir C",
            top_cast=("Actor C",),
            runtime=95,
            original_language="fr",
            certification=None,
            vote_average=6.5,
            vote_count=200,
        ),
    ]


class FakeCatalogueClient:
    def __init__(
        self,
        films: list[TmdbMovieDetails],
        *,
        similar: dict[int, list[int]] | None = None,
        recommendations: dict[int, list[int]] | None = None,
        extra_discovered_ids: list[int] | None = None,
        missing_details: set[int] | None = None,
    ) -> None:
        self.films = films
        self.similar = similar or {}
        self.recommendations = recommendations or {}
        self.extra_discovered_ids = extra_discovered_ids or []
        self.missing_details = missing_details or set()
        self.discover_calls: list[tuple[int, int | None]] = []
        self.detail_calls: list[int] = []
        self.similar_calls: list[int] = []
        self.recommendation_calls: list[int] = []

    def discover_movie_ids(self, vote_floor: int, *, max_pages: int | None = None) -> list[int]:
        self.discover_calls.append((vote_floor, max_pages))
        return [film.tmdb_id for film in self.films] + self.extra_discovered_ids

    def movie_details(self, tmdb_id: int) -> TmdbMovieDetails:
        self.detail_calls.append(tmdb_id)
        if tmdb_id in self.missing_details:
            raise TmdbNotFoundError(f"TMDB resource not found: /movie/{tmdb_id}")
        for film in self.films:
            if film.tmdb_id == tmdb_id:
                return film
        raise AssertionError(f"unexpected detail request for {tmdb_id}")

    def similar_movie_ids(self, tmdb_id: int) -> list[int]:
        self.similar_calls.append(tmdb_id)
        return list(self.similar.get(tmdb_id, []))

    def recommendation_movie_ids(self, tmdb_id: int) -> list[int]:
        self.recommendation_calls.append(tmdb_id)
        return list(self.recommendations.get(tmdb_id, []))


@pytest.fixture
def store(tmp_path: Path) -> FileSystemArtifactStore:
    return FileSystemArtifactStore(tmp_path / "artifacts")


def _artifact_files(
    store: FileSystemArtifactStore, version: str
) -> tuple[Any, dict[str, bytes]]:
    manifest = store.get_manifest(CATALOGUE_ARTIFACT_KIND, version)
    files = {
        entry.path: store.read_bytes(CATALOGUE_ARTIFACT_KIND, version, entry.path)
        for entry in manifest.files
    }
    return manifest, files


def test_build_publish_and_load_catalogue_artifact(store: FileSystemArtifactStore) -> None:
    client = FakeCatalogueClient(
        _catalogue_films(),
        similar={1: [2, 3, 3, 1], 2: [3]},
        recommendations={1: [4, 999], 3: [999]},
    )
    config = CatalogueConfig(vote_floor=50, min_df=2, min_df_by_group={"cast": 1})
    manifest = build_catalogue_artifact(
        store,
        client,
        config=config,
        version="tmdb-test-1",
        created_at=CREATED,
    )

    assert manifest.kind == CATALOGUE_ARTIFACT_KIND
    assert manifest.version == "tmdb-test-1"
    assert manifest.created_at == CREATED
    assert manifest.expires_at == EXPIRES
    assert manifest.metadata["schema_version"] == CATALOGUE_SCHEMA_VERSION
    assert manifest.metadata["film_count"] == 4
    assert manifest.metadata["edge_count"] == 6
    assert manifest.metadata["vote_floor"] == 50
    assert manifest.metadata["min_df"] == 2
    assert manifest.metadata["min_df_by_group"] == {"cast": 1}
    assert manifest.metadata["tmdb_cache_days"] == 180
    assert {entry.path for entry in manifest.files} == {
        FILMS_FILENAME,
        VECTORIZER_FILENAME,
        MATRIX_FILENAME,
        EDGES_FILENAME,
    }

    assert client.discover_calls == [(50, 500)]
    assert client.detail_calls == [1, 2, 3, 4]
    assert client.similar_calls == [1, 2, 3, 4]
    assert client.recommendation_calls == [1, 2, 3, 4]

    loaded = load_catalogue_artifact(store, now=LOAD_NOW)
    assert loaded.manifest.version == "tmdb-test-1"
    assert [film.tmdb_id for film in loaded.films] == [1, 2, 3, 4]
    assert loaded.films[0].title == "Alpha"
    assert loaded.films[0].genres == ("Sci-Fi", "Thriller")
    assert loaded.films[0].keywords == ("dream", "heist")
    assert loaded.films[0].director == "Dir A"
    assert loaded.films[0].top_cast == ("Actor A", "Actor B")
    assert loaded.films[0].collection == "Saga"
    assert loaded.films[0].runtime == 148
    assert loaded.films[0].vote_average == 8.4
    assert loaded.films[0].vote_count == 5000
    assert loaded.films[0].poster_path == "/sample-poster.jpg"
    assert loaded.vectorizer.version == manifest.metadata["vectorizer_version"]
    assert loaded.vectorizer.n_features == manifest.metadata["n_features"]

    expected_matrix = loaded.vectorizer.transform(list(loaded.films))
    assert sparse.isspmatrix_csr(loaded.feature_matrix)
    assert loaded.feature_matrix.shape == expected_matrix.shape
    assert loaded.feature_matrix.shape == (4, loaded.vectorizer.n_features)
    assert (loaded.feature_matrix - expected_matrix).nnz == 0
    assert loaded.edges == (
        CandidateEdge(1, 2, "similar"),
        CandidateEdge(1, 3, "similar"),
        CandidateEdge(1, 4, "recommendation"),
        CandidateEdge(1, 999, "recommendation"),
        CandidateEdge(2, 3, "similar"),
        CandidateEdge(3, 999, "recommendation"),
    )


def test_catalogue_build_skips_tmdb_movies_removed_after_discovery(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = FakeCatalogueClient(_catalogue_films(), missing_details={1})
    snapshot = build_catalogue_snapshot(
        client,
        config=CatalogueConfig(edge_source_ids=()),
    )

    assert [film.tmdb_id for film in snapshot.films] == [2, 3, 4]
    assert "Skipping TMDB movie 1" in caplog.text


def test_neighbour_lists_never_enter_films_vectorizer_or_features(
    store: FileSystemArtifactStore,
) -> None:
    films = _catalogue_films()
    config = CatalogueConfig(min_df=2)
    first_client = FakeCatalogueClient(
        films,
        similar={1: [2], 2: [1]},
        recommendations={3: [4]},
    )
    second_client = FakeCatalogueClient(
        films,
        similar={1: [3, 4], 2: [3]},
        recommendations={1: [999], 4: [1]},
    )
    first = build_catalogue_artifact(
        store, first_client, config=config, version="v1", created_at=CREATED
    )
    second = build_catalogue_artifact(
        store, second_client, config=config, version="v2", created_at=CREATED
    )
    assert first.metadata["film_count"] == second.metadata["film_count"] == len(films)

    first_files = {
        entry.path: store.read_bytes(CATALOGUE_ARTIFACT_KIND, "v1", entry.path)
        for entry in first.files
    }
    second_files = {
        entry.path: store.read_bytes(CATALOGUE_ARTIFACT_KIND, "v2", entry.path)
        for entry in second.files
    }
    assert first_files[FILMS_FILENAME] == second_files[FILMS_FILENAME]
    assert first_files[VECTORIZER_FILENAME] == second_files[VECTORIZER_FILENAME]
    assert first_files[EDGES_FILENAME] != second_files[EDGES_FILENAME]

    loaded_first = load_catalogue_artifact(store, version="v1", now=LOAD_NOW)
    loaded_second = load_catalogue_artifact(store, version="v2", now=LOAD_NOW)
    assert loaded_first.vectorizer.version == loaded_second.vectorizer.version
    assert (loaded_first.feature_matrix - loaded_second.feature_matrix).nnz == 0
    assert loaded_first.edges != loaded_second.edges

    films_payload = json.loads(first_files[FILMS_FILENAME])
    record_keys = set().union(*(record.keys() for record in films_payload["films"]))
    assert record_keys == {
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
        "overview",
    }
    assert not any(
        "similar" in key or "recommend" in key or "neighbour" in key
        for key in record_keys
    )


def test_build_snapshot_does_not_request_neighbours_for_filtered_films(
    store: FileSystemArtifactStore,
) -> None:
    films = [
        _details(1, "Keep", vote_count=50),
        _details(2, "Too Few", vote_count=49),
        _details(3, "Missing Votes", vote_count=None),
        _details(4, "Also Keep", vote_count=500),
    ]
    client = FakeCatalogueClient(films)
    manifest = build_catalogue_artifact(
        store, client, version="v1", created_at=CREATED
    )
    loaded = load_catalogue_artifact(store, version="v1", now=LOAD_NOW)
    assert [film.tmdb_id for film in loaded.films] == [1, 4]
    assert manifest.metadata["film_count"] == 2
    assert client.similar_calls == [1, 4]
    assert client.recommendation_calls == [1, 4]

    with pytest.raises(CatalogueError, match="vote floor"):
        build_catalogue_snapshot(FakeCatalogueClient([_details(2, "Too Few", vote_count=10)]))
    with pytest.raises(CatalogueError, match="discover"):
        build_catalogue_snapshot(FakeCatalogueClient([]))


def test_build_snapshot_rejects_mismatched_detail_id() -> None:
    class MismatchClient(FakeCatalogueClient):
        def movie_details(self, tmdb_id: int) -> TmdbMovieDetails:
            return _details(tmdb_id + 1, "Wrong Film")

    with pytest.raises(CatalogueError, match="returned id"):
        build_catalogue_snapshot(MismatchClient([_details(1, "Alpha")]))


def test_edge_source_ids_restrict_edge_fetches_and_validate_membership() -> None:
    client = FakeCatalogueClient(
        _catalogue_films(),
        similar={1: [2], 2: [3]},
        recommendations={1: [4], 2: [4]},
    )
    snapshot = build_catalogue_snapshot(
        client,
        config=CatalogueConfig(min_df=2, edge_source_ids=(1,)),
    )
    assert snapshot.edges == (
        CandidateEdge(1, 2, "similar"),
        CandidateEdge(1, 4, "recommendation"),
    )
    assert client.similar_calls == [1]
    assert client.recommendation_calls == [1]

    with pytest.raises(CatalogueError, match="not in the catalogue"):
        build_catalogue_snapshot(
            FakeCatalogueClient(_catalogue_films()),
            config=CatalogueConfig(edge_source_ids=(99,)),
        )


def test_frequency_floor_configuration_is_applied_and_persisted(
    store: FileSystemArtifactStore,
) -> None:
    client = FakeCatalogueClient(_catalogue_films())
    config = CatalogueConfig(min_df=2, min_df_by_group={"cast": 1, "keyword": 1})
    manifest = build_catalogue_artifact(
        store, client, config=config, version="v1", created_at=CREATED
    )
    loaded = load_catalogue_artifact(store, version="v1", now=LOAD_NOW)
    names = set(loaded.vectorizer.feature_names)

    # Genres use min_df=2: Sci-Fi (2 films) survives, one-off Action is dropped.
    assert "genre:Sci-Fi" in names
    assert "genre:Drama" in names
    assert "genre:Action" not in names
    # Per-group overrides keep one-off cast and keyword values.
    assert "cast:Actor C" in names
    assert "keyword:war" in names
    assert "keyword:heist" in names
    assert loaded.vectorizer.min_df == 2
    assert loaded.vectorizer.min_df_by_group == {"cast": 1, "keyword": 1}
    assert manifest.metadata["min_df"] == 2
    assert manifest.metadata["min_df_by_group"] == {"cast": 1, "keyword": 1}

    unseen = FilmFeatures(
        tmdb_id=999,
        title="Unseen",
        year=2010,
        genres=("Sci-Fi",),
        keywords=("dream",),
        director="Dir A",
        top_cast=("Actor A",),
        runtime=148,
        original_language="en",
        certification="PG-13",
        vote_average=8.4,
        vote_count=3000,
    )
    row = loaded.vectorizer.transform([unseen]).toarray()[0]
    assert row[loaded.vectorizer.feature_names.index("genre:Sci-Fi")] == 1.0


def test_rebuild_creates_new_immutable_version_and_rejects_duplicate(
    store: FileSystemArtifactStore,
) -> None:
    client = FakeCatalogueClient(_catalogue_films())
    config = CatalogueConfig(min_df=2)
    first = build_catalogue_artifact(
        store, client, config=config, created_at=CREATED
    )
    second = build_catalogue_artifact(
        store,
        client,
        config=config,
        created_at=CREATED + timedelta(seconds=1),
    )
    assert first.version == "tmdb-20260101T120000Z"
    assert second.version == "tmdb-20260101T120001Z"
    assert first.version != second.version
    assert store.resolve(CATALOGUE_ARTIFACT_KIND, now=LOAD_NOW).version == second.version
    assert len(store.list_manifests(CATALOGUE_ARTIFACT_KIND)) == 2

    snapshot = build_catalogue_snapshot(client, config=config)
    with pytest.raises(ArtifactAlreadyExistsError):
        publish_catalogue_artifact(
            store,
            snapshot,
            version=first.version,
            created_at=CREATED,
        )
    assert (
        load_catalogue_artifact(store, version=first.version, now=LOAD_NOW).manifest.version
        == first.version
    )


def test_expiry_is_enforced_and_limited_to_six_months(
    store: FileSystemArtifactStore,
) -> None:
    client = FakeCatalogueClient(_catalogue_films())
    manifest = build_catalogue_artifact(
        store,
        client,
        config=CatalogueConfig(min_df=2, expiry_days=180),
        version="v1",
        created_at=CREATED,
    )
    assert manifest.expires_at == CREATED + timedelta(days=MAX_TMDB_CACHE_DAYS)
    assert (
        load_catalogue_artifact(store, now=CREATED + timedelta(days=179, hours=23)).manifest.version
        == "v1"
    )
    expired_at = CREATED + timedelta(days=180)
    with pytest.raises(ArtifactExpiredError):
        load_catalogue_artifact(store, now=expired_at)
    with pytest.raises(ArtifactExpiredError):
        load_catalogue_artifact(store, version="v1", now=expired_at)
    assert (
        load_catalogue_artifact(store, version="v1", now=CREATED + timedelta(days=1))
        .manifest.version
        == "v1"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vote_floor": -1},
        {"vote_floor": True},
        {"min_df": -1},
        {"min_df": True},
        {"min_df_by_group": {"bogus": 1}},
        {"min_df_by_group": {"cast": -1}},
        {"expiry_days": 181},
        {"expiry_days": 0},
        {"expiry_days": True},
        {"max_discover_pages": 0},
        {"max_discover_pages": 501},
        {"edge_source_ids": [1]},
        {"edge_source_ids": (0,)},
        {"edge_source_ids": (1, 1)},
    ],
)
def test_catalogue_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        CatalogueConfig(**kwargs)


def test_publish_validates_snapshot_contents(store: FileSystemArtifactStore) -> None:
    snapshot = build_catalogue_snapshot(
        FakeCatalogueClient(_catalogue_films()), config=CatalogueConfig(min_df=2)
    )
    bad_matrix = replace(snapshot, feature_matrix=snapshot.feature_matrix[:1])
    with pytest.raises(ValueError, match="shape"):
        publish_catalogue_artifact(store, bad_matrix, version="bad", created_at=CREATED)

    unsorted_edges = (
        CandidateEdge(2, 3, "similar"),
        CandidateEdge(1, 2, "similar"),
    )
    bad_edges = replace(snapshot, edges=unsorted_edges)
    with pytest.raises(ValueError, match="edges"):
        publish_catalogue_artifact(store, bad_edges, version="bad", created_at=CREATED)

    low_vote_films = (
        replace(snapshot.films[0], vote_count=1),
        *snapshot.films[1:],
    )
    bad_votes = replace(snapshot, films=low_vote_films)
    with pytest.raises(ValueError, match="vote floor"):
        publish_catalogue_artifact(store, bad_votes, version="bad", created_at=CREATED)

    assert store.list_manifests(CATALOGUE_ARTIFACT_KIND) == []


def test_loader_rejects_malformed_or_policy_violating_artifacts(
    store: FileSystemArtifactStore,
) -> None:
    client = FakeCatalogueClient(_catalogue_films())
    manifest = build_catalogue_artifact(
        store,
        client,
        config=CatalogueConfig(min_df=2),
        version="valid",
        created_at=CREATED,
    )
    original_manifest, files = _artifact_files(store, "valid")
    assert original_manifest == manifest

    missing_edge_files = {k: v for k, v in files.items() if k != EDGES_FILENAME}
    store.publish(
        kind=CATALOGUE_ARTIFACT_KIND,
        version="missing-edges",
        files=missing_edge_files,
        metadata=dict(manifest.metadata),
        created_at=CREATED,
        expires_at=EXPIRES,
    )
    with pytest.raises(ArtifactIntegrityError, match="must contain exactly"):
        load_catalogue_artifact(store, version="missing-edges", now=LOAD_NOW)

    store.publish(
        kind=CATALOGUE_ARTIFACT_KIND,
        version="bad-schema",
        files=files,
        metadata={**manifest.metadata, "schema_version": "other"},
        created_at=CREATED,
        expires_at=EXPIRES,
    )
    with pytest.raises(ArtifactIntegrityError, match="schema_version"):
        load_catalogue_artifact(store, version="bad-schema", now=LOAD_NOW)

    store.publish(
        kind=CATALOGUE_ARTIFACT_KIND,
        version="expiry-too-long",
        files=files,
        metadata=dict(manifest.metadata),
        created_at=CREATED,
        expires_at=CREATED + timedelta(days=MAX_TMDB_CACHE_DAYS + 1),
    )
    with pytest.raises(ArtifactIntegrityError, match="cache limit"):
        load_catalogue_artifact(store, version="expiry-too-long", now=CREATED)

    store.publish(
        kind=CATALOGUE_ARTIFACT_KIND,
        version="film-count-mismatch",
        files=files,
        metadata={**manifest.metadata, "film_count": 99},
        created_at=CREATED,
        expires_at=EXPIRES,
    )
    with pytest.raises(ArtifactIntegrityError, match="film_count"):
        load_catalogue_artifact(store, version="film-count-mismatch", now=LOAD_NOW)

    leaky_payload = json.loads(files[FILMS_FILENAME])
    leaky_payload["films"][0]["similar_movie_ids"] = [2]
    leaky_files = {
        **files,
        FILMS_FILENAME: (json.dumps(leaky_payload) + "\n").encode("utf-8"),
    }
    store.publish(
        kind=CATALOGUE_ARTIFACT_KIND,
        version="extra-film-fields",
        files=leaky_files,
        metadata=dict(manifest.metadata),
        created_at=CREATED,
        expires_at=EXPIRES,
    )
    loaded = load_catalogue_artifact(store, version="extra-film-fields", now=LOAD_NOW)
    assert loaded.films[0].tmdb_id == 1

    payload_path = store.root / CATALOGUE_ARTIFACT_KIND / "valid" / FILMS_FILENAME
    tampered = bytearray(payload_path.read_bytes())
    tampered[-1] = ord(" ")
    payload_path.write_bytes(bytes(tampered))
    with pytest.raises(ArtifactIntegrityError, match="checksum mismatch"):
        load_catalogue_artifact(store, version="valid", now=LOAD_NOW)
