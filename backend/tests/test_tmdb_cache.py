from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from letty.artifacts import FileSystemArtifactStore
from letty.catalogue import (
    CATALOGUE_ARTIFACT_KIND,
    MAX_TMDB_CACHE_DAYS,
    load_catalogue_artifact,
)
from letty.config import Settings
from letty.tmdb import TmdbMovieDetails, TmdbNotConfiguredError
from letty.tmdb_cache import (
    catalogue_config_from_settings,
    refresh_catalogue_if_due,
)

CREATED = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def _details(tmdb_id: int, title: str) -> TmdbMovieDetails:
    return TmdbMovieDetails(
        tmdb_id=tmdb_id,
        title=title,
        original_title=title,
        year=2010,
        genres=("Drama",),
        keywords=("theme",),
        director="Dir A",
        top_cast=("Actor A",),
        runtime=110,
        original_language="en",
        certification="PG-13",
        vote_average=7.5,
        vote_count=1000,
        poster_path="/poster.jpg",
    )


class FakeCatalogueClient:
    def __init__(self, films: list[TmdbMovieDetails]) -> None:
        self.films = films
        self.discover_calls = 0
        self.detail_calls: list[int] = []

    def discover_movie_ids(self, vote_floor: int, *, max_pages: int | None = None) -> list[int]:
        self.discover_calls += 1
        return [film.tmdb_id for film in self.films]

    def movie_details(self, tmdb_id: int) -> TmdbMovieDetails:
        self.detail_calls.append(tmdb_id)
        for film in self.films:
            if film.tmdb_id == tmdb_id:
                return film
        raise AssertionError(f"unexpected detail request: {tmdb_id}")

    def similar_movie_ids(self, tmdb_id: int) -> list[int]:
        return []

    def recommendation_movie_ids(self, tmdb_id: int) -> list[int]:
        return []


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        database_url="sqlite://",
        artifact_dir=tmp_path / "artifacts",
        **overrides,
    )


def _fresh_client() -> FakeCatalogueClient:
    return FakeCatalogueClient([_details(1, "Alpha"), _details(2, "Beta")])


def test_tmdb_cache_days_setting_is_bounded() -> None:
    settings = Settings(_env_file=None, tmdb_cache_days=MAX_TMDB_CACHE_DAYS)
    assert settings.tmdb_cache_days == 180
    assert catalogue_config_from_settings(settings).expiry_days == 180
    for invalid in (0, -1, MAX_TMDB_CACHE_DAYS + 1):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, tmdb_cache_days=invalid)


def test_refresh_builds_missing_catalogue_and_reuses_fresh_cache(tmp_path: Path) -> None:
    settings = _settings(tmp_path, tmdb_cache_days=90)
    store = FileSystemArtifactStore(settings.artifact_dir)
    client = _fresh_client()

    result = refresh_catalogue_if_due(
        store,
        client,
        settings=settings,
        now=CREATED,
        config=catalogue_config_from_settings(settings, min_df=1),
    )
    assert result.status == "refreshed"
    assert result.version == "tmdb-20260101T120000Z"
    assert result.previous_version is None
    assert result.expires_at == CREATED + timedelta(days=90)
    assert result.film_count == 2
    assert result.pruned_versions == ()
    assert client.discover_calls == 1
    assert client.detail_calls == [1, 2]

    fresh = refresh_catalogue_if_due(
        store,
        None,
        settings=settings,
        now=CREATED + timedelta(days=1),
        config=catalogue_config_from_settings(settings, min_df=1),
    )
    assert fresh.status == "fresh"
    assert fresh.version == result.version
    assert fresh.expires_at == result.expires_at
    assert fresh.film_count == 2
    assert fresh.previous_version is None
    assert client.discover_calls == 1


def test_refresh_rebuilds_near_expiry_and_prunes_expired_versions(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = FileSystemArtifactStore(settings.artifact_dir)
    client = _fresh_client()
    config = catalogue_config_from_settings(settings, min_df=1)

    first = refresh_catalogue_if_due(
        store, client, settings=settings, now=CREATED, config=config
    )
    assert first.status == "refreshed"

    # 174 days later only 6 days of validity remain; the default refresh window is 7 days.
    near_expiry_now = CREATED + timedelta(days=174)
    second = refresh_catalogue_if_due(
        store, client, settings=settings, now=near_expiry_now, config=config
    )
    assert second.status == "refreshed"
    assert second.previous_version == first.version
    assert second.version != first.version
    assert second.pruned_versions == ()

    # After the original expires, the still-fresh newer version is kept and the expired
    # version is pruned even on the fresh-cache path.
    expired_now = CREATED + timedelta(days=181)
    third = refresh_catalogue_if_due(
        store, client, settings=settings, now=expired_now, config=config
    )
    assert third.status == "fresh"
    assert third.version == second.version
    assert first.version in third.pruned_versions
    versions = {manifest.version for manifest in store.list_manifests(CATALOGUE_ARTIFACT_KIND)}
    assert first.version not in versions
    assert second.version in versions
    assert load_catalogue_artifact(store, now=expired_now).manifest.version == second.version

    # When the newer version also expires, refresh builds and serves a replacement.
    later_now = CREATED + timedelta(days=175 + 180)
    fourth = refresh_catalogue_if_due(
        store, client, settings=settings, now=later_now, config=config
    )
    assert fourth.status == "refreshed"
    assert fourth.previous_version == second.version
    assert second.version in fourth.pruned_versions
    assert load_catalogue_artifact(store, now=later_now).manifest.version == fourth.version


def test_refresh_requires_tmdb_client_only_when_due(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = FileSystemArtifactStore(settings.artifact_dir)
    client = _fresh_client()
    config = catalogue_config_from_settings(settings, min_df=1)

    with pytest.raises(TmdbNotConfiguredError):
        refresh_catalogue_if_due(
            store, None, settings=settings, now=CREATED, config=config
        )

    refresh_catalogue_if_due(store, client, settings=settings, now=CREATED, config=config)
    fresh = refresh_catalogue_if_due(
        store, None, settings=settings, now=CREATED + timedelta(days=1), config=config
    )
    assert fresh.status == "fresh"

    forced = refresh_catalogue_if_due(
        store,
        client,
        settings=settings,
        now=CREATED + timedelta(days=1),
        config=config,
        force=True,
    )
    assert forced.status == "refreshed"
    assert forced.previous_version == fresh.version


def test_refresh_prunes_expired_versions_while_rebuilding(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = FileSystemArtifactStore(settings.artifact_dir)
    client = _fresh_client()
    config = catalogue_config_from_settings(settings, min_df=1)

    # Model old cached TMDB metadata left behind beyond its expiry.
    store.publish(
        kind=CATALOGUE_ARTIFACT_KIND,
        version="tmdb-expired",
        files={
            "films.json": b"{}",
            "vectorizer.json": b"{}",
            "features.npz": b"x",
            "edges.json": b"{}",
        },
        created_at=CREATED - timedelta(days=200),
        expires_at=CREATED - timedelta(days=20),
    )
    current = refresh_catalogue_if_due(
        store, client, settings=settings, now=CREATED, config=config
    )
    assert current.status == "refreshed"
    assert "tmdb-expired" in current.pruned_versions
    assert store.list_manifests(CATALOGUE_ARTIFACT_KIND)[0].version == current.version


def test_refresh_rejects_negative_window(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = FileSystemArtifactStore(settings.artifact_dir)
    with pytest.raises(ValueError, match="non-negative"):
        refresh_catalogue_if_due(
            store,
            _fresh_client(),
            settings=settings,
            now=CREATED,
            refresh_before=timedelta(days=-1),
        )
