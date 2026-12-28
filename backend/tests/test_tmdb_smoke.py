from __future__ import annotations

import pytest

from letty import tmdb_smoke
from letty.config import Settings
from letty.tmdb import TmdbCandidate, TmdbMovieDetails, TmdbNotConfiguredError, TmdbUpstreamError


def _settings() -> Settings:
    return Settings(_env_file=None, environment="test")


class FakeSmokeClient:
    auth_mode = "bearer"

    def __init__(
        self,
        candidates: list[TmdbCandidate],
        details: dict[int, TmdbMovieDetails],
    ) -> None:
        self.candidates = candidates
        self.details = details
        self.search_calls: list[tuple[str, int | None]] = []
        self.detail_calls: list[int] = []

    def search_movies(self, title: str, year: int | None) -> list[TmdbCandidate]:
        self.search_calls.append((title, year))
        return self.candidates

    def movie_details(self, tmdb_id: int) -> TmdbMovieDetails:
        self.detail_calls.append(tmdb_id)
        return self.details[tmdb_id]


def test_tmdb_smoke_searches_and_fetches_details(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeSmokeClient(
        [
            TmdbCandidate(tmdb_id=10, title="Dune: Part Two", year=2024),
            TmdbCandidate(tmdb_id=20, title="Dune", year=2021),
        ],
        {
            20: TmdbMovieDetails(
                tmdb_id=20,
                title="Dune",
                year=2021,
                genres=("Science Fiction", "Adventure"),
                poster_path="/dune.jpg",
            )
        },
    )
    monkeypatch.setattr(tmdb_smoke, "build_tmdb_client", lambda settings: client)

    result = tmdb_smoke.run_tmdb_smoke(_settings())

    assert result.auth_mode == "bearer"
    assert result.tmdb_id == 20
    assert result.title == "Dune"
    assert result.detail_genres == ("Science Fiction", "Adventure")
    assert result.poster_path == "/dune.jpg"
    assert result.search_candidate_count == 2
    assert client.search_calls == [("Dune", 2021)]
    assert client.detail_calls == [20]


def test_tmdb_smoke_requires_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tmdb_smoke, "build_tmdb_client", lambda settings: None)
    with pytest.raises(TmdbNotConfiguredError):
        tmdb_smoke.run_tmdb_smoke(_settings())


def test_tmdb_smoke_rejects_empty_search(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeSmokeClient([], {})
    monkeypatch.setattr(tmdb_smoke, "build_tmdb_client", lambda settings: client)
    with pytest.raises(TmdbUpstreamError, match="no candidates"):
        tmdb_smoke.run_tmdb_smoke(_settings())


def test_tmdb_smoke_validates_detail_id(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeSmokeClient(
        [TmdbCandidate(tmdb_id=20, title="Dune", year=2021)],
        {20: TmdbMovieDetails(tmdb_id=99, title="Wrong film")},
    )
    monkeypatch.setattr(tmdb_smoke, "build_tmdb_client", lambda settings: client)
    with pytest.raises(TmdbUpstreamError, match="returned id 99"):
        tmdb_smoke.run_tmdb_smoke(_settings())
