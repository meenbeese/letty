from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from letty.config import Settings
from letty.main import create_app
from letty.tmdb import TmdbCandidate, TmdbError


class FakeTmdbClient:
    def __init__(
        self,
        catalog: dict[str, list[TmdbCandidate]] | None = None,
        *,
        fail_on: set[str] | None = None,
    ) -> None:
        self.catalog = catalog or {}
        self.fail_on = fail_on or set()
        self.calls: list[tuple[str, int | None]] = []

    def search_movies(self, title: str, year: int | None) -> list[TmdbCandidate]:
        from letty.normalize import normalize_title

        self.calls.append((title, year))
        key = normalize_title(title)
        if key in self.fail_on:
            raise TmdbError(f"simulated TMDB failure for {title!r}")
        return list(self.catalog.get(key, []))


@pytest.fixture
def fake_catalog() -> dict[str, list[TmdbCandidate]]:
    return {
        "inception": [
            TmdbCandidate(tmdb_id=27205, title="Inception", year=2010, vote_count=38000),
        ],
        "dune": [
            TmdbCandidate(tmdb_id=438631, title="Dune", original_title="Dune", year=2021, vote_count=12000),
            TmdbCandidate(tmdb_id=999001, title="Dune", original_title="Dune", year=2021, vote_count=50),
        ],
        "heat": [
            TmdbCandidate(tmdb_id=949, title="Heat", year=1995, vote_count=8000),
        ],
        "the matrix": [
            TmdbCandidate(tmdb_id=603, title="The Matrix", year=1999, vote_count=25000),
        ],
        "arrival": [
            TmdbCandidate(tmdb_id=329865, title="Arrival", year=2016, vote_count=18000),
        ],
        "leon": [
            TmdbCandidate(
                tmdb_id=101,
                title="The Professional",
                original_title="Léon",
                year=1994,
                vote_count=5000,
            )
        ],
        "heat 1986": [
            TmdbCandidate(tmdb_id=777, title="Heat", year=1986, vote_count=300),
        ],
    }


@pytest.fixture
def tmdb(fake_catalog: dict[str, list[TmdbCandidate]]) -> FakeTmdbClient:
    return FakeTmdbClient(fake_catalog)


@pytest.fixture
def make_client(tmdb: FakeTmdbClient) -> Iterator[Any]:
    clients: list[TestClient] = []

    def _make(
        *,
        client: FakeTmdbClient | None = tmdb,
        catalogue: Any = None,
        reliability_curve: Any = None,
        svdpp_item_factors: Any = None,
        queue_mode: str = "inline",
        **setting_overrides: Any,
    ) -> TestClient:
        database_url = setting_overrides.pop("database_url", "sqlite://")
        settings = Settings(
            _env_file=None,
            environment="test",
            database_url=database_url,
            queue_mode=queue_mode,
            tmdb_bearer_token=None,
            cors_origins="",
            **setting_overrides,
        )
        app = create_app(
            settings,
            tmdb_client=client,
            catalogue=catalogue,
            reliability_curve=reliability_curve,
            svdpp_item_factors=svdpp_item_factors,
        )
        test_client = TestClient(app)
        test_client.__enter__()
        clients.append(test_client)
        return test_client

    yield _make
    for test_client in clients:
        test_client.__exit__(None, None, None)


@pytest.fixture
def client(make_client: Any, tmdb: FakeTmdbClient) -> TestClient:
    return make_client(client=tmdb)
