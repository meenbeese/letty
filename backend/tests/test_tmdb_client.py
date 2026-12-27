from __future__ import annotations

import json

import httpx
import pytest

from letty.tmdb import LiveTmdbClient, TmdbNotConfiguredError, TmdbUpstreamError


def test_live_client_requires_token() -> None:
    with pytest.raises(TmdbNotConfiguredError):
        LiveTmdbClient(None)
    with pytest.raises(TmdbNotConfiguredError):
        LiveTmdbClient("   ")


def test_search_movies_parses_candidates_without_exact_year_filter() -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": 438631,
                        "title": "Dune",
                        "original_title": "Dune",
                        "release_date": "2021-09-15",
                        "overview": "A mythic journey.",
                        "poster_path": "/d5NXSklXo0qyIYkgV94XAgMIckC.jpg",
                        "vote_average": 7.8,
                        "vote_count": 12000,
                    },
                    {
                        "id": 438631,
                        "title": "Dune duplicate",
                    },
                    {"id": "bad", "title": "ignored"},
                    {"id": 2, "title": "", "original_title": "No title"},
                ]
            },
        )

    client = LiveTmdbClient("token", base_url="https://tmdb.test/3", transport=httpx.MockTransport(handler))
    results = client.search_movies("Dune", 2021)
    assert len(results) == 1
    dune = results[0]
    assert dune.tmdb_id == 438631
    assert dune.year == 2021
    assert dune.vote_average == 7.8

    request = seen_requests[0]
    assert request.url.path == "/3/search/movie"
    assert request.url.params["query"] == "Dune"
    assert request.url.params["include_adult"] == "false"
    # Year must not be sent as an exact TMDB filter; matching allows ±1 year.
    assert "year" not in request.url.params
    assert request.headers["Authorization"] == "Bearer token"


def test_search_movies_retries_rate_limit_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = {"count": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"results": []})

    monkeypatch.setattr("letty.tmdb.time.sleep", lambda _seconds: None)
    client = LiveTmdbClient("token", transport=httpx.MockTransport(handler))
    assert client.search_movies("Anything", None) == []
    assert attempts["count"] == 2


def test_search_movies_raises_after_exhausting_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"count": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(503)

    monkeypatch.setattr("letty.tmdb.time.sleep", lambda _seconds: None)
    client = LiveTmdbClient("token", max_attempts=2, transport=httpx.MockTransport(handler))
    with pytest.raises(TmdbUpstreamError):
        client.search_movies("Anything", 2020)
    assert calls["count"] == 2


def test_invalid_json_and_payload_raise_upstream_error() -> None:
    bad_json = LiveTmdbClient(
        "token",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=json.dumps([]))),
    )
    with pytest.raises(TmdbUpstreamError):
        bad_json.search_movies("Dune", 2021)

    forbidden = LiveTmdbClient(
        "token",
        max_attempts=1,
        transport=httpx.MockTransport(lambda _r: httpx.Response(401, json={"status_message": "bad"})),
    )
    with pytest.raises(TmdbUpstreamError):
        forbidden.search_movies("Dune", 2021)
