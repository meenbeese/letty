from __future__ import annotations

import json

import httpx2
import pytest

from letty.config import Settings
from letty.tmdb import (
    LiveTmdbClient,
    TmdbNotConfiguredError,
    TmdbNotFoundError,
    TmdbUpstreamError,
    build_tmdb_client,
    movie_details_from_payload,
)


def test_live_client_requires_token() -> None:
    with pytest.raises(TmdbNotConfiguredError):
        LiveTmdbClient(None)
    with pytest.raises(TmdbNotConfiguredError):
        LiveTmdbClient("   ")


def test_search_movies_parses_candidates_without_exact_year_filter() -> None:
    seen_requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen_requests.append(request)
        return httpx2.Response(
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

    client = LiveTmdbClient("token", base_url="https://tmdb.test/3", transport=httpx2.MockTransport(handler))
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
    assert "api_key" not in request.url.params


def test_search_movies_with_v3_api_key_sends_query_param() -> None:
    seen_requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen_requests.append(request)
        return httpx2.Response(200, json={"results": []})

    client = LiveTmdbClient(
        "v3-key",
        auth_mode="api_key",
        transport=httpx2.MockTransport(handler),
    )
    assert client.auth_mode == "api_key"
    assert client.search_movies("Dune", 2021) == []
    request = seen_requests[0]
    assert request.url.params["api_key"] == "v3-key"
    assert "Authorization" not in request.headers


def test_build_tmdb_client_prefers_bearer_then_falls_back_to_api_key() -> None:
    assert build_tmdb_client(Settings(_env_file=None)) is None
    only_key = build_tmdb_client(Settings(_env_file=None, tmdb_api_key="v3-key"))
    assert only_key is not None
    assert only_key.auth_mode == "api_key"
    both = build_tmdb_client(
        Settings(_env_file=None, tmdb_api_key="v3-key", tmdb_bearer_token="v4-token")
    )
    assert both is not None
    assert both.auth_mode == "bearer"


def test_error_messages_do_not_leak_credentials() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError(f"failed calling {request.url}")

    client = LiveTmdbClient(
        "super-secret-key",
        auth_mode="api_key",
        max_attempts=1,
        transport=httpx2.MockTransport(handler),
    )
    with pytest.raises(TmdbUpstreamError) as exc_info:
        client.search_movies("Dune", 2021)
    assert "super-secret-key" not in str(exc_info.value)


def test_search_movies_retries_rate_limit_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = {"count": 0}

    def handler(_request: httpx2.Request) -> httpx2.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx2.Response(429, headers={"Retry-After": "0"})
        return httpx2.Response(200, json={"results": []})

    monkeypatch.setattr("letty.tmdb.time.sleep", lambda _seconds: None)
    client = LiveTmdbClient("token", transport=httpx2.MockTransport(handler))
    assert client.search_movies("Anything", None) == []
    assert attempts["count"] == 2


def test_search_movies_raises_after_exhausting_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"count": 0}

    def handler(_request: httpx2.Request) -> httpx2.Response:
        calls["count"] += 1
        return httpx2.Response(503)

    monkeypatch.setattr("letty.tmdb.time.sleep", lambda _seconds: None)
    client = LiveTmdbClient("token", max_attempts=2, transport=httpx2.MockTransport(handler))
    with pytest.raises(TmdbUpstreamError):
        client.search_movies("Anything", 2020)
    assert calls["count"] == 2


def test_invalid_json_and_payload_raise_upstream_error() -> None:
    bad_json = LiveTmdbClient(
        "token",
        transport=httpx2.MockTransport(lambda _r: httpx2.Response(200, content=json.dumps([]))),
    )
    with pytest.raises(TmdbUpstreamError):
        bad_json.search_movies("Dune", 2021)

    forbidden = LiveTmdbClient(
        "token",
        max_attempts=1,
        transport=httpx2.MockTransport(lambda _r: httpx2.Response(401, json={"status_message": "bad"})),
    )
    with pytest.raises(TmdbUpstreamError):
        forbidden.search_movies("Dune", 2021)


def _detail_payload() -> dict[str, object]:
    return {
        "id": 438631,
        "title": "  Dune  ",
        "original_title": "Dune",
        "release_date": "2021-09-15",
        "genres": [
            {"id": 1, "name": "Science Fiction"},
            {"id": 2, "name": "Adventure"},
            {"id": 3, "name": "Science Fiction"},
        ],
        "keywords": {
            "keywords": [
                {"id": 1, "name": "desert"},
                {"id": 2, "name": "desert"},
                {"id": 3, "name": "prophecy"},
            ]
        },
        "credits": {
            "crew": [
                {"job": "Producer", "name": "Mary Parent"},
                {"job": "Director", "name": "Denis Villeneuve"},
                {"job": "Director", "name": "Second Director"},
            ],
            "cast": [
                {"name": "Timothée Chalamet"},
                {"name": "Rebecca Ferguson"},
                {"name": "Oscar Isaac"},
                {"name": "Josh Brolin"},
                {"name": "Stellan Skarsgård"},
                {"name": "Sixth Actor"},
            ],
        },
        "belongs_to_collection": {"id": 1, "name": "Dune Collection"},
        "runtime": 155,
        "original_language": "EN",
        "vote_average": 7.8,
        "vote_count": 12000,
        "poster_path": "/d5NXSklXo0qyIYkgV94XAgMIckC.jpg",
        "release_dates": {
            "results": [
                {
                    "iso_3166_1": "GB",
                    "release_dates": [{"certification": "12A"}],
                },
                {
                    "iso_3166_1": "US",
                    "release_dates": [{"certification": ""}, {"certification": "pg-13"}],
                },
            ]
        },
    }


def test_movie_details_fetches_feature_fields_and_parses_them() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_detail_payload())

    client = LiveTmdbClient(
        "token",
        base_url="https://tmdb.test/3",
        transport=httpx2.MockTransport(handler),
    )
    details = client.movie_details(438631)
    assert details.tmdb_id == 438631
    assert details.title == "Dune"
    assert details.original_title == "Dune"
    assert details.year == 2021
    assert details.genres == ("Science Fiction", "Adventure")
    assert details.keywords == ("desert", "prophecy")
    assert details.director == "Denis Villeneuve"
    assert details.top_cast == (
        "Timothée Chalamet",
        "Rebecca Ferguson",
        "Oscar Isaac",
        "Josh Brolin",
        "Stellan Skarsgård",
    )
    assert details.collection == "Dune Collection"
    assert details.runtime == 155
    assert details.original_language == "en"
    assert details.certification == "PG-13"
    assert details.vote_average == 7.8
    assert details.poster_path == "/d5NXSklXo0qyIYkgV94XAgMIckC.jpg"
    assert details.vote_count == 12000

    request = requests[0]
    assert request.url.path == "/3/movie/438631"
    assert request.url.params["language"] == "en-US"
    assert request.url.params["append_to_response"] == "credits,keywords,release_dates"
    assert "Authorization" in request.headers


def test_movie_details_validation_and_optional_fields() -> None:
    with pytest.raises(TmdbUpstreamError, match="invalid id"):
        movie_details_from_payload({"id": True, "title": "Bad"})
    with pytest.raises(TmdbUpstreamError, match="no title"):
        movie_details_from_payload({"id": 1, "title": "  "})

    minimal = movie_details_from_payload(
        {
            "id": 7,
            "title": "Minimal",
            "runtime": 0,
            "vote_average": True,
            "vote_count": -5,
            "release_dates": {
                "results": [{"iso_3166_1": "GB", "release_dates": [{"certification": "15"}]}]
            },
        }
    )
    assert minimal.runtime is None
    assert minimal.vote_average is None
    assert minimal.vote_count is None
    assert minimal.certification == "15"  # falls back when no US certification exists
    assert minimal.director is None
    assert minimal.top_cast == ()
    assert minimal.genres == ()

    no_cert = movie_details_from_payload({"id": 8, "title": "No Cert", "release_dates": {}})
    assert no_cert.certification is None
    assert no_cert.year is None


def test_movie_details_raises_a_distinct_error_for_deleted_tmdb_records() -> None:
    client = LiveTmdbClient(
        "token",
        max_attempts=1,
        transport=httpx2.MockTransport(lambda _request: httpx2.Response(404)),
    )
    with pytest.raises(TmdbNotFoundError, match="resource not found"):
        client.movie_details(12345)


def test_discover_movie_ids_paginates_dedupes_and_honours_limits() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        assert request.url.path == "/3/discover/movie"
        assert request.url.params["vote_count.gte"] == "50"
        assert request.url.params["sort_by"] == "popularity.desc"
        assert request.url.params["include_adult"] == "false"
        page = int(request.url.params["page"])
        if page == 1:
            return httpx2.Response(
                200,
                json={
                    "page": 1,
                    "total_pages": 2,
                    "results": [{"id": 2}, {"id": 1}, {"id": 2}, {"id": "bad"}],
                },
            )
        return httpx2.Response(
            200, json={"page": 2, "total_pages": 2, "results": [{"id": 3}, {"id": True}]}
        )

    client = LiveTmdbClient(
        "token",
        base_url="https://tmdb.test/3",
        transport=httpx2.MockTransport(handler),
    )
    assert client.discover_movie_ids(50, max_pages=5) == [2, 1, 3]
    assert [int(r.url.params["page"]) for r in requests] == [1, 2]

    limited_client = LiveTmdbClient(
        "token",
        base_url="https://tmdb.test/3",
        transport=httpx2.MockTransport(
            lambda _r: httpx2.Response(200, json={"total_pages": 5, "results": [{"id": 9}]})
        ),
    )
    assert limited_client.discover_movie_ids(50, max_pages=1) == [9]
    with pytest.raises(ValueError):
        limited_client.discover_movie_ids(-1)
    with pytest.raises(ValueError):
        limited_client.discover_movie_ids(50, max_pages=0)


def test_discover_movie_ids_rejects_missing_results_array() -> None:
    client = LiveTmdbClient(
        "token",
        transport=httpx2.MockTransport(lambda _r: httpx2.Response(200, json={"total_pages": 1})),
    )
    with pytest.raises(TmdbUpstreamError, match="no results array"):
        client.discover_movie_ids(50)


def test_similar_and_recommendation_ids_parse_dedupe_and_validate() -> None:
    requests: list[httpx2.Request] = []
    api_key_requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                "results": [
                    {"id": 2},
                    {"id": 1},
                    {"id": 2},
                    {"id": "bad"},
                    {"id": -1},
                    {"id": True},
                ]
            },
        )

    client = LiveTmdbClient(
        "token",
        base_url="https://tmdb.test/3",
        transport=httpx2.MockTransport(handler),
    )
    assert client.similar_movie_ids(1) == [2, 1]
    assert client.recommendation_movie_ids(1) == [2, 1]
    assert [r.url.path for r in requests] == [
        "/3/movie/1/similar",
        "/3/movie/1/recommendations",
    ]
    assert all(r.url.params["language"] == "en-US" for r in requests)
    assert all("Authorization" in r.headers for r in requests)

    def api_key_handler(request: httpx2.Request) -> httpx2.Response:
        api_key_requests.append(request)
        return httpx2.Response(200, json={"results": []})

    keyed_client = LiveTmdbClient(
        "v3-key",
        auth_mode="api_key",
        transport=httpx2.MockTransport(api_key_handler),
    )
    assert keyed_client.similar_movie_ids(1) == []
    assert api_key_requests[0].url.params["api_key"] == "v3-key"
    assert "Authorization" not in api_key_requests[0].headers
    with pytest.raises(ValueError):
        keyed_client.movie_details(0)
    with pytest.raises(ValueError):
        keyed_client.similar_movie_ids(-2)


def test_related_movie_ids_rejects_missing_results_array() -> None:
    client = LiveTmdbClient(
        "token",
        transport=httpx2.MockTransport(lambda _r: httpx2.Response(200, json={})),
    )
    with pytest.raises(TmdbUpstreamError, match="no results array"):
        client.similar_movie_ids(1)
    with pytest.raises(TmdbUpstreamError, match="no results array"):
        client.recommendation_movie_ids(1)
