from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from letty.jobs import QueueUnavailableError
from letty.tmdb import TmdbCandidate


def _new_session(client: TestClient) -> str:
    response = client.post("/sessions")
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _upload(client: TestClient, session_id: str, payload: dict[str, Any]) -> Any:
    return client.post(f"/sessions/{session_id}/ratings", json=payload)


def test_health_and_anonymous_session(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "environment": "test", "tmdb_configured": True}

    session_id = _new_session(client)
    fetched = client.get(f"/sessions/{session_id}")
    assert fetched.status_code == 200
    assert fetched.json()["status"] == "created"
    assert client.get("/sessions/does-not-exist").status_code == 404


def test_upload_merges_rows_and_automatically_resolves_confident_matches(
    client: TestClient, tmdb: Any
) -> None:
    session_id = _new_session(client)
    payload = {
        "ratings": [
            {"title": "Inception", "year": 2010, "rating": 4.5},
            {"title": "Dune", "year": 2021, "rating": 5.0},
            {"title": "Heat", "year": 1995, "rating": 3.0},
            {"title": "Léon", "year": 1994, "rating": 4.0},
            {"title": "The Queen's Gambit", "year": 2020, "rating": 4.0},
        ],
        "watched": [
            {"title": "Inception", "year": 2010},
        ],
    }
    response = _upload(client, session_id, payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["completed"] is True
    assert body["session"]["status"] == "matched"
    assert body["counts"] == {
        "total": 5,
        "rated": 5,
        "seen": 5,
        "matched": 4,
        "ignored": 1,
        "ambiguous": 0,
        "unmatched": 0,
        "pending": 0,
        "needs_review": 0,
    }
    # Inception + watched duplicate collapse to one search.
    called_titles = [call[0] for call in tmdb.calls]
    assert called_titles.count("Inception") == 1
    assert "Arrival" not in called_titles
    assert called_titles.count("Dune") == 1

    review = client.get(f"/sessions/{session_id}/matches")
    assert review.status_code == 200
    review_body = review.json()
    assert review_body["items"] == []
    unsupported = review_body["unsupported_items"]
    assert len(unsupported) == 1
    assert unsupported[0]["title"] == "The Queen's Gambit"
    assert unsupported[0]["year"] == 2020
    assert unsupported[0]["rating"] == 4.0
    assert unsupported[0]["status"] == "ignored"
    assert unsupported[0]["candidates"] == []


def test_manual_correction_flow_and_validation(client: TestClient, tmdb: Any) -> None:
    # Keep Dune ambiguous so this test covers the optional manual review path.
    tmdb.catalog["dune"] = [
        TmdbCandidate(tmdb_id=438631, title="Dune", year=2021, vote_count=500),
        TmdbCandidate(tmdb_id=999001, title="Dune", year=2021, vote_count=500),
    ]
    session_id = _new_session(client)
    response = _upload(
        client,
        session_id,
        {
            "ratings": [
                {"title": "Dune", "year": 2021, "rating": 5.0},
                {"title": "Inception", "year": 2010, "rating": 4.5},
            ]
        },
    )
    assert response.status_code == 200
    items = client.get(f"/sessions/{session_id}/matches").json()["items"]
    film_id = items[0]["film_id"]

    # A TMDB id outside the stored candidate snapshot is rejected; the server never guesses.
    bad = client.post(
        f"/sessions/{session_id}/matches",
        json={"corrections": [{"film_id": film_id, "tmdb_id": 123456}]},
    )
    assert bad.status_code == 422
    assert "not one of the candidates" in bad.json()["detail"]

    # Once a row is resolved it is no longer awaiting review, so a second correction is rejected.
    confirmed = client.post(
        f"/sessions/{session_id}/matches",
        json={"corrections": [{"film_id": film_id, "tmdb_id": 438631}]},
    )
    assert confirmed.status_code == 200, confirmed.text
    body = confirmed.json()
    assert body["session"]["status"] == "matched"
    assert body["counts"]["ambiguous"] == 0
    assert body["counts"]["matched"] == 2
    assert body["items"] == []

    again = client.post(
        f"/sessions/{session_id}/matches",
        json={"corrections": [{"film_id": film_id, "tmdb_id": 438631}]},
    )
    assert again.status_code == 422

    row = client.get(f"/sessions/{session_id}").json()
    assert row["status"] == "matched"


def test_unmatched_film_with_no_candidates_is_automatically_excluded(
    client: TestClient,
) -> None:
    session_id = _new_session(client)
    upload = _upload(
        client,
        session_id,
        {"ratings": [{"title": "The Queen's Gambit", "year": 2020, "rating": 4.0}]},
    )
    assert upload.status_code == 200
    body = upload.json()
    assert body["session"]["status"] == "matched"
    assert body["counts"]["ignored"] == 1
    assert body["counts"]["needs_review"] == 0

    matches = client.get(f"/sessions/{session_id}/matches")
    assert matches.status_code == 200
    match_body = matches.json()
    assert match_body["items"] == []
    assert len(match_body["unsupported_items"]) == 1
    excluded = match_body["unsupported_items"][0]
    assert excluded["title"] == "The Queen's Gambit"
    assert excluded["rating"] == 4.0
    assert excluded["status"] == "ignored"


def test_rows_resolving_to_same_tmdb_id_are_merged(
    client: TestClient, tmdb: Any
) -> None:
    # Two different normalised keys (year differs by 1) both uniquely match TMDB's Dune (2021).
    tmdb.catalog["dune"] = [TmdbCandidate(tmdb_id=438631, title="Dune", year=2021)]
    session_id = _new_session(client)
    response = _upload(
        client,
        session_id,
        {
            "ratings": [
                {"title": "Dune", "year": 2021, "rating": 4.5},
                {"title": "Dune", "year": 2020, "rating": 4.5},
            ]
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["session"]["status"] == "matched"
    assert body["counts"]["total"] == 1
    assert body["counts"]["rated"] == 1
    assert body["counts"]["matched"] == 1


def test_manual_corrections_that_collide_on_tmdb_id_merge(
    client: TestClient, tmdb: Any
) -> None:
    session_id = _new_session(client)
    tmdb.catalog["dune"] = [
        TmdbCandidate(tmdb_id=438631, title="Dune", year=2021, vote_count=100),
        TmdbCandidate(tmdb_id=999001, title="Dune", year=2021, vote_count=100),
    ]
    # Equal candidate evidence leaves both rows for optional manual review.
    upload = _upload(
        client,
        session_id,
        {"ratings": [{"title": "Dune", "year": 2021, "rating": 4.0}, {"title": "Dune", "year": 2022, "rating": 4.0}]},
    )
    assert upload.status_code == 200
    items = client.get(f"/sessions/{session_id}/matches").json()["items"]
    assert len(items) == 2
    corrections = [{"film_id": item["film_id"], "tmdb_id": 438631} for item in items]
    confirmed = client.post(f"/sessions/{session_id}/matches", json={"corrections": corrections})
    assert confirmed.status_code == 200, confirmed.text
    body = confirmed.json()
    assert body["counts"]["total"] == 1
    assert body["session"]["status"] == "matched"


def test_upload_rejects_raw_extra_fields_and_invalid_half_stars(client: TestClient) -> None:
    session_id = _new_session(client)
    extra = _upload(
        client,
        session_id,
        {"ratings": [{"title": "Inception", "year": 2010, "rating": 4.5, "letterboxd_uri": "x"}]},
    )
    assert extra.status_code == 422

    bad_step = _upload(
        client,
        session_id,
        {"ratings": [{"title": "Inception", "year": 2010, "rating": 4.3}]},
    )
    assert bad_step.status_code == 422

    empty = _upload(client, session_id, {"ratings": [], "watched": []})
    assert empty.status_code == 422


def test_reupload_replaces_previous_import(client: TestClient) -> None:
    session_id = _new_session(client)
    _upload(client, session_id, {"ratings": [{"title": "Inception", "year": 2010, "rating": 4.5}]})
    second = _upload(
        client,
        session_id,
        {"ratings": [{"title": "The Matrix", "year": 1999, "rating": 5.0}]},
    )
    assert second.status_code == 200
    counts = second.json()["counts"]
    assert counts["total"] == 1
    assert counts["rated"] == 1
    assert counts["matched"] == 1


def test_upload_without_tmdb_configuration_fails_cleanly_and_preserves_state(
    make_client: Any,
) -> None:
    client = make_client(client=None)
    session_id = _new_session(client)
    response = _upload(
        client,
        session_id,
        {"ratings": [{"title": "Inception", "year": 2010, "rating": 4.5}]},
    )
    assert response.status_code == 503
    assert "TMDB is not configured" in response.json()["detail"]
    assert client.get(f"/sessions/{session_id}").json()["status"] == "created"


def test_upstream_failure_marks_session_failed(make_client: Any, tmdb: Any) -> None:
    tmdb.fail_on = {"inception"}
    client = make_client(client=tmdb)
    session_id = _new_session(client)
    response = _upload(
        client,
        session_id,
        {"ratings": [{"title": "Inception", "year": 2010, "rating": 4.5}]},
    )
    assert response.status_code == 502
    session = client.get(f"/sessions/{session_id}").json()
    assert session["status"] == "failed"
    assert "simulated TMDB failure" in session["error"]


def test_rq_mode_returns_202_and_queues_without_matching(
    make_client: Any, tmdb: Any, monkeypatch: Any
) -> None:
    enqueued: list[str] = []
    monkeypatch.setattr(
        "letty.jobs.enqueue_matching", lambda session_id, settings: enqueued.append(session_id)
    )
    client = make_client(client=tmdb, queue_mode="rq")
    session_id = _new_session(client)
    response = _upload(
        client,
        session_id,
        {"ratings": [{"title": "Inception", "year": 2010, "rating": 4.5}]},
    )
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["completed"] is False
    assert body["session"]["status"] == "queued"
    assert body["counts"]["pending"] == 1
    assert enqueued == [session_id]
    assert tmdb.calls == []


def test_rq_enqueue_failure_marks_session_failed(
    make_client: Any, tmdb: Any, monkeypatch: Any
) -> None:
    def fail(_session_id: str, _settings: Any) -> None:
        raise QueueUnavailableError("redis down")

    monkeypatch.setattr("letty.jobs.enqueue_matching", fail)
    client = make_client(client=tmdb, queue_mode="rq")
    session_id = _new_session(client)
    response = _upload(
        client,
        session_id,
        {"ratings": [{"title": "Inception", "year": 2010, "rating": 4.5}]},
    )
    assert response.status_code == 503
    session = client.get(f"/sessions/{session_id}").json()
    assert session["status"] == "failed"
    assert "redis down" in session["error"]
