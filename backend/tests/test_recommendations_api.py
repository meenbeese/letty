from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from letty.artifacts import FileSystemArtifactStore
from letty.catalogue import (
    CatalogueConfig,
    LoadedCatalogue,
    build_catalogue_artifact,
    load_catalogue_artifact,
)
from letty.modeling.calibration import ReliabilityCurve
from letty.models import Recommendation, RecommendationRun, SessionRecord, UserFilm
from letty.normalize import normalize_title
from letty.recommendations import build_and_persist_content_recommendations
from letty.tmdb import TmdbMovieDetails


def _details(
    tmdb_id: int,
    title: str,
    *,
    genres: tuple[str, ...],
    director: str,
    keywords: tuple[str, ...],
    vote_average: float,
    vote_count: int,
    year: int = 2010,
) -> TmdbMovieDetails:
    return TmdbMovieDetails(
        tmdb_id=tmdb_id,
        title=title,
        original_title=title,
        year=year,
        genres=genres,
        keywords=keywords,
        director=director,
        top_cast=(f"Actor {tmdb_id}",),
        collection=None,
        runtime=100 + (tmdb_id % 30),
        original_language="en",
        certification="PG-13",
        vote_average=vote_average,
        vote_count=vote_count,
        poster_path=f"/poster-{tmdb_id}.jpg",
    )


def _catalogue_films() -> list[TmdbMovieDetails]:
    films: list[TmdbMovieDetails] = []
    for i in range(1, 31):
        loved = i <= 15
        films.append(
            _details(
                i,
                f"{'Loved' if loved else 'Meh'} {i}",
                genres=("Loved", "Drama") if loved else ("Meh", "Comedy"),
                director="Dir Shared",
                keywords=("good",) if loved else ("bad",),
                year=2000 + i,
                vote_average=8.0 if loved else 5.0,
                vote_count=200000 if loved else 500,
            )
        )
    for i in range(31, 61):
        films.append(
            _details(
                i,
                f"Candidate {i}",
                genres=(f"Candidate Genre {i}",),
                director=f"Candidate Director {i}",
                keywords=("candidate",),
                year=2010,
                vote_average=8.0,
                vote_count=100000 + i,
            )
        )
    return films


class _CatalogueClient:
    def __init__(self, films: list[TmdbMovieDetails]) -> None:
        self.films = films

    def discover_movie_ids(self, vote_floor: int, *, max_pages: int | None = None) -> list[int]:
        return [film.tmdb_id for film in self.films]

    def movie_details(self, tmdb_id: int) -> TmdbMovieDetails:
        for film in self.films:
            if film.tmdb_id == tmdb_id:
                return film
        raise AssertionError(f"unexpected details request: {tmdb_id}")

    def similar_movie_ids(self, tmdb_id: int) -> list[int]:
        return [31, 999] if tmdb_id == 1 else []

    def recommendation_movie_ids(self, tmdb_id: int) -> list[int]:
        return []


@pytest.fixture(scope="module")
def catalogue_store(tmp_path_factory: pytest.TempPathFactory) -> FileSystemArtifactStore:
    store = FileSystemArtifactStore(tmp_path_factory.mktemp("catalogue-store"))
    build_catalogue_artifact(
        store,
        _CatalogueClient(_catalogue_films()),
        config=CatalogueConfig(vote_floor=50, min_df=1),
        version="cat-api-v1",
        created_at=datetime.now(UTC),
    )
    return store


@pytest.fixture(scope="module")
def catalogue(catalogue_store: FileSystemArtifactStore) -> LoadedCatalogue:
    return load_catalogue_artifact(catalogue_store, version="cat-api-v1")


def _session_factory(client: TestClient) -> Any:
    return client.app.state.session_factory  # type: ignore[attr-defined]


def _user_specs(
    *, positives: int = 15, negatives: int = 15, extras: bool = True
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    positive_ratings = (4.0, 4.5, 5.0)
    negative_ratings = (1.0, 2.0, 3.0)
    for i in range(1, positives + 1):
        specs.append(
            {
                "tmdb_id": i,
                "title": f"Loved {i}",
                "year": 2000 + i,
                "rating": positive_ratings[(i - 1) % len(positive_ratings)],
                "watched": True,
                "seen": True,
                "watchlist": False,
            }
        )
    for offset in range(negatives):
        film_id = 16 + offset
        specs.append(
            {
                "tmdb_id": film_id,
                "title": f"Meh {film_id}",
                "year": 2000 + offset + 1,
                "rating": negative_ratings[offset % len(negative_ratings)],
                "watched": True,
                "seen": True,
                "watchlist": False,
            }
        )
    if extras:
        specs.extend(
            [
                {
                    "tmdb_id": 59,
                    "title": "Candidate 59",
                    "year": 2010,
                    "rating": None,
                    "watched": True,
                    "seen": True,
                    "watchlist": False,
                },
                {
                    "tmdb_id": 60,
                    "title": "Candidate 60",
                    "year": 2010,
                    "rating": None,
                    "watched": False,
                    "seen": False,
                    "watchlist": True,
                },
                {
                    "tmdb_id": 999,
                    "title": "External Film",
                    "year": 1999,
                    "rating": 5.0,
                    "watched": True,
                    "seen": True,
                    "watchlist": False,
                },
            ]
        )
    return specs


def _seed_session(
    client: TestClient,
    specs: list[dict[str, Any]],
    *,
    status: str = "matched",
) -> str:
    created = client.post("/sessions")
    assert created.status_code == 201, created.text
    session_id = str(created.json()["id"])
    with _session_factory(client)() as db:
        session = db.get(SessionRecord, session_id)
        assert session is not None
        for spec in specs:
            title = str(spec["title"])
            session.films.append(
                UserFilm(
                    tmdb_id=spec["tmdb_id"],
                    title=title,
                    year=spec["year"],
                    normalized_title=normalize_title(title),
                    rating=spec["rating"],
                    watched=spec["watched"],
                    seen=spec["seen"],
                    watchlist=spec["watchlist"],
                    match_status="matched",
                    matched_title=title,
                    matched_year=spec["year"],
                    match_candidates=[],
                    match_metadata={},
                )
            )
        session.status = status
        db.commit()
    return session_id


def test_get_recommendations_builds_lazily_and_serves_cached_run(
    make_client: Any, catalogue: LoadedCatalogue
) -> None:
    client = make_client(
        catalogue=catalogue,
        reliability_curve=ReliabilityCurve.identity(),
    )
    session_id = _seed_session(client, _user_specs())

    first = client.get(f"/sessions/{session_id}/recommendations")
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["session_id"] == session_id
    assert body["status"] == "ready"
    assert body["run_id"]
    assert body["model_version"].startswith("content-only-v1-")
    assert body["generated_at"]
    assert body["calibration_note"] is None

    items = body["items"]
    assert len(items) == 29
    assert [item["position"] for item in items] == list(range(1, 30))
    assert len({item["tmdb_id"] for item in items}) == 29
    assert all(31 <= item["tmdb_id"] <= 60 for item in items)
    scores = [item["score"] for item in items]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)
    for item in items:
        assert item["confidence_low"] is None
        assert item["confidence_high"] is None
        assert item["display_percent"] == min(95, int(round(item["score"] * 100)))
        assert 0 <= item["display_percent"] <= 95
        assert item["feedback"] is None
        assert item["feedback_rating"] is None
        assert item["film_metadata"]["sources"]
        assert item["film_metadata"]["tmdb_url"] == (
            f"https://www.themoviedb.org/movie/{item['tmdb_id']}"
        )
        assert item["film_metadata"]["poster_path"] == f"/poster-{item['tmdb_id']}.jpg"
        assert isinstance(item["reasons"], list)

    assert any(
        reason["kind"] == "feature" for item in items for reason in item["reasons"]
    )
    candidate_31 = next(item for item in items if item["tmdb_id"] == 31)
    neighbour_reasons = [
        reason for reason in candidate_31["reasons"] if reason["kind"] == "neighbour"
    ]
    assert neighbour_reasons
    assert neighbour_reasons[0]["label"] == "TMDB similar from Loved 1"

    second = client.get(f"/sessions/{session_id}/recommendations")
    assert second.status_code == 200
    assert second.json()["run_id"] == body["run_id"]
    assert second.json()["items"] == items

    with _session_factory(client)() as db:
        session = db.get(SessionRecord, session_id)
        assert session is not None
        assert session.status == "ready"
        runs = db.scalars(select(RecommendationRun)).all()
        assert len(runs) == 1
        assert runs[0].id == body["run_id"]
        assert runs[0].metadata_json["catalogue_version"] == "cat-api-v1"
        assert len(db.scalars(select(Recommendation)).all()) == 29


def test_get_recommendations_loads_catalogue_artifact_from_store(
    make_client: Any,
    catalogue_store: FileSystemArtifactStore,
) -> None:
    client = make_client(
        catalogue=None,
        reliability_curve=ReliabilityCurve.identity(),
        artifact_dir=catalogue_store.root,
    )
    session_id = _seed_session(client, _user_specs())

    response = client.get(f"/sessions/{session_id}/recommendations")
    assert response.status_code == 200, response.text
    assert response.json()["run_id"]
    with _session_factory(client)() as db:
        run = db.scalars(select(RecommendationRun)).one()
        assert run.metadata_json["catalogue_version"] == "cat-api-v1"


def test_get_recommendations_refuses_when_catalogue_is_unavailable(
    make_client: Any, tmp_path: Path
) -> None:
    client = make_client(
        catalogue=None,
        reliability_curve=ReliabilityCurve.identity(),
        artifact_dir=tmp_path / "empty-artifacts",
    )
    session_id = _seed_session(client, _user_specs())

    response = client.get(f"/sessions/{session_id}/recommendations")
    assert response.status_code == 503
    assert "catalogue" in response.json()["detail"].lower()
    assert "display_percent" not in response.json()

    with _session_factory(client)() as db:
        session = db.get(SessionRecord, session_id)
        assert session is not None
        assert session.status == "matched"
        assert db.scalars(select(RecommendationRun)).all() == []
        assert db.scalars(select(Recommendation)).all() == []


def test_get_recommendations_refuses_uncalibrated_percentages(
    make_client: Any, catalogue: LoadedCatalogue, tmp_path: Path
) -> None:
    client = make_client(
        catalogue=catalogue,
        reliability_curve=None,
        artifact_dir=str(tmp_path / "artifacts"),
    )
    session_id = _seed_session(client, _user_specs())

    response = client.get(f"/sessions/{session_id}/recommendations")
    assert response.status_code == 503
    detail = response.json()["detail"].lower()
    assert "reliability curve" in detail
    assert "percent" in detail
    assert "display_percent" not in response.json()

    with _session_factory(client)() as db:
        session = db.get(SessionRecord, session_id)
        assert session is not None
        assert session.status == "matched"
        assert session.model_version is None
        assert db.scalars(select(RecommendationRun)).all() == []
        assert db.scalars(select(Recommendation)).all() == []


def test_get_recommendations_rejects_sessions_with_pending_review(
    make_client: Any, catalogue: LoadedCatalogue
) -> None:
    client = make_client(
        catalogue=catalogue,
        reliability_curve=ReliabilityCurve.identity(),
    )
    created = client.post("/sessions")
    assert created.status_code == 201
    created_id = created.json()["id"]
    not_ready = client.get(f"/sessions/{created_id}/recommendations")
    assert not_ready.status_code == 409
    assert "not ready" in not_ready.json()["detail"]

    review_id = _seed_session(client, _user_specs(), status="needs_review")
    needs_review = client.get(f"/sessions/{review_id}/recommendations")
    assert needs_review.status_code == 409
    assert "resolve ambiguous or unmatched" in needs_review.json()["detail"]

    with _session_factory(client)() as db:
        assert db.scalars(select(RecommendationRun)).all() == []


def test_get_recommendations_returns_422_for_ineligible_user(
    make_client: Any, catalogue: LoadedCatalogue
) -> None:
    client = make_client(
        catalogue=catalogue,
        reliability_curve=ReliabilityCurve.identity(),
    )
    session_id = _seed_session(
        client, _user_specs(positives=3, negatives=3, extras=False)
    )

    response = client.get(f"/sessions/{session_id}/recommendations")
    assert response.status_code == 422
    body = response.json()
    assert body["reason"] == "too_few_ratings"
    assert "20 usable ratings" in body["detail"]

    with _session_factory(client)() as db:
        session = db.get(SessionRecord, session_id)
        assert session is not None
        assert session.status == "matched"
        assert session.model_version is None
        assert db.scalars(select(RecommendationRun)).all() == []


def test_feedback_updates_recommendation_without_changing_ratings(
    make_client: Any, catalogue: LoadedCatalogue
) -> None:
    client = make_client(
        catalogue=catalogue,
        reliability_curve=ReliabilityCurve.identity(),
    )
    session_id = _seed_session(client, _user_specs())
    recommendations = client.get(f"/sessions/{session_id}/recommendations")
    assert recommendations.status_code == 200, recommendations.text
    items = recommendations.json()["items"]
    first_id = items[0]["tmdb_id"]
    second_id = items[1]["tmdb_id"]
    third_id = items[2]["tmdb_id"]
    assert first_id in range(31, 61)

    seen = client.post(
        f"/sessions/{session_id}/feedback",
        json={"tmdb_id": first_id, "action": "seen", "rating": 4.5},
    )
    assert seen.status_code == 200, seen.text
    assert seen.json() == {"tmdb_id": first_id, "action": "seen", "rating": 4.5}

    refreshed = client.get(f"/sessions/{session_id}/recommendations")
    assert refreshed.status_code == 200
    refreshed_items = {item["tmdb_id"]: item for item in refreshed.json()["items"]}
    assert refreshed_items[first_id]["feedback"] == "seen"
    assert refreshed_items[first_id]["feedback_rating"] == 4.5
    assert refreshed_items[second_id]["feedback"] is None
    assert refreshed_items[second_id]["feedback_rating"] is None

    not_interested = client.post(
        f"/sessions/{session_id}/feedback",
        json={"tmdb_id": second_id, "action": "not_interested"},
    )
    assert not_interested.status_code == 200
    assert not_interested.json() == {
        "tmdb_id": second_id,
        "action": "not_interested",
        "rating": None,
    }

    seen_without_rating = client.post(
        f"/sessions/{session_id}/feedback",
        json={"tmdb_id": third_id, "action": "seen"},
    )
    assert seen_without_rating.status_code == 200
    assert seen_without_rating.json() == {
        "tmdb_id": third_id,
        "action": "seen",
        "rating": None,
    }

    with _session_factory(client)() as db:
        row = db.scalars(
            select(Recommendation).where(Recommendation.tmdb_id == first_id)
        ).one()
        assert row.feedback == "seen"
        assert row.feedback_rating == 4.5
        assert row.feedback_at is not None

        row = db.scalars(
            select(Recommendation).where(Recommendation.tmdb_id == second_id)
        ).one()
        assert row.feedback == "not_interested"
        assert row.feedback_rating is None
        assert row.feedback_at is not None

        film = db.scalars(select(UserFilm).where(UserFilm.tmdb_id == first_id)).first()
        if film is not None:
            assert film.rating is None
            assert film.watchlist is True
        assert len(db.scalars(select(UserFilm)).all()) == len(_user_specs())


def test_feedback_targets_only_the_latest_run(
    make_client: Any, catalogue: LoadedCatalogue
) -> None:
    curve = ReliabilityCurve.identity()
    client = make_client(catalogue=catalogue, reliability_curve=curve)
    session_id = _seed_session(client, _user_specs())
    first = client.get(f"/sessions/{session_id}/recommendations")
    assert first.status_code == 200, first.text
    first_run_id = first.json()["run_id"]
    tmdb_id = first.json()["items"][0]["tmdb_id"]

    with _session_factory(client)() as db:
        session = db.get(SessionRecord, session_id)
        assert session is not None
        second_run = build_and_persist_content_recommendations(
            db,
            session,
            catalogue=catalogue,
            reliability_curve=curve,
        )
        second_run_id = second_run.id

    feedback = client.post(
        f"/sessions/{session_id}/feedback",
        json={"tmdb_id": tmdb_id, "action": "seen", "rating": 5.0},
    )
    assert feedback.status_code == 200, feedback.text

    with _session_factory(client)() as db:
        old_row = db.scalars(
            select(Recommendation).where(
                Recommendation.run_id == first_run_id,
                Recommendation.tmdb_id == tmdb_id,
            )
        ).one()
        assert old_row.feedback is None
        assert old_row.feedback_rating is None
        new_row = db.scalars(
            select(Recommendation).where(
                Recommendation.run_id == second_run_id,
                Recommendation.tmdb_id == tmdb_id,
            )
        ).one()
        assert new_row.feedback == "seen"
        assert new_row.feedback_rating == 5.0


def test_feedback_errors_and_validation(
    make_client: Any, catalogue: LoadedCatalogue
) -> None:
    client = make_client(
        catalogue=catalogue,
        reliability_curve=ReliabilityCurve.identity(),
    )
    missing = client.post(
        "/sessions/does-not-exist/feedback",
        json={"tmdb_id": 31, "action": "seen"},
    )
    assert missing.status_code == 404
    assert missing.json()["detail"] == "session not found"

    session_id = _seed_session(client, _user_specs())
    no_run = client.post(
        f"/sessions/{session_id}/feedback",
        json={"tmdb_id": 31, "action": "seen"},
    )
    assert no_run.status_code == 404
    assert "no recommendations" in no_run.json()["detail"]

    built = client.get(f"/sessions/{session_id}/recommendations")
    assert built.status_code == 200

    unknown_item = client.post(
        f"/sessions/{session_id}/feedback",
        json={"tmdb_id": 999999, "action": "seen"},
    )
    assert unknown_item.status_code == 404
    assert "not in the latest run" in unknown_item.json()["detail"]

    invalid = [
        {"tmdb_id": 31, "action": "not_interested", "rating": 4.0},
        {"tmdb_id": 31, "action": "seen", "rating": 4.2},
        {"tmdb_id": 31, "action": "maybe"},
        {"tmdb_id": 0, "action": "seen"},
    ]
    for payload in invalid:
        response = client.post(f"/sessions/{session_id}/feedback", json=payload)
        assert response.status_code == 422, (payload, response.text)

    with _session_factory(client)() as db:
        rows = db.scalars(select(Recommendation)).all()
        assert all(row.feedback is None for row in rows)


def test_backtest_reports_stratified_holdout_and_persists_result(
    make_client: Any, catalogue: LoadedCatalogue
) -> None:
    client = make_client(
        catalogue=catalogue,
        reliability_curve=ReliabilityCurve.identity(),
    )
    session_id = _seed_session(client, _user_specs())

    response = client.get(f"/sessions/{session_id}/backtest")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["session_id"] == session_id
    assert body["schema_version"] == "in-app-backtest-v1"
    assert body["model"] == "content_only"
    assert body["artifact_versions"] == {"catalogue": "cat-api-v1"}
    assert body["config"]["holdout_fraction"] == 0.2
    assert body["config"]["min_ratings"] == 30
    assert body["counts"] == {
        "total_ratings": 30,
        "train_ratings": 24,
        "test_ratings": 6,
        "test_positives": 3,
        "test_negatives": 3,
    }
    metrics = body["metrics"]
    assert 0.0 <= metrics["ndcg_at_10"] <= 1.0
    assert 0.0 <= metrics["recall_at_20"] <= 1.0
    assert 0.0 <= metrics["brier"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0
    assert body["generated_at"]

    with _session_factory(client)() as db:
        session = db.get(SessionRecord, session_id)
        assert session is not None
        assert session.status == "matched"
        stored = session.metadata_json["backtest"]
        assert stored["metrics"] == metrics
        assert stored["counts"] == body["counts"]
        assert stored["fingerprint"]

    cached = client.get(f"/sessions/{session_id}/backtest")
    assert cached.status_code == 200
    assert cached.json() == body


def test_backtest_requires_30_usable_ratings(
    make_client: Any, catalogue: LoadedCatalogue
) -> None:
    client = make_client(
        catalogue=catalogue,
        reliability_curve=ReliabilityCurve.identity(),
    )
    # 15 + 14 mapped ratings plus one external (unmapped) rating: only 29 are usable.
    session_id = _seed_session(
        client, _user_specs(positives=15, negatives=14, extras=True)
    )

    response = client.get(f"/sessions/{session_id}/backtest")
    assert response.status_code == 422
    body = response.json()
    assert body["reason"] == "too_few_ratings"
    assert "30" in body["detail"]
    assert "29" in body["detail"]

    with _session_factory(client)() as db:
        session = db.get(SessionRecord, session_id)
        assert session is not None
        assert "backtest" not in session.metadata_json


def test_backtest_rejects_unready_sessions_and_missing_session(
    make_client: Any, catalogue: LoadedCatalogue
) -> None:
    client = make_client(
        catalogue=catalogue,
        reliability_curve=ReliabilityCurve.identity(),
    )
    missing = client.get("/sessions/does-not-exist/backtest")
    assert missing.status_code == 404

    created = client.post("/sessions")
    assert created.status_code == 201
    not_ready = client.get(f"/sessions/{created.json()['id']}/backtest")
    assert not_ready.status_code == 409
    assert "not ready" in not_ready.json()["detail"]

    review_id = _seed_session(client, _user_specs(), status="needs_review")
    needs_review = client.get(f"/sessions/{review_id}/backtest")
    assert needs_review.status_code == 409
    assert "resolve ambiguous or unmatched" in needs_review.json()["detail"]
