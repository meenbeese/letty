from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from letty import jobs
from letty.artifacts import FileSystemArtifactStore
from letty.catalogue import CatalogueConfig, build_catalogue_artifact
from letty.config import Settings
from letty.db import build_engine, build_session_factory
from letty.modeling.calibration import ReliabilityCurve
from letty.models import Base, Recommendation, RecommendationRun, SessionRecord, UserFilm
from letty.normalize import normalize_title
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


def _write_catalogue(tmp_path: Path) -> FileSystemArtifactStore:
    store = FileSystemArtifactStore(tmp_path / "artifacts")
    build_catalogue_artifact(
        store,
        _CatalogueClient(_catalogue_films()),
        config=CatalogueConfig(vote_floor=50, min_df=1),
        version="cat-jobs-v1",
        created_at=datetime.now(UTC),
    )
    return store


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


def _add_films(session: SessionRecord, specs: list[dict[str, Any]]) -> None:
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
        _add_films(session, specs)
        session.status = status
        db.commit()
    return session_id


def _seed_file_session(
    tmp_path: Path,
    specs: list[dict[str, Any]],
    *,
    status: str = "scoring",
) -> tuple[str, str]:
    database_url = f"sqlite:///{tmp_path / 'jobs.db'}"
    engine = build_engine(database_url)
    Base.metadata.create_all(bind=engine)
    factory = build_session_factory(engine)
    with factory() as db:
        session = SessionRecord(status=status)
        _add_films(session, specs)
        db.add(session)
        db.commit()
        session_id = session.id
    engine.dispose()
    return database_url, session_id


def _query_session(
    database_url: str, session_id: str
) -> tuple[str, str | None, list[RecommendationRun]]:
    engine = build_engine(database_url)
    factory = build_session_factory(engine)
    with factory() as db:
        session = db.get(SessionRecord, session_id)
        assert session is not None
        runs = list(
            db.scalars(
                select(RecommendationRun)
                .where(RecommendationRun.session_id == session_id)
                .options(selectinload(RecommendationRun.recommendations))
            ).all()
        )
        result = (session.status, session.error, runs)
    engine.dispose()
    return result


def test_rq_mode_enqueues_scoring_job_and_worker_completes_idempotently(
    make_client: Any, monkeypatch: Any, tmp_path: Path
) -> None:
    store = _write_catalogue(tmp_path)
    curve = ReliabilityCurve.identity()
    enqueued: list[str] = []
    monkeypatch.setattr(
        "letty.jobs.enqueue_recommendations",
        lambda session_id, settings: enqueued.append(session_id),
    )
    database_url = f"sqlite:///{tmp_path / 'api.db'}"
    client = make_client(
        catalogue=None,
        reliability_curve=curve,
        queue_mode="rq",
        database_url=database_url,
        artifact_dir=store.root,
    )
    session_id = _seed_session(client, _user_specs())

    queued = client.get(f"/sessions/{session_id}/recommendations")
    assert queued.status_code == 202, queued.text
    body = queued.json()
    assert body == {
        "session_id": session_id,
        "status": "scoring",
        "run_id": None,
        "model_version": None,
        "generated_at": None,
        "calibration_note": None,
        "items": [],
    }
    assert enqueued == [session_id]

    polled = client.get(f"/sessions/{session_id}/recommendations")
    assert polled.status_code == 202
    assert polled.json()["status"] == "scoring"
    assert polled.json()["items"] == []
    assert enqueued == [session_id]

    worker_settings = Settings(
        _env_file=None,
        environment="test",
        database_url=database_url,
        queue_mode="rq",
        artifact_dir=store.root,
        tmdb_bearer_token=None,
        cors_origins="",
    )
    run_id = jobs.recommend_session_job(
        session_id,
        settings=worker_settings,
        reliability_curve=curve,
    )
    assert run_id is not None

    ready = client.get(f"/sessions/{session_id}/recommendations")
    assert ready.status_code == 200, ready.text
    ready_body = ready.json()
    assert ready_body["status"] == "ready"
    assert ready_body["run_id"] == run_id
    assert len(ready_body["items"]) == 20
    assert [item["position"] for item in ready_body["items"]] == list(range(1, 21))

    retried_run_id = jobs.recommend_session_job(
        session_id,
        settings=worker_settings,
        reliability_curve=curve,
    )
    assert retried_run_id == run_id

    status, error, runs = _query_session(database_url, session_id)
    assert status == "ready"
    assert error is None
    assert len(runs) == 1
    assert len(runs[0].recommendations) == 20


def test_rq_enqueue_failure_marks_session_failed(
    make_client: Any, monkeypatch: Any, tmp_path: Path
) -> None:
    def fail(_session_id: str, _settings: Any) -> None:
        raise jobs.QueueUnavailableError("redis down")

    store = _write_catalogue(tmp_path)
    monkeypatch.setattr("letty.jobs.enqueue_recommendations", fail)
    client = make_client(
        catalogue=None,
        reliability_curve=ReliabilityCurve.identity(),
        queue_mode="rq",
        database_url=f"sqlite:///{tmp_path / 'api.db'}",
        artifact_dir=store.root,
    )
    session_id = _seed_session(client, _user_specs())

    response = client.get(f"/sessions/{session_id}/recommendations")
    assert response.status_code == 503
    assert "redis down" in response.json()["detail"]

    with _session_factory(client)() as db:
        session = db.get(SessionRecord, session_id)
        assert session is not None
        assert session.status == "failed"
        assert session.error is not None and "redis down" in session.error
        assert db.scalars(select(RecommendationRun)).all() == []


def test_rq_mode_refuses_uncalibrated_jobs_without_enqueueing(
    make_client: Any, monkeypatch: Any, tmp_path: Path
) -> None:
    store = _write_catalogue(tmp_path)
    enqueued: list[str] = []
    monkeypatch.setattr(
        "letty.jobs.enqueue_recommendations",
        lambda session_id, settings: enqueued.append(session_id),
    )
    client = make_client(
        catalogue=None,
        reliability_curve=None,
        queue_mode="rq",
        database_url=f"sqlite:///{tmp_path / 'api.db'}",
        artifact_dir=store.root,
    )
    session_id = _seed_session(client, _user_specs())

    response = client.get(f"/sessions/{session_id}/recommendations")
    assert response.status_code == 503
    assert "reliability curve" in response.json()["detail"].lower()
    assert enqueued == []
    with _session_factory(client)() as db:
        session = db.get(SessionRecord, session_id)
        assert session is not None
        assert session.status == "matched"
        assert db.scalars(select(RecommendationRun)).all() == []


def test_worker_retry_after_transient_failure_is_idempotent(
    monkeypatch: Any, tmp_path: Path
) -> None:
    store = _write_catalogue(tmp_path)
    database_url, session_id = _seed_file_session(tmp_path, _user_specs())
    worker_settings = Settings(
        _env_file=None,
        environment="test",
        database_url=database_url,
        queue_mode="rq",
        artifact_dir=store.root,
        tmdb_bearer_token=None,
        cors_origins="",
    )
    curve = ReliabilityCurve.identity()
    original_build = jobs.build_and_persist_content_recommendations
    attempts = 0

    def flaky(*args: Any, **kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient boom")
        return original_build(*args, **kwargs)

    monkeypatch.setattr(jobs, "build_and_persist_content_recommendations", flaky)

    with pytest.raises(RuntimeError, match="transient boom"):
        jobs.recommend_session_job(
            session_id,
            settings=worker_settings,
            reliability_curve=curve,
        )

    status, error, runs = _query_session(database_url, session_id)
    assert status == "failed"
    assert error is not None and "RuntimeError: transient boom" in error
    assert runs == []

    run_id = jobs.recommend_session_job(
        session_id,
        settings=worker_settings,
        reliability_curve=curve,
    )
    assert run_id is not None
    status, error, runs = _query_session(database_url, session_id)
    assert status == "ready"
    assert error is None
    assert len(runs) == 1
    assert attempts == 2

    assert (
        jobs.recommend_session_job(
            session_id,
            settings=worker_settings,
            reliability_curve=curve,
        )
        == run_id
    )
    assert attempts == 2
    status, error, runs = _query_session(database_url, session_id)
    assert status == "ready"
    assert error is None
    assert len(runs) == 1


def test_worker_marks_missing_curve_and_ineligible_sessions_failed(tmp_path: Path) -> None:
    store = _write_catalogue(tmp_path)
    database_url, missing_curve_session = _seed_file_session(tmp_path, _user_specs())
    worker_settings = Settings(
        _env_file=None,
        environment="test",
        database_url=database_url,
        queue_mode="rq",
        artifact_dir=store.root,
        tmdb_bearer_token=None,
        cors_origins="",
    )

    assert jobs.recommend_session_job(missing_curve_session, settings=worker_settings) is None
    status, error, runs = _query_session(database_url, missing_curve_session)
    assert status == "failed"
    assert error is not None and "reliability curve" in error
    assert runs == []

    engine = build_engine(database_url)
    factory = build_session_factory(engine)
    with factory() as db:
        ineligible = SessionRecord(status="scoring")
        _add_films(
            ineligible,
            _user_specs(positives=3, negatives=3, extras=False),
        )
        db.add(ineligible)
        db.commit()
        ineligible_id = ineligible.id
    engine.dispose()

    result = jobs.recommend_session_job(
        ineligible_id,
        settings=worker_settings,
        reliability_curve=ReliabilityCurve.identity(),
    )
    assert result is None
    status, error, runs = _query_session(database_url, ineligible_id)
    assert status == "failed"
    assert error is not None and "20 usable ratings" in error
    assert runs == []


def test_worker_skips_sessions_not_awaiting_scoring(tmp_path: Path) -> None:
    store = _write_catalogue(tmp_path)
    database_url, session_id = _seed_file_session(
        tmp_path, _user_specs(), status="needs_review"
    )
    worker_settings = Settings(
        _env_file=None,
        environment="test",
        database_url=database_url,
        queue_mode="rq",
        artifact_dir=store.root,
        tmdb_bearer_token=None,
        cors_origins="",
    )

    assert jobs.recommend_session_job(session_id, settings=worker_settings) is None
    status, error, runs = _query_session(database_url, session_id)
    assert status == "needs_review"
    assert error is None
    assert runs == []
    assert jobs.recommend_session_job("missing-session", settings=worker_settings) is None


def test_enqueue_recommendations_uses_rq_retry(monkeypatch: Any) -> None:
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class FakeQueue:
        def __init__(self, name: str, *, connection: Any, default_timeout: int) -> None:
            assert name == jobs.QUEUE_NAME
            assert connection == "redis-connection"
            assert default_timeout == jobs.JOB_TIMEOUT_SECONDS

        def enqueue(self, func: str, *args: Any, **kwargs: Any) -> None:
            calls.append((func, args, kwargs))

    monkeypatch.setattr("letty.jobs.Redis.from_url", lambda url: "redis-connection")
    monkeypatch.setattr("letty.jobs.Queue", FakeQueue)
    settings = Settings(_env_file=None, redis_url="redis://example:6379/0")

    jobs.enqueue_recommendations("session-1", settings)

    assert len(calls) == 1
    func, args, kwargs = calls[0]
    assert func == "letty.jobs.recommend_session_job"
    assert args == ("session-1",)
    retry = kwargs["retry"]
    assert retry.max == 3
    assert retry.intervals == [10, 30, 60]


def test_worker_loads_catalogue_artifact_from_settings(tmp_path: Path) -> None:
    store = _write_catalogue(tmp_path)
    database_url, session_id = _seed_file_session(tmp_path, _user_specs())
    worker_settings = Settings(
        _env_file=None,
        environment="test",
        database_url=database_url,
        queue_mode="rq",
        artifact_dir=store.root,
        tmdb_bearer_token=None,
        cors_origins="",
    )

    run_id = jobs.recommend_session_job(
        session_id,
        settings=worker_settings,
        reliability_curve=ReliabilityCurve.identity(),
    )
    assert run_id is not None
    engine = build_engine(database_url)
    factory = build_session_factory(engine)
    with factory() as db:
        run = db.get(RecommendationRun, run_id)
        assert run is not None
        assert run.session_id == session_id
        assert run.metadata_json["catalogue_version"] == "cat-jobs-v1"
        assert db.scalars(select(Recommendation)).all()
    engine.dispose()


def _redis_connection() -> Any:
    import os

    from redis import Redis
    from redis.exceptions import RedisError

    redis_url = os.environ.get("LETTY_TEST_REDIS_URL", "redis://localhost:6379/15")
    connection = Redis.from_url(
        redis_url,
        socket_connect_timeout=0.5,
        socket_timeout=5,
    )
    try:
        connection.ping()
    except RedisError as exc:
        connection.close()
        pytest.skip(f"Redis integration server unavailable at {redis_url}: {exc}")
    connection.flushdb()
    return connection, redis_url


@pytest.mark.redis_integration
def test_real_redis_rq_enqueue_stores_matching_job() -> None:
    from rq import Queue

    from letty.config import Settings

    connection, redis_url = _redis_connection()
    try:
        settings = Settings(
            _env_file=None,
            environment="test",
            queue_mode="rq",
            redis_url=redis_url,
        )
        jobs.enqueue_matching("session-match-redis", settings)
        queue = Queue(
            jobs.QUEUE_NAME,
            connection=connection,
            default_timeout=jobs.JOB_TIMEOUT_SECONDS,
        )
        assert queue.count == 1
        queued = queue.get_jobs()
        assert len(queued) == 1
        assert queued[0].func_name == "letty.jobs.match_session_job"
        assert tuple(queued[0].args) == ("session-match-redis",)
    finally:
        connection.flushdb()
        connection.close()


@pytest.mark.redis_integration
def test_real_redis_rq_worker_processes_recommendation_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rq import Queue, SimpleWorker

    from letty.modeling.calibration import publish_reliability_curve

    connection, redis_url = _redis_connection()
    try:
        store = _write_catalogue(tmp_path)
        publish_reliability_curve(
            store,
            ReliabilityCurve.identity(),
            version="curve-redis-v1",
            created_at=datetime.now(UTC),
        )
        database_url, session_id = _seed_file_session(
            tmp_path, _user_specs(), status="scoring"
        )
        settings = Settings(
            _env_file=None,
            environment="test",
            database_url=database_url,
            queue_mode="rq",
            redis_url=redis_url,
            artifact_dir=store.root,
            tmdb_api_key=None,
            tmdb_bearer_token=None,
            cors_origins="",
        )
        # The worker job builds Settings() itself; point it at this test's stack.
        monkeypatch.setenv("LETTY_ENVIRONMENT", "test")
        monkeypatch.setenv("LETTY_DATABASE_URL", database_url)
        monkeypatch.setenv("LETTY_QUEUE_MODE", "rq")
        monkeypatch.setenv("LETTY_REDIS_URL", redis_url)
        monkeypatch.setenv("LETTY_ARTIFACT_DIR", str(store.root))
        monkeypatch.setenv("LETTY_ARTIFACT_STORE", "filesystem")
        monkeypatch.setenv("LETTY_TMDB_API_KEY", "")
        monkeypatch.setenv("LETTY_TMDB_BEARER_TOKEN", "")
        monkeypatch.setenv("LETTY_CORS_ORIGINS", "")

        jobs.enqueue_recommendations(session_id, settings)
        queue = Queue(
            jobs.QUEUE_NAME,
            connection=connection,
            default_timeout=jobs.JOB_TIMEOUT_SECONDS,
        )
        assert queue.count == 1
        queued = queue.get_jobs()
        assert len(queued) == 1
        assert queued[0].func_name == "letty.jobs.recommend_session_job"
        assert tuple(queued[0].args) == (session_id,)

        SimpleWorker([queue], connection=connection).work(burst=True)

        assert queue.count == 0
        status, error, runs = _query_session(database_url, session_id)
        assert status == "ready"
        assert error is None
        assert len(runs) == 1
        assert len(runs[0].recommendations) == 20
    finally:
        connection.flushdb()
        connection.close()
