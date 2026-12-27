from __future__ import annotations

from functools import lru_cache

from redis import Redis
from rq import Queue
from sqlalchemy.orm import Session, sessionmaker

from letty.config import Settings
from letty.db import build_engine, build_session_factory
from letty.import_service import (
    compute_counts,
    mark_failed,
    match_pending_films,
    store_upload,
)
from letty.models import SessionRecord
from letty.schemas import MatchCounts, UploadRatingsIn
from letty.tmdb import (
    TmdbClient,
    TmdbError,
    TmdbNotConfiguredError,
    build_tmdb_client,
)

QUEUE_NAME = "letty"
JOB_TIMEOUT_SECONDS = 900


class QueueUnavailableError(RuntimeError):
    pass


@lru_cache(maxsize=4)
def _job_session_factory(database_url: str) -> sessionmaker[Session]:
    engine = build_engine(database_url)
    return build_session_factory(engine)


def enqueue_matching(session_id: str, settings: Settings) -> None:
    try:
        connection = Redis.from_url(settings.redis_url)
        queue = Queue(QUEUE_NAME, connection=connection, default_timeout=JOB_TIMEOUT_SECONDS)
        queue.enqueue("letty.jobs.match_session_job", session_id)
    except Exception as exc:  # redis raises several connection/pool exception types
        raise QueueUnavailableError(f"could not enqueue matching job: {exc}") from exc


def match_session_job(session_id: str) -> None:
    """RQ entry point: match a session's pending films using the configured TMDB client."""
    settings = Settings()
    factory = _job_session_factory(settings.database_url)
    with factory() as db:
        session = db.get(SessionRecord, session_id)
        if session is None:
            return
        client = build_tmdb_client(settings)
        if client is None:
            mark_failed(db, session_id, "TMDB is not configured on the worker.")
            return
        try:
            match_pending_films(db, session, client)
        except TmdbError as exc:
            db.rollback()
            mark_failed(db, session_id, f"TMDB matching failed: {exc}")
        except Exception as exc:  # keep the session inspectable even on unexpected failures
            db.rollback()
            mark_failed(db, session_id, f"Matching failed: {type(exc).__name__}: {exc}")


def upload_and_match(
    db: Session,
    session: SessionRecord,
    payload: UploadRatingsIn,
    *,
    settings: Settings,
    tmdb_client: TmdbClient | None,
) -> tuple[MatchCounts, bool]:
    """Store an upload, then enqueue matching or run it inline.

    Returns (counts, completed). On failure the session is marked failed where possible and
    the error is re-raised for the API to map to an HTTP status.
    """
    if settings.queue_mode == "inline" and tmdb_client is None:
        # Do not wipe an existing film set if we already know matching cannot run.
        raise TmdbNotConfiguredError(
            "TMDB is not configured. Set LETTY_TMDB_API_KEY or "
            "LETTY_TMDB_BEARER_TOKEN on the API."
        )

    initial_status = "queued" if settings.queue_mode == "rq" else "matching"
    store_upload(
        db,
        session,
        payload,
        max_rows=settings.max_upload_rows,
        initial_status=initial_status,
    )

    if settings.queue_mode == "rq":
        try:
            enqueue_matching(session.id, settings)
        except QueueUnavailableError as exc:
            mark_failed(db, session.id, str(exc))
            raise
        return compute_counts(session), False

    if tmdb_client is None:  # defensive; checked above
        mark_failed(db, session.id, "TMDB is not configured on the API.")
        raise TmdbNotConfiguredError("TMDB is not configured.")

    try:
        counts = match_pending_films(db, session, tmdb_client)
    except TmdbError as exc:
        db.rollback()
        mark_failed(db, session.id, f"TMDB matching failed: {exc}")
        raise
    except Exception as exc:
        db.rollback()
        mark_failed(db, session.id, f"Matching failed: {type(exc).__name__}: {exc}")
        raise
    return counts, True
