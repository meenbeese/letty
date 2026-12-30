from __future__ import annotations

from functools import lru_cache

from redis import Redis
from rq import Queue, Retry
from sqlalchemy.orm import Session, sessionmaker

from letty.artifacts import (
    ArtifactError,
    ArtifactStore,
    FileSystemArtifactStore,
    S3ArtifactStore,
)
from letty.candidates import CandidatePoolConfig
from letty.catalogue import LoadedCatalogue, load_catalogue_artifact
from letty.cf import LoadedSvdppItemFactors, load_svdpp_item_factors
from letty.config import Settings
from letty.db import build_engine, build_session_factory
from letty.import_service import (
    compute_counts,
    mark_failed,
    match_pending_films,
    store_upload,
)
from letty.modeling.calibration import ReliabilityCurve, load_reliability_curve
from letty.modeling.content import IneligibleUserError
from letty.models import SessionRecord
from letty.recommendations import (
    RecommendationsUnavailableError,
    build_and_persist_content_recommendations,
    latest_recommendation_run,
)
from letty.schemas import MatchCounts, UploadRatingsIn
from letty.status import SessionStatus
from letty.tmdb import (
    TmdbClient,
    TmdbError,
    TmdbNotConfiguredError,
    build_tmdb_client,
)

QUEUE_NAME = "letty"
JOB_TIMEOUT_SECONDS = 900
RECOMMENDATION_JOB_RETRY = Retry(max=3, interval=[10, 30, 60])


class QueueUnavailableError(RuntimeError):
    pass


@lru_cache(maxsize=4)
def _job_session_factory(database_url: str) -> sessionmaker[Session]:
    engine = build_engine(database_url)
    return build_session_factory(engine)


def _artifact_store(settings: Settings) -> ArtifactStore:
    if settings.artifact_store == "s3":
        if not settings.artifact_s3_bucket:
            raise ArtifactError(
                "LETTY_ARTIFACT_S3_BUCKET is required when artifact_store=s3"
            )
        return S3ArtifactStore(
            settings.artifact_s3_bucket,
            prefix=settings.artifact_s3_prefix,
            endpoint_url=settings.artifact_s3_endpoint_url,
            region_name=settings.artifact_s3_region,
        )
    return FileSystemArtifactStore(settings.artifact_dir)


def enqueue_matching(session_id: str, settings: Settings) -> None:
    try:
        connection = Redis.from_url(settings.redis_url)
        queue = Queue(QUEUE_NAME, connection=connection, default_timeout=JOB_TIMEOUT_SECONDS)
        queue.enqueue("letty.jobs.match_session_job", session_id)
    except Exception as exc:  # redis raises several connection/pool exception types
        raise QueueUnavailableError(f"could not enqueue matching job: {exc}") from exc


def enqueue_recommendations(
    session_id: str,
    settings: Settings,
    candidate_config: CandidatePoolConfig | None = None,
) -> None:
    try:
        connection = Redis.from_url(settings.redis_url)
        queue = Queue(QUEUE_NAME, connection=connection, default_timeout=JOB_TIMEOUT_SECONDS)
        queue.enqueue(
            "letty.jobs.recommend_session_job",
            session_id,
            candidate_config=candidate_config,
            retry=RECOMMENDATION_JOB_RETRY,
        )
    except Exception as exc:  # redis raises several connection/pool exception types
        raise QueueUnavailableError(f"could not enqueue recommendation job: {exc}") from exc


def start_recommendation_scoring(
    db: Session,
    session: SessionRecord,
    settings: Settings,
    candidate_config: CandidatePoolConfig | None = None,
) -> None:
    """Mark a session as scoring and enqueue its recommendation job."""
    if session.id is None:
        raise ValueError("session must be persisted before scoring")
    session.status = SessionStatus.SCORING
    session.error = None
    db.commit()

    try:
        if candidate_config is None:
            enqueue_recommendations(session.id, settings)
        else:
            enqueue_recommendations(session.id, settings, candidate_config)
    except QueueUnavailableError as exc:
        mark_failed(db, session.id, str(exc))
        raise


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
            match_pending_films(
                db, session, client, max_workers=settings.tmdb_search_concurrency
            )
        except TmdbError as exc:
            db.rollback()
            mark_failed(db, session_id, f"TMDB matching failed: {exc}")
        except Exception as exc:  # keep the session inspectable even on unexpected failures
            db.rollback()
            mark_failed(db, session_id, f"Matching failed: {type(exc).__name__}: {exc}")


def _load_worker_catalogue(settings: Settings) -> LoadedCatalogue:
    try:
        store = _artifact_store(settings)
        return load_catalogue_artifact(store)
    except ArtifactError as exc:
        raise RecommendationsUnavailableError(
            f"TMDB catalogue artifact is unavailable: {exc}"
        ) from exc


def _load_worker_svdpp(settings: Settings) -> LoadedSvdppItemFactors | None:
    try:
        store = _artifact_store(settings)
        return load_svdpp_item_factors(store)
    except ArtifactError:
        return None


def _load_worker_reliability_curve(settings: Settings) -> ReliabilityCurve:
    try:
        store = _artifact_store(settings)
        return load_reliability_curve(store).curve
    except ArtifactError as exc:
        raise RecommendationsUnavailableError(
            f"global reliability curve is unavailable: {exc}"
        ) from exc


def recommend_session_job(
    session_id: str,
    *,
    settings: Settings | None = None,
    catalogue: LoadedCatalogue | None = None,
    reliability_curve: ReliabilityCurve | None = None,
    svdpp_item_factors: LoadedSvdppItemFactors | None = None,
    candidate_config: CandidatePoolConfig | None = None,
) -> str | None:
    """RQ entry point: build and persist recommendations for a session.

    The job is idempotent: an existing recommendation run is returned instead of rebuilding.
    Permanent input/configuration failures mark the session failed; unexpected failures are
    marked failed and re-raised so RQ can apply the configured retry policy.
    """
    resolved_settings = settings or Settings()
    factory = _job_session_factory(resolved_settings.database_url)
    with factory() as db:
        session = db.get(SessionRecord, session_id)
        if session is None:
            return None

        existing = latest_recommendation_run(db, session)
        if existing is not None:
            existing_filters = (
                existing.metadata_json.get("candidate_pool", {}).get("filters")
                if isinstance(existing.metadata_json, dict)
                else None
            )
            requested_filters = (
                {
                    "genres": list(candidate_config.genres),
                    "languages": list(candidate_config.languages),
                    "certifications": list(candidate_config.certifications),
                    "year_min": candidate_config.year_min,
                    "year_max": candidate_config.year_max,
                    "runtime_min": candidate_config.runtime_min,
                    "runtime_max": candidate_config.runtime_max,
                }
                if candidate_config is not None
                else None
            )
            if candidate_config is None and (
                session.status != SessionStatus.READY or session.error is not None
            ):
                session.status = SessionStatus.READY
                session.error = None
                db.commit()
            if candidate_config is None or existing_filters == requested_filters:
                return existing.id

        if session.status not in {
            SessionStatus.SCORING,
            SessionStatus.MATCHED,
            SessionStatus.FAILED,
        }:
            return None

        try:
            resolved_catalogue = (
                catalogue if catalogue is not None else _load_worker_catalogue(resolved_settings)
            )
            if reliability_curve is None:
                resolved_reliability_curve = _load_worker_reliability_curve(resolved_settings)
            else:
                resolved_reliability_curve = reliability_curve
            resolved_svdpp = (
                svdpp_item_factors
                if svdpp_item_factors is not None
                else _load_worker_svdpp(resolved_settings)
            )
            run = build_and_persist_content_recommendations(
                db,
                session,
                catalogue=resolved_catalogue,
                reliability_curve=resolved_reliability_curve,
                svdpp_item_factors=resolved_svdpp,
                candidate_config=candidate_config,
            )
            return run.id
        except (RecommendationsUnavailableError, IneligibleUserError) as exc:
            db.rollback()
            mark_failed(db, session_id, f"Recommendation scoring failed: {exc}")
            return None
        except Exception as exc:
            db.rollback()
            mark_failed(
                db,
                session_id,
                f"Recommendation scoring failed: {type(exc).__name__}: {exc}",
            )
            raise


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

    initial_status = (
        SessionStatus.QUEUED if settings.queue_mode == "rq" else SessionStatus.MATCHING
    )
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
        counts = match_pending_films(
            db, session, tmdb_client, max_workers=settings.tmdb_search_concurrency
        )
    except TmdbError as exc:
        db.rollback()
        mark_failed(db, session.id, f"TMDB matching failed: {exc}")
        raise
    except Exception as exc:
        db.rollback()
        mark_failed(db, session.id, f"Matching failed: {type(exc).__name__}: {exc}")
        raise
    return counts, True
