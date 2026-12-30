from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Annotated, Literal, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.orm import Session

from letty.artifacts import ArtifactError, ArtifactStore
from letty.backtest import current_persisted_backtest, get_or_build_session_backtest
from letty.candidates import CandidatePoolConfig
from letty.catalogue import CATALOGUE_ARTIFACT_KIND, LoadedCatalogue, load_catalogue_artifact
from letty.cf import CF_ARTIFACT_KIND, LoadedSvdppItemFactors, load_svdpp_item_factors
from letty.config import Settings
from letty.db import get_db
from letty.import_service import (
    compute_counts,
    confirm_matches,
    get_session,
    ignore_review_film,
    review_items,
    search_review_candidates,
    unsupported_items,
)
from letty.jobs import start_recommendation_scoring, upload_and_match
from letty.modeling.calibration import (
    RELIABILITY_CURVE_ARTIFACT_KIND,
    ReliabilityCurve,
    load_reliability_curve,
)
from letty.models import RecommendationRun, SessionRecord
from letty.recommendations import (
    RecommendationsUnavailableError,
    apply_recommendation_feedback,
    build_and_persist_content_recommendations,
    latest_recommendation_run,
)
from letty.schemas import (
    BacktestResponse,
    ConfirmMatchesIn,
    FeedbackIn,
    FeedbackOut,
    IgnoreMatchIn,
    MatchesResponse,
    MatchSearchIn,
    ReasonOut,
    RecommendationOut,
    RecommendationsResponse,
    SessionOut,
    UploadRatingsIn,
    UploadResponse,
)
from letty.status import SessionStatus
from letty.tmdb import TmdbClient, TmdbNotConfiguredError

router = APIRouter(prefix="/sessions", tags=["sessions"])


def _settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def _tmdb_client(request: Request) -> TmdbClient | None:
    client: TmdbClient | None = request.app.state.tmdb_client
    return client


def _cached_artifact[CachedT](
    request: Request, kind: str, loader: Callable[[str], CachedT]
) -> CachedT:
    """Load an artifact payload once per resolved version, cached on app.state.

    Resolving the manifest per call is cheap (small JSON files) and keeps the
    cache honest: publishing a new version — or the cached one expiring, which
    makes resolve fall back or fail — changes the version and reloads. Payload
    loads happen under a lock so concurrent first requests single-flight.
    """
    store: ArtifactStore = request.app.state.artifact_store
    manifest = store.resolve(kind)
    cache: dict[str, tuple[str, object]] = request.app.state.artifact_cache
    lock: threading.Lock = request.app.state.artifact_cache_lock
    with lock:
        entry = cache.get(kind)
        if entry is not None and entry[0] == manifest.version:
            return cast(CachedT, entry[1])
        loaded = loader(manifest.version)
        cache[kind] = (manifest.version, loaded)
        return loaded


def _catalogue(request: Request) -> LoadedCatalogue:
    injected: LoadedCatalogue | None = request.app.state.catalogue
    if injected is not None:
        return injected
    store: ArtifactStore = request.app.state.artifact_store
    try:
        return _cached_artifact(
            request,
            CATALOGUE_ARTIFACT_KIND,
            lambda version: load_catalogue_artifact(store, version=version),
        )
    except ArtifactError as exc:
        raise RecommendationsUnavailableError(
            f"TMDB catalogue artifact is unavailable: {exc}"
        ) from exc


def _catalogue_version(request: Request) -> str:
    """Resolve the current catalogue version without loading its payload."""
    injected: LoadedCatalogue | None = request.app.state.catalogue
    if injected is not None:
        return injected.manifest.version
    store: ArtifactStore = request.app.state.artifact_store
    try:
        return store.resolve(CATALOGUE_ARTIFACT_KIND).version
    except ArtifactError as exc:
        raise RecommendationsUnavailableError(
            f"TMDB catalogue artifact is unavailable: {exc}"
        ) from exc


def _reliability_curve(request: Request) -> ReliabilityCurve:
    injected: ReliabilityCurve | None = request.app.state.reliability_curve
    if injected is not None:
        return injected
    store: ArtifactStore = request.app.state.artifact_store
    try:
        return _cached_artifact(
            request,
            RELIABILITY_CURVE_ARTIFACT_KIND,
            lambda version: load_reliability_curve(store, version=version).curve,
        )
    except ArtifactError as exc:
        raise RecommendationsUnavailableError(
            "global reliability curve is unavailable; refusing to display uncalibrated "
            f"percentages: {exc}"
        ) from exc


def _svdpp_item_factors(request: Request) -> LoadedSvdppItemFactors | None:
    injected: LoadedSvdppItemFactors | None = request.app.state.svdpp_item_factors
    if injected is not None:
        return injected
    store: ArtifactStore = request.app.state.artifact_store
    try:
        return _cached_artifact(
            request,
            CF_ARTIFACT_KIND,
            lambda version: load_svdpp_item_factors(store, version=version),
        )
    except ArtifactError:
        return None


DbDep = Annotated[Session, Depends(get_db)]
SettingsDep = Annotated[Settings, Depends(_settings)]
TmdbClientDep = Annotated[TmdbClient | None, Depends(_tmdb_client)]


def _enrich_recommendation_metadata(
    db: Session, run: RecommendationRun, catalogue: LoadedCatalogue
) -> None:
    by_tmdb_id = {film.tmdb_id: film for film in catalogue.films}
    changed = False
    for item in run.recommendations:
        film = by_tmdb_id.get(item.tmdb_id)
        if film is None:
            continue
        metadata = dict(item.film_metadata or {})
        if not metadata.get("overview") and film.overview:
            metadata["overview"] = film.overview
            item.film_metadata = metadata
            changed = True
    if changed:
        db.commit()
        db.refresh(run)


def _recommendations_response(
    session: SessionRecord, run: RecommendationRun | None
) -> RecommendationsResponse:
    items = (
        [
            RecommendationOut(
                tmdb_id=item.tmdb_id,
                position=item.position,
                title=item.title,
                year=item.year,
                score=item.score,
                confidence_low=item.ci_low,
                confidence_high=item.ci_high,
                display_percent=item.display_percent,
                reasons=[ReasonOut.model_validate(reason) for reason in item.reasons],
                feedback=cast(Literal["seen", "not_interested"] | None, item.feedback),
                feedback_rating=item.feedback_rating,
                film_metadata=dict(item.film_metadata or {}),
            )
            for item in sorted(run.recommendations, key=lambda row: row.position)
            if item.feedback != "not_interested"
        ]
        if run is not None
        else []
    )
    return RecommendationsResponse(
        session_id=session.id,
        status=session.status,
        run_id=run.id if run is not None else None,
        model_version=run.model_version if run is not None else None,
        generated_at=run.created_at if run is not None else None,
        calibration_note=None,
        items=items,
    )


@router.post("", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
def create_session(db: DbDep) -> SessionRecord:
    session = SessionRecord()
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


@router.get("/{session_id}", response_model=SessionOut)
def read_session(session_id: str, db: DbDep) -> SessionRecord:
    return get_session(db, session_id)


@router.post("/{session_id}/ratings", response_model=UploadResponse)
def upload_ratings(
    session_id: str,
    payload: UploadRatingsIn,
    response: Response,
    db: DbDep,
    settings: SettingsDep,
    tmdb_client: TmdbClientDep,
) -> UploadResponse:
    session = get_session(db, session_id)
    counts, completed = upload_and_match(
        db, session, payload, settings=settings, tmdb_client=tmdb_client
    )
    response.status_code = status.HTTP_200_OK if completed else status.HTTP_202_ACCEPTED
    return UploadResponse(
        session=SessionOut.model_validate(session),
        counts=counts,
        completed=completed,
    )


@router.get("/{session_id}/matches", response_model=MatchesResponse)
def list_matches(session_id: str, db: DbDep) -> MatchesResponse:
    session = get_session(db, session_id)
    return MatchesResponse(
        session=SessionOut.model_validate(session),
        counts=compute_counts(session),
        items=review_items(session),
        unsupported_items=unsupported_items(session),
    )


@router.post("/{session_id}/matches/search", response_model=MatchesResponse)
def search_session_matches(
    session_id: str,
    payload: MatchSearchIn,
    request: Request,
    db: DbDep,
) -> MatchesResponse:
    session = get_session(db, session_id)
    tmdb_client = _tmdb_client(request)
    if tmdb_client is None:
        raise TmdbNotConfiguredError(
            "TMDB is not configured. Set LETTY_TMDB_API_KEY or "
            "LETTY_TMDB_BEARER_TOKEN on the API."
        )
    counts = search_review_candidates(db, session, payload, tmdb_client)
    return MatchesResponse(
        session=SessionOut.model_validate(session),
        counts=counts,
        items=review_items(session),
        unsupported_items=unsupported_items(session),
    )


@router.post("/{session_id}/matches/ignore", response_model=MatchesResponse)
def ignore_session_match(
    session_id: str,
    payload: IgnoreMatchIn,
    db: DbDep,
) -> MatchesResponse:
    session = get_session(db, session_id)
    counts = ignore_review_film(db, session, payload)
    return MatchesResponse(
        session=SessionOut.model_validate(session),
        counts=counts,
        items=review_items(session),
        unsupported_items=unsupported_items(session),
    )


@router.post("/{session_id}/matches", response_model=MatchesResponse)
def confirm_session_matches(
    session_id: str, payload: ConfirmMatchesIn, db: DbDep
) -> MatchesResponse:
    session = get_session(db, session_id)
    counts = confirm_matches(db, session, payload)
    return MatchesResponse(
        session=SessionOut.model_validate(session),
        counts=counts,
        items=review_items(session),
        unsupported_items=unsupported_items(session),
    )


@router.get("/{session_id}/recommendations", response_model=RecommendationsResponse)
def get_recommendations(
    session_id: str,
    request: Request,
    response: Response,
    db: DbDep,
    settings: SettingsDep,
    genres: Annotated[list[str] | None, Query()] = None,
    languages: Annotated[list[str] | None, Query()] = None,
    certifications: Annotated[list[str] | None, Query()] = None,
    year_min: Annotated[int | None, Query(ge=1870, le=2100)] = None,
    year_max: Annotated[int | None, Query(ge=1870, le=2100)] = None,
    runtime_min: Annotated[int | None, Query(ge=1, le=600)] = None,
    runtime_max: Annotated[int | None, Query(ge=1, le=600)] = None,
) -> RecommendationsResponse:
    session = get_session(db, session_id)
    candidate_config = CandidatePoolConfig(
        genres=tuple(genres or ()),
        languages=tuple(languages or()),
        certifications=tuple(certifications or()),
        year_min=year_min,
        year_max=year_max,
        runtime_min=runtime_min,
        runtime_max=runtime_max,
    )
    has_filters = any(
        (
            candidate_config.genres,
            candidate_config.languages,
            candidate_config.certifications,
            candidate_config.year_min is not None,
            candidate_config.year_max is not None,
            candidate_config.runtime_min is not None,
            candidate_config.runtime_max is not None,
        )
    )
    run = latest_recommendation_run(db, session)
    if has_filters:
        run = None
    if run is None:
        if session.status == SessionStatus.SCORING:
            response.status_code = status.HTTP_202_ACCEPTED
            return _recommendations_response(session, None)
        if session.status == SessionStatus.NEEDS_REVIEW:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="resolve ambiguous or unmatched films before requesting recommendations",
            )
        if session.status not in {SessionStatus.MATCHED, SessionStatus.READY}:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "session is not ready for recommendations "
                    f"(status: {session.status})"
                ),
            )
        catalogue = _catalogue(request)
        curve = _reliability_curve(request)
        svdpp_item_factors = _svdpp_item_factors(request)
        if settings.queue_mode == "rq":
            start_recommendation_scoring(
                db,
                session,
                settings,
                candidate_config if has_filters else None,
            )
            response.status_code = status.HTTP_202_ACCEPTED
            return _recommendations_response(session, None)
        run = build_and_persist_content_recommendations(
            db,
            session,
            catalogue=catalogue,
            reliability_curve=curve,
            svdpp_item_factors=svdpp_item_factors,
            candidate_config=candidate_config,
        )
    else:
        # Backfill overview for runs persisted before overview was added to metadata.
        missing_overview = any(
            not (item.film_metadata or {}).get("overview")
            for item in run.recommendations
            if item.feedback != "not_interested"
        )
        if missing_overview:
            _enrich_recommendation_metadata(db, run, _catalogue(request))
    return _recommendations_response(session, run)


@router.get("/{session_id}/backtest", response_model=BacktestResponse)
def get_backtest(
    session_id: str,
    request: Request,
    db: DbDep,
) -> BacktestResponse:
    session = get_session(db, session_id)
    if session.status == SessionStatus.NEEDS_REVIEW:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="resolve ambiguous or unmatched films before requesting a backtest",
        )
    if session.status not in {SessionStatus.MATCHED, SessionStatus.READY}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"session is not ready for backtesting (status: {session.status})",
        )
    # Serve a still-current persisted report by manifest version alone; only
    # load the full catalogue/curve payloads when a rebuild is actually needed.
    cached = current_persisted_backtest(session, _catalogue_version(request))
    if cached is not None:
        return BacktestResponse.model_validate({**cached, "session_id": session.id})
    catalogue = _catalogue(request)
    curve = _reliability_curve(request)
    report = get_or_build_session_backtest(
        db,
        session,
        catalogue=catalogue,
        reliability_curve=curve,
    )
    return BacktestResponse.model_validate({**report, "session_id": session.id})


@router.post("/{session_id}/feedback", response_model=FeedbackOut)
def submit_feedback(
    session_id: str,
    payload: FeedbackIn,
    db: DbDep,
) -> FeedbackOut:
    session = get_session(db, session_id)
    recommendation = apply_recommendation_feedback(
        db,
        session,
        tmdb_id=payload.tmdb_id,
        action=payload.action,
        rating=payload.rating,
    )
    return FeedbackOut(
        tmdb_id=recommendation.tmdb_id,
        action=payload.action,
        rating=recommendation.feedback_rating,
    )
