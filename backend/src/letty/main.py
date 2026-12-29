from __future__ import annotations

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from letty.api import router
from letty.artifacts import (
    ArtifactError,
    ArtifactStore,
    FileSystemArtifactStore,
    S3ArtifactStore,
)
from letty.catalogue import LoadedCatalogue
from letty.cf import LoadedSvdppItemFactors, load_svdpp_item_factors
from letty.config import Settings, get_settings
from letty.db import build_engine, build_session_factory
from letty.import_service import (
    MatchCorrectionError,
    SessionNotFoundError,
    UploadLimitError,
)
from letty.jobs import QueueUnavailableError
from letty.modeling.calibration import ReliabilityCurve, load_reliability_curve
from letty.modeling.content import IneligibleUserError
from letty.models import Base
from letty.recommendations import (
    RecommendationNotFoundError,
    RecommendationsUnavailableError,
)
from letty.schemas import HealthOut
from letty.tmdb import (
    TmdbClient,
    TmdbError,
    TmdbNotConfiguredError,
    build_tmdb_client,
)

_UNSET = object()


def create_app(
    settings: Settings | None = None,
    *,
    tmdb_client: object = _UNSET,
    catalogue: LoadedCatalogue | None = None,
    reliability_curve: ReliabilityCurve | None = None,
    svdpp_item_factors: LoadedSvdppItemFactors | None = None,
) -> FastAPI:
    """Build the API app. Tests inject TMDB, catalogue, and calibration dependencies."""
    resolved_settings = settings or get_settings()
    engine = build_engine(resolved_settings.database_url)
    session_factory = build_session_factory(engine)
    Base.metadata.create_all(bind=engine)

    if tmdb_client is _UNSET:
        resolved_client: TmdbClient | None = build_tmdb_client(resolved_settings)
    else:
        resolved_client = tmdb_client  # type: ignore[assignment]

    artifact_store: ArtifactStore
    if resolved_settings.artifact_store == "s3":
        if not resolved_settings.artifact_s3_bucket:
            raise ValueError("LETTY_ARTIFACT_S3_BUCKET is required when artifact_store=s3")
        artifact_store = S3ArtifactStore(
            resolved_settings.artifact_s3_bucket,
            prefix=resolved_settings.artifact_s3_prefix,
            endpoint_url=resolved_settings.artifact_s3_endpoint_url,
            region_name=resolved_settings.artifact_s3_region,
        )
    else:
        artifact_store = FileSystemArtifactStore(resolved_settings.artifact_dir)
    resolved_reliability_curve = reliability_curve
    if resolved_reliability_curve is None:
        try:
            resolved_reliability_curve = load_reliability_curve(artifact_store).curve
        except ArtifactError:
            resolved_reliability_curve = None
    resolved_svdpp_item_factors = svdpp_item_factors
    if resolved_svdpp_item_factors is None:
        try:
            resolved_svdpp_item_factors = load_svdpp_item_factors(artifact_store)
        except ArtifactError:
            resolved_svdpp_item_factors = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        engine.dispose()
        # Release the shared TMDB client's connection pool when the client
        # supports it (LiveTmdbClient); injected test doubles may not.
        close = getattr(resolved_client, "close", None)
        if callable(close):
            close()

    app = FastAPI(
        title="Letty API",
        version="0.1.0",
        description=(
            "Predicts P(rating >= 3.5) for unseen films from a parsed Letterboxd export. "
            "This product uses the TMDB API but is not endorsed or certified by TMDB."
        ),
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.tmdb_client = resolved_client
    app.state.artifact_store = artifact_store
    app.state.catalogue = catalogue
    app.state.reliability_curve = resolved_reliability_curve
    app.state.svdpp_item_factors = resolved_svdpp_item_factors
    # Lazily-populated, version-keyed artifact payload cache (see letty.api).
    app.state.artifact_cache = {}
    app.state.artifact_cache_lock = threading.Lock()

    if resolved_settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_settings.cors_origin_list,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    @app.exception_handler(SessionNotFoundError)
    async def _session_not_found(_request: Request, exc: SessionNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "session not found"})

    @app.exception_handler(MatchCorrectionError)
    async def _bad_correction(_request: Request, exc: MatchCorrectionError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(UploadLimitError)
    async def _upload_limit(_request: Request, exc: UploadLimitError) -> JSONResponse:
        return JSONResponse(status_code=413, content={"detail": str(exc)})

    @app.exception_handler(TmdbNotConfiguredError)
    async def _tmdb_not_configured(
        _request: Request, exc: TmdbNotConfiguredError
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(TmdbError)
    async def _tmdb_error(_request: Request, exc: TmdbError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.exception_handler(QueueUnavailableError)
    async def _queue_unavailable(_request: Request, exc: QueueUnavailableError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(RecommendationNotFoundError)
    async def _recommendation_not_found(
        _request: Request, exc: RecommendationNotFoundError
    ) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(RecommendationsUnavailableError)
    async def _recommendations_unavailable(
        _request: Request, exc: RecommendationsUnavailableError
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(IneligibleUserError)
    async def _ineligible_user(
        _request: Request, exc: IneligibleUserError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "reason": exc.reason},
        )

    app.include_router(router)

    @app.get("/health", response_model=HealthOut, tags=["system"])
    def health() -> HealthOut:
        return HealthOut(
            environment=resolved_settings.environment,
            tmdb_configured=resolved_client is not None,
        )

    return app


# Run with: uvicorn letty.main:create_app --factory --reload
