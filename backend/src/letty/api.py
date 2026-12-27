from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy.orm import Session

from letty.config import Settings
from letty.db import get_db
from letty.import_service import (
    compute_counts,
    confirm_matches,
    get_session,
    review_items,
)
from letty.jobs import upload_and_match
from letty.models import SessionRecord
from letty.schemas import (
    ConfirmMatchesIn,
    MatchesResponse,
    SessionOut,
    UploadRatingsIn,
    UploadResponse,
)
from letty.tmdb import TmdbClient

router = APIRouter(prefix="/sessions", tags=["sessions"])


def _settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def _tmdb_client(request: Request) -> TmdbClient | None:
    client: TmdbClient | None = request.app.state.tmdb_client
    return client


@router.post("", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
def create_session(db: Session = Depends(get_db)) -> SessionRecord:
    session = SessionRecord()
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


@router.get("/{session_id}", response_model=SessionOut)
def read_session(session_id: str, db: Session = Depends(get_db)) -> SessionRecord:
    return get_session(db, session_id)


@router.post("/{session_id}/ratings", response_model=UploadResponse)
def upload_ratings(
    session_id: str,
    payload: UploadRatingsIn,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(_settings),
    tmdb_client: TmdbClient | None = Depends(_tmdb_client),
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
def list_matches(session_id: str, db: Session = Depends(get_db)) -> MatchesResponse:
    session = get_session(db, session_id)
    return MatchesResponse(
        session=SessionOut.model_validate(session),
        counts=compute_counts(session),
        items=review_items(session),
    )


@router.post("/{session_id}/matches", response_model=MatchesResponse)
def confirm_session_matches(
    session_id: str, payload: ConfirmMatchesIn, db: Session = Depends(get_db)
) -> MatchesResponse:
    session = get_session(db, session_id)
    counts = confirm_matches(db, session, payload)
    return MatchesResponse(
        session=SessionOut.model_validate(session),
        counts=counts,
        items=review_items(session),
    )
