from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from letty.status import MatchStatus, SessionStatus


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class SessionRecord(Base):
    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    status: Mapped[str] = mapped_column(
        String(32), default=SessionStatus.CREATED.value, index=True
    )
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    films: Mapped[list[UserFilm]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )
    recommendation_runs: Mapped[list[RecommendationRun]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )


class UserFilm(Base):
    """A normalised row from the Letterboxd export, merged by title/year then TMDB ID.

    Only matched metadata is persisted; raw dates and Letterboxd URIs are intentionally dropped.
    """

    __tablename__ = "user_films"
    __table_args__ = (
        Index("ix_user_films_session_title_year", "session_id", "normalized_title", "year"),
        Index("ix_user_films_session_tmdb", "session_id", "tmdb_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sessions.id", ondelete="CASCADE"), index=True
    )
    tmdb_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    title: Mapped[str] = mapped_column(String(300))
    year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    normalized_title: Mapped[str] = mapped_column(String(300))

    rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    watched: Mapped[bool] = mapped_column(default=False)
    watchlist: Mapped[bool] = mapped_column(default=False)
    seen: Mapped[bool] = mapped_column(default=False)

    # pending | matched | ambiguous | unmatched | manual
    match_status: Mapped[str] = mapped_column(
        String(16), default=MatchStatus.PENDING.value, index=True
    )
    match_candidates: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    matched_title: Mapped[str | None] = mapped_column(String(300), nullable=True)
    matched_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    match_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    session: Mapped[SessionRecord] = relationship(back_populates="films")


class RecommendationRun(Base):
    __tablename__ = "recommendation_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sessions.id", ondelete="CASCADE"), index=True
    )
    model_version: Mapped[str] = mapped_column(String(64))
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    session: Mapped[SessionRecord] = relationship(back_populates="recommendation_runs")
    recommendations: Mapped[list[Recommendation]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Recommendation.position",
    )


class Recommendation(Base):
    """An immutable row in a recommendation run, with mutable feedback fields."""

    __tablename__ = "recommendations"
    __table_args__ = (
        Index("ix_recommendations_run_position", "run_id", "position"),
        Index("ix_recommendations_session_tmdb", "session_id", "tmdb_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("recommendation_runs.id", ondelete="CASCADE"), index=True
    )
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sessions.id", ondelete="CASCADE"), index=True
    )
    position: Mapped[int] = mapped_column(Integer)
    tmdb_id: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(300))
    year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    score: Mapped[float] = mapped_column(Float)
    ci_low: Mapped[float | None] = mapped_column(Float, nullable=True)
    ci_high: Mapped[float | None] = mapped_column(Float, nullable=True)
    display_percent: Mapped[int] = mapped_column(Integer)
    reasons: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    # Optional metadata for the UI: poster, genres, TMDB link, etc.
    film_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    # feedback is "seen" | "not_interested" | None. not_interested never changes ratings.
    feedback: Mapped[str | None] = mapped_column(String(24), nullable=True)
    feedback_rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    feedback_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    run: Mapped[RecommendationRun] = relationship(back_populates="recommendations")
