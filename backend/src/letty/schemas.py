from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _validate_half_star(value: float) -> float:
    doubled = value * 2
    if abs(doubled - round(doubled)) > 1e-9:
        raise ValueError("rating must be in 0.5-star increments")
    return value


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    status: str
    error: str | None = None
    model_version: str | None = None
    created_at: datetime
    updated_at: datetime


class RatingRowIn(StrictModel):
    title: str = Field(min_length=1, max_length=300)
    year: int | None = Field(default=None, ge=1870, le=2100)
    rating: float = Field(ge=0.5, le=5.0)

    @field_validator("title")
    @classmethod
    def _strip_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("title must not be blank")
        return value

    @field_validator("rating")
    @classmethod
    def _half_star(cls, value: float) -> float:
        return _validate_half_star(value)


class FilmRowIn(StrictModel):
    title: str = Field(min_length=1, max_length=300)
    year: int | None = Field(default=None, ge=1870, le=2100)

    @field_validator("title")
    @classmethod
    def _strip_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("title must not be blank")
        return value


class UploadRatingsIn(StrictModel):
    """Parsed Letterboxd rows. Raw ZIP/CSV data and dates are never accepted or stored."""

    ratings: list[RatingRowIn] = Field(default_factory=list)
    watched: list[FilmRowIn] = Field(default_factory=list)
    watchlist: list[FilmRowIn] = Field(default_factory=list)

    @model_validator(mode="after")
    def _non_empty(self) -> UploadRatingsIn:
        if not (self.ratings or self.watched or self.watchlist):
            raise ValueError("at least one rating, watched, or watchlist row is required")
        return self


class MatchCounts(BaseModel):
    total: int = 0
    rated: int = 0
    seen: int = 0
    matched: int = 0
    ignored: int = 0
    ambiguous: int = 0
    unmatched: int = 0
    pending: int = 0
    needs_review: int = 0


class UploadResponse(BaseModel):
    session: SessionOut
    counts: MatchCounts
    completed: bool = Field(description="True when matching already finished in this request.")


class MatchCandidateOut(BaseModel):
    tmdb_id: int
    title: str
    original_title: str | None = None
    year: int | None = None
    overview: str | None = None
    poster_path: str | None = None
    vote_average: float | None = None
    vote_count: int | None = None


class MatchItemOut(BaseModel):
    film_id: int
    title: str
    year: int | None
    rating: float | None
    status: str
    candidates: list[MatchCandidateOut]


class MatchesResponse(BaseModel):
    session: SessionOut
    counts: MatchCounts
    items: list[MatchItemOut] = Field(description="Ambiguous and unmatched films awaiting review.")
    unsupported_items: list[MatchItemOut] = Field(
        default_factory=list,
        description="Films automatically excluded because TMDB returned no movie candidates.",
    )


class MatchCorrectionIn(StrictModel):
    film_id: int = Field(gt=0)
    tmdb_id: int = Field(gt=0)


class MatchSearchIn(StrictModel):
    film_id: int = Field(gt=0)
    query: str = Field(min_length=1, max_length=300)

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value


class IgnoreMatchIn(StrictModel):
    film_id: int = Field(gt=0)


class ConfirmMatchesIn(StrictModel):
    corrections: list[MatchCorrectionIn] = Field(min_length=1, max_length=5000)

    @model_validator(mode="after")
    def _unique_films(self) -> ConfirmMatchesIn:
        film_ids = [c.film_id for c in self.corrections]
        if len(film_ids) != len(set(film_ids)):
            raise ValueError("each film_id may appear only once per request")
        return self


class ReasonOut(BaseModel):
    kind: Literal["feature", "neighbour", "rated", "prior", "cf"]
    label: str
    detail: str | None = None
    weight: float | None = None


class RecommendationOut(BaseModel):
    tmdb_id: int
    position: int
    title: str
    year: int | None
    score: float
    confidence_low: float | None
    confidence_high: float | None
    display_percent: int = Field(ge=0, le=95)
    reasons: list[ReasonOut]
    feedback: Literal["seen", "not_interested"] | None = None
    feedback_rating: float | None = None
    film_metadata: dict[str, Any] = Field(default_factory=dict)


class RecommendationsResponse(BaseModel):
    session_id: str
    status: str
    run_id: str | None
    model_version: str | None
    generated_at: datetime | None
    calibration_note: str | None = None
    items: list[RecommendationOut]


class BacktestConfigOut(BaseModel):
    holdout_fraction: float
    min_ratings: int
    seed: int
    ndcg_k: int
    recall_k: int
    ece_bins: int


class BacktestCountsOut(BaseModel):
    total_ratings: int
    train_ratings: int
    test_ratings: int
    test_positives: int
    test_negatives: int


class BacktestMetricsOut(BaseModel):
    ndcg_at_10: float
    recall_at_20: float
    brier: float
    ece: float


class BacktestResponse(BaseModel):
    session_id: str
    schema_version: str
    model: str
    generated_at: datetime
    config: BacktestConfigOut
    artifact_versions: dict[str, str | None]
    counts: BacktestCountsOut
    metrics: BacktestMetricsOut


class FeedbackIn(StrictModel):
    tmdb_id: int = Field(gt=0)
    action: Literal["seen", "not_interested"]
    rating: float | None = Field(default=None, ge=0.5, le=5.0)

    @field_validator("rating")
    @classmethod
    def _half_star(cls, value: float | None) -> float | None:
        return None if value is None else _validate_half_star(value)

    @model_validator(mode="after")
    def _rating_only_for_seen(self) -> FeedbackIn:
        if self.action == "not_interested" and self.rating is not None:
            raise ValueError("not_interested must not include a rating")
        return self


class FeedbackOut(BaseModel):
    tmdb_id: int
    action: Literal["seen", "not_interested"]
    rating: float | None = None


class HealthOut(BaseModel):
    status: Literal["ok"] = "ok"
    environment: str
    tmdb_configured: bool


ErrorDetail = Annotated[str, Field(description="Human-readable error detail")]
