"""Build, rank, and persist content-only recommendations for a session.

This stage trains the per-user calibrated content model from the catalogue feature matrix,
scores the unseen candidate pool, applies the initial diversity caps, records evidence, and
persists the top results as a new immutable-content recommendation run. Feedback fields remain
mutable on the persisted rows for the later feedback endpoint.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import sparse
from sqlalchemy import select
from sqlalchemy.orm import Session

from letty.candidates import (
    Candidate,
    CandidatePool,
    CandidatePoolConfig,
    UserFilmLike,
    generate_candidate_pool,
)
from letty.catalogue import LoadedCatalogue
from letty.features.film import categorical_groups
from letty.modeling.calibration import ReliabilityCurve
from letty.modeling.content import (
    DEFAULT_C_GRID,
    DEFAULT_SEED,
    CalibratedContentFit,
    strongest_contributions,
    train_calibrated_content_model,
)
from letty.models import Recommendation, RecommendationRun, SessionRecord, utcnow

DEFAULT_TOP_N = 20
DEFAULT_PRIOR_STRENGTH = 20.0
DISPLAY_PERCENT_CAP = 95
LIKE_RATING_THRESHOLD = 3.5
CONTENT_MODEL_FAMILY = "content-only-v1"
RECOMMENDATION_SCHEMA_VERSION = "content-recommendations-v1"
MAX_FEATURE_REASONS = 3
MAX_NEIGHBOUR_REASONS = 3

DEFAULT_MAX_PER_GENRE = 3
DEFAULT_MAX_PER_COLLECTION = 1
DEFAULT_MAX_PER_DIRECTOR = 2

FeedbackAction = Literal["seen", "not_interested"]


class RecommendationNotFoundError(LookupError):
    """Raised when a session has no recommendation or the requested film is absent."""


class RecommendationsUnavailableError(RuntimeError):
    """Raised when required recommendation artifacts or calibration data are unavailable."""


def _is_valid_tmdb_id(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


def _positive_int_or_none(value: object, *, name: str, allow_none: bool = True) -> int | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        suffix = " or None" if allow_none else ""
        raise ValueError(f"{name} must be an integer >= 1{suffix}")
    return value


@dataclass(frozen=True)
class DiversityConfig:
    """Greedy caps applied while selecting the final recommendation list."""

    max_per_genre: int | None = DEFAULT_MAX_PER_GENRE
    max_per_collection: int | None = DEFAULT_MAX_PER_COLLECTION
    max_per_director: int | None = DEFAULT_MAX_PER_DIRECTOR

    def __post_init__(self) -> None:
        _positive_int_or_none(self.max_per_genre, name="max_per_genre")
        _positive_int_or_none(self.max_per_collection, name="max_per_collection")
        _positive_int_or_none(self.max_per_director, name="max_per_director")


@dataclass(frozen=True)
class RecommendationDraft:
    """Content-only recommendation ready to persist."""

    tmdb_id: int
    title: str
    year: int | None
    score: float
    ci_low: float | None
    ci_high: float | None
    display_percent: int
    reasons: tuple[dict[str, Any], ...]
    film_metadata: dict[str, Any]


@dataclass(frozen=True)
class ContentRecommendationSet:
    """Result of scoring a session's candidate pool with the content-only model."""

    model_version: str
    catalogue_version: str
    recommendations: tuple[RecommendationDraft, ...]
    metadata: dict[str, Any]
    candidate_pool: CandidatePool


@dataclass(frozen=True)
class _ScoredCandidate:
    candidate: Candidate
    score: float


def _validate_top_n(top_n: int) -> None:
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be an integer >= 1")


def _training_data(
    catalogue: LoadedCatalogue,
    user_films: Sequence[UserFilmLike],
) -> tuple[sparse.csr_matrix, np.ndarray]:
    catalogue_positions = {film.tmdb_id: index for index, film in enumerate(catalogue.films)}
    rows: list[tuple[int, int, float]] = []
    for film in user_films:
        tmdb_id = film.tmdb_id
        rating = film.rating
        if not _is_valid_tmdb_id(tmdb_id):
            continue
        assert isinstance(tmdb_id, int)
        if (
            rating is None
            or isinstance(rating, bool)
            or not math.isfinite(rating)
            or not 0.5 <= rating <= 5.0
        ):
            continue
        catalogue_index = catalogue_positions.get(tmdb_id)
        if catalogue_index is None:
            continue
        rows.append((tmdb_id, catalogue_index, float(rating)))
    rows.sort(key=lambda row: (row[0], row[2]))

    indices = [row[1] for row in rows]
    targets = [1 if row[2] >= LIKE_RATING_THRESHOLD else 0 for row in rows]
    feature_matrix = catalogue.feature_matrix[indices]
    return feature_matrix, np.asarray(targets, dtype=np.int64)


def _display_percent(probability: float) -> int:
    rounded = int(round(probability * 100))
    return max(0, min(DISPLAY_PERCENT_CAP, rounded))


def _content_model_version(
    catalogue: LoadedCatalogue,
    fit: CalibratedContentFit,
    *,
    reliability_curve: ReliabilityCurve,
    prior_strength: float,
    seed: int,
    c_grid: Sequence[float],
) -> str:
    payload = {
        "family": CONTENT_MODEL_FAMILY,
        "schema_version": RECOMMENDATION_SCHEMA_VERSION,
        "catalogue_version": catalogue.manifest.version,
        "vectorizer_version": catalogue.vectorizer.version,
        "selected_c": fit.content.selected_c,
        "outer_selected_cs": list(fit.content.oof.outer_selected_cs),
        "prior_curve": {"x": list(reliability_curve.x), "y": list(reliability_curve.y)},
        "prior_strength": float(prior_strength),
        "seed": seed,
        "c_grid": sorted({float(c) for c in c_grid}),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    return f"{CONTENT_MODEL_FAMILY}-{digest}"


def _select_diverse(
    scored: Sequence[_ScoredCandidate],
    *,
    top_n: int,
    diversity: DiversityConfig,
) -> list[_ScoredCandidate]:
    ranked = sorted(scored, key=lambda item: (-item.score, item.candidate.tmdb_id))
    selected: list[_ScoredCandidate] = []
    genre_counts: Counter[str] = Counter()
    collection_counts: Counter[str] = Counter()
    director_counts: Counter[str] = Counter()

    for item in ranked:
        if len(selected) >= top_n:
            break
        film = item.candidate.film
        if film is None:
            continue
        groups = categorical_groups(film)
        genres = groups["genre"]
        collections = groups["collection"]
        directors = groups["director"]

        if diversity.max_per_genre is not None and any(
            genre_counts[genre] >= diversity.max_per_genre for genre in genres
        ):
            continue
        if diversity.max_per_collection is not None and any(
            collection_counts[collection] >= diversity.max_per_collection
            for collection in collections
        ):
            continue
        if diversity.max_per_director is not None and any(
            director_counts[director] >= diversity.max_per_director
            for director in directors
        ):
            continue

        selected.append(item)
        for genre in genres:
            genre_counts[genre] += 1
        for collection in collections:
            collection_counts[collection] += 1
        for director in directors:
            director_counts[director] += 1

    return selected


def _film_metadata(candidate: Candidate) -> dict[str, Any]:
    film = candidate.film
    if film is None:
        return {
            "sources": list(candidate.sources),
            "tmdb_url": f"https://www.themoviedb.org/movie/{candidate.tmdb_id}",
        }
    return {
        "genres": list(film.genres),
        "director": film.director,
        "collection": film.collection,
        "runtime": film.runtime,
        "original_language": film.original_language,
        "certification": film.certification,
        "vote_average": film.vote_average,
        "vote_count": film.vote_count,
        "sources": list(candidate.sources),
        "tmdb_url": f"https://www.themoviedb.org/movie/{candidate.tmdb_id}",
    }


def _recommendation_reasons(
    candidate: Candidate,
    *,
    catalogue: LoadedCatalogue,
    fit: CalibratedContentFit,
    source_titles: dict[int, str],
    source_ratings: dict[int, float],
) -> tuple[dict[str, Any], ...]:
    reasons: list[dict[str, Any]] = []
    assert candidate.catalogue_index is not None
    feature_row = catalogue.feature_matrix[candidate.catalogue_index]
    contributions = strongest_contributions(
        fit.content.model,
        catalogue.vectorizer.feature_names,
        feature_row,
        top_k=MAX_FEATURE_REASONS,
    )
    for contribution in contributions:
        reasons.append(
            {
                "kind": "feature",
                "label": contribution.feature,
                "detail": f"positive contribution {contribution.contribution:.3f}",
                "weight": contribution.contribution,
            }
        )

    for edge in candidate.neighbour_edges[:MAX_NEIGHBOUR_REASONS]:
        source_title = source_titles.get(edge.source_tmdb_id)
        source_label = source_title or f"film {edge.source_tmdb_id}"
        detail_parts = [f"source_tmdb_id={edge.source_tmdb_id}"]
        rating = source_ratings.get(edge.source_tmdb_id)
        if rating is not None:
            detail_parts.append(f"rated {rating:g}★")
        reasons.append(
            {
                "kind": "neighbour",
                "label": f"TMDB {edge.kind} from {source_label}",
                "detail": "; ".join(detail_parts),
                "weight": None,
            }
        )

    return tuple(reasons)


def build_content_recommendations(
    catalogue: LoadedCatalogue,
    user_films: Iterable[UserFilmLike],
    *,
    reliability_curve: ReliabilityCurve,
    candidate_config: CandidatePoolConfig | None = None,
    diversity: DiversityConfig | None = None,
    top_n: int = DEFAULT_TOP_N,
    prior_strength: float = DEFAULT_PRIOR_STRENGTH,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    seed: int = DEFAULT_SEED,
) -> ContentRecommendationSet:
    """Train, score, rank, and build content-only recommendation drafts without persisting."""
    _validate_top_n(top_n)
    resolved_diversity = diversity if diversity is not None else DiversityConfig()
    films = tuple(user_films)

    training_matrix, target = _training_data(catalogue, films)
    fit = train_calibrated_content_model(
        training_matrix,
        target,
        prior=reliability_curve,
        prior_strength=prior_strength,
        c_grid=c_grid,
        seed=seed,
    )

    model_version = _content_model_version(
        catalogue,
        fit,
        reliability_curve=reliability_curve,
        prior_strength=prior_strength,
        seed=seed,
        c_grid=c_grid,
    )
    pool = generate_candidate_pool(catalogue, films, config=candidate_config)
    scorable = pool.scorable_candidates

    scored: list[_ScoredCandidate] = []
    if scorable:
        candidate_indices: list[int] = []
        for candidate in scorable:
            assert candidate.catalogue_index is not None
            candidate_indices.append(candidate.catalogue_index)
        candidate_matrix = catalogue.feature_matrix[candidate_indices]
        raw_scores = fit.content.predict_proba(candidate_matrix)
        calibrated_scores = fit.calibrator.predict(raw_scores)
        scored = [
            _ScoredCandidate(candidate=candidate, score=float(score))
            for candidate, score in zip(scorable, calibrated_scores, strict=True)
        ]

    selected = _select_diverse(scored, top_n=top_n, diversity=resolved_diversity)
    source_titles = {film.tmdb_id: film.title for film in catalogue.films}
    for user_film in films:
        tmdb_id = user_film.tmdb_id
        if not _is_valid_tmdb_id(tmdb_id):
            continue
        assert isinstance(tmdb_id, int)
        if tmdb_id not in source_titles:
            title = getattr(user_film, "matched_title", None) or getattr(
                user_film, "title", None
            )
            if isinstance(title, str) and title.strip():
                source_titles[tmdb_id] = title.strip()
    source_ratings = {
        user_film.tmdb_id: float(user_film.rating)
        for user_film in films
        if _is_valid_tmdb_id(user_film.tmdb_id)
        and user_film.tmdb_id is not None
        and user_film.rating is not None
        and not isinstance(user_film.rating, bool)
        and math.isfinite(user_film.rating)
    }

    drafts: list[RecommendationDraft] = []
    for item in selected:
        candidate = item.candidate
        candidate_film = candidate.film
        if candidate_film is None:
            continue
        score = float(max(0.0, min(1.0, item.score)))
        drafts.append(
            RecommendationDraft(
                tmdb_id=candidate.tmdb_id,
                title=candidate_film.title,
                year=candidate_film.year,
                score=score,
                ci_low=None,
                ci_high=None,
                display_percent=_display_percent(score),
                reasons=_recommendation_reasons(
                    candidate,
                    catalogue=catalogue,
                    fit=fit,
                    source_titles=source_titles,
                    source_ratings=source_ratings,
                ),
                film_metadata=_film_metadata(candidate),
            )
        )

    positives = int(target.sum())
    metadata: dict[str, Any] = {
        "schema_version": RECOMMENDATION_SCHEMA_VERSION,
        "catalogue_version": catalogue.manifest.version,
        "vectorizer_version": catalogue.vectorizer.version,
        "candidate_pool": {
            "candidate_count": len(pool),
            "scorable_count": len(scorable),
            "unscorable_count": len(pool) - len(scorable),
            "min_vote_count": pool.min_vote_count,
            "neighbour_min_rating": pool.neighbour_min_rating,
            "seed_tmdb_ids": list(pool.seed_tmdb_ids),
        },
        "training": {
            "ratings": int(target.size),
            "positives": positives,
            "negatives": int(target.size - positives),
            "selected_c": fit.content.selected_c,
            "outer_selected_cs": list(fit.content.oof.outer_selected_cs),
        },
        "calibration": {
            "prior_strength": fit.calibrator.prior_strength,
            "n_scores": fit.calibrator.n_scores,
            "user_weight": fit.calibrator.user_weight,
        },
        "ranking": {
            "top_n": top_n,
            "scored_count": len(scored),
            "returned_count": len(drafts),
            "diversity": {
                "max_per_genre": resolved_diversity.max_per_genre,
                "max_per_collection": resolved_diversity.max_per_collection,
                "max_per_director": resolved_diversity.max_per_director,
            },
        },
    }

    return ContentRecommendationSet(
        model_version=model_version,
        catalogue_version=catalogue.manifest.version,
        recommendations=tuple(drafts),
        metadata=metadata,
        candidate_pool=pool,
    )


def persist_content_recommendations(
    db: Session,
    session: SessionRecord,
    result: ContentRecommendationSet,
) -> RecommendationRun:
    """Persist a content-only recommendation result as a new run for the session."""
    if session.id is None:
        raise ValueError("session must be persisted before saving recommendations")
    if not result.model_version or len(result.model_version) > 64:
        raise ValueError("model_version must be a non-empty string of at most 64 characters")

    run = RecommendationRun(
        session_id=session.id,
        model_version=result.model_version,
        metadata_json=dict(result.metadata),
    )
    run.recommendations = [
        Recommendation(
            session_id=session.id,
            position=position,
            tmdb_id=draft.tmdb_id,
            title=draft.title,
            year=draft.year,
            score=draft.score,
            ci_low=draft.ci_low,
            ci_high=draft.ci_high,
            display_percent=draft.display_percent,
            reasons=[dict(reason) for reason in draft.reasons],
            film_metadata=dict(draft.film_metadata),
        )
        for position, draft in enumerate(result.recommendations, start=1)
    ]
    session.recommendation_runs.append(run)
    session.status = "ready"
    session.model_version = result.model_version
    session.error = None
    db.add(run)
    db.flush()

    session.metadata_json = {
        **(session.metadata_json or {}),
        "recommendation": {
            "run_id": run.id,
            "model_version": result.model_version,
            "catalogue_version": result.catalogue_version,
            "candidate_count": result.metadata["candidate_pool"]["candidate_count"],
            "returned_count": len(result.recommendations),
            "generated_at": run.created_at.isoformat() if run.created_at else None,
        },
    }
    db.commit()
    db.refresh(run)
    return run


def build_and_persist_content_recommendations(
    db: Session,
    session: SessionRecord,
    *,
    catalogue: LoadedCatalogue,
    reliability_curve: ReliabilityCurve,
    candidate_config: CandidatePoolConfig | None = None,
    diversity: DiversityConfig | None = None,
    top_n: int = DEFAULT_TOP_N,
    prior_strength: float = DEFAULT_PRIOR_STRENGTH,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    seed: int = DEFAULT_SEED,
) -> RecommendationRun:
    """Build content-only recommendations for a session and persist the new run."""
    result = build_content_recommendations(
        catalogue,
        session.films,
        reliability_curve=reliability_curve,
        candidate_config=candidate_config,
        diversity=diversity,
        top_n=top_n,
        prior_strength=prior_strength,
        c_grid=c_grid,
        seed=seed,
    )
    return persist_content_recommendations(db, session, result)


def latest_recommendation_run(
    db: Session, session: SessionRecord
) -> RecommendationRun | None:
    """Return the session's current recommendation run, preferring its metadata pointer."""
    summary = (session.metadata_json or {}).get("recommendation")
    if isinstance(summary, dict):
        run_id = summary.get("run_id")
        if isinstance(run_id, str):
            run = db.get(RecommendationRun, run_id)
            if run is not None and run.session_id == session.id:
                return run
    return db.scalars(
        select(RecommendationRun)
        .where(RecommendationRun.session_id == session.id)
        .order_by(RecommendationRun.created_at.desc(), RecommendationRun.id.desc())
    ).first()


def apply_recommendation_feedback(
    db: Session,
    session: SessionRecord,
    *,
    tmdb_id: int,
    action: FeedbackAction,
    rating: float | None = None,
) -> Recommendation:
    """Record feedback on one item in the latest run without touching user ratings."""
    if action == "not_interested" and rating is not None:
        raise ValueError("not_interested must not include a rating")
    run = latest_recommendation_run(db, session)
    if run is None:
        raise RecommendationNotFoundError("no recommendations are available for this session")
    recommendation = db.scalars(
        select(Recommendation).where(
            Recommendation.run_id == run.id,
            Recommendation.tmdb_id == tmdb_id,
        )
    ).first()
    if recommendation is None:
        raise RecommendationNotFoundError(
            f"recommendation {tmdb_id} is not in the latest run for this session"
        )
    recommendation.feedback = action
    recommendation.feedback_rating = rating if action == "seen" else None
    recommendation.feedback_at = utcnow()
    db.commit()
    db.refresh(recommendation)
    return recommendation
