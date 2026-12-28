"""Per-user in-app stratified holdout backtest.

Users with at least 30 usable catalogue-backed ratings get a deterministic stratified 20%
holdout. The calibrated content model is trained on the remaining ratings and evaluated on
the hidden ratings with the same ranking and calibration metrics as the offline benchmark.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from letty.candidates import UserFilmLike
from letty.catalogue import LoadedCatalogue
from letty.evaluation.benchmark import LIKE_RATING_THRESHOLD, split_user_holdout
from letty.evaluation.metrics import (
    brier_score,
    expected_calibration_error,
    ndcg_at_k,
    recall_at_k,
)
from letty.modeling.calibration import ReliabilityCurve
from letty.modeling.content import (
    DEFAULT_C_GRID,
    DEFAULT_FOLDS,
    DEFAULT_SEED,
    MIN_PER_CLASS,
    MIN_RATINGS,
    IneligibleUserError,
    train_calibrated_content_model,
)

BACKTEST_SCHEMA_VERSION = "in-app-backtest-v1"
BACKTEST_MODEL = "content_only"
BACKTEST_HOLDOUT_FRACTION = 0.2
BACKTEST_MIN_RATINGS = 30
BACKTEST_PRIOR_STRENGTH = 20.0


@dataclass(frozen=True)
class InAppBacktestConfig:
    """Settings for the in-app backtest."""

    holdout_fraction: float = BACKTEST_HOLDOUT_FRACTION
    min_ratings: int = BACKTEST_MIN_RATINGS
    seed: int = DEFAULT_SEED
    prior_strength: float = BACKTEST_PRIOR_STRENGTH
    c_grid: tuple[float, ...] = DEFAULT_C_GRID
    ndcg_k: int = 10
    recall_k: int = 20
    ece_bins: int = 10

    def __post_init__(self) -> None:
        if (
            isinstance(self.holdout_fraction, bool)
            or not isinstance(self.holdout_fraction, int | float)
            or not math.isfinite(float(self.holdout_fraction))
            or not 0.0 < float(self.holdout_fraction) < 1.0
        ):
            raise ValueError("holdout_fraction must be between 0 and 1")
        if (
            isinstance(self.min_ratings, bool)
            or not isinstance(self.min_ratings, int)
            or self.min_ratings < 2
        ):
            raise ValueError("min_ratings must be an integer >= 2")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if (
            isinstance(self.prior_strength, bool)
            or not isinstance(self.prior_strength, int | float)
            or not math.isfinite(float(self.prior_strength))
            or float(self.prior_strength) < 0.0
        ):
            raise ValueError("prior_strength must be a finite number >= 0")
        grid = tuple(float(c) for c in self.c_grid)
        if not grid or any(not math.isfinite(c) or c <= 0.0 for c in grid):
            raise ValueError("c_grid must contain finite values > 0")
        object.__setattr__(self, "c_grid", tuple(sorted(set(grid))))
        for name in ("ndcg_k", "recall_k", "ece_bins"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "holdout_fraction": float(self.holdout_fraction),
            "min_ratings": int(self.min_ratings),
            "seed": int(self.seed),
            "ndcg_k": int(self.ndcg_k),
            "recall_k": int(self.recall_k),
            "ece_bins": int(self.ece_bins),
        }


@dataclass(frozen=True)
class InAppBacktestCounts:
    total_ratings: int
    train_ratings: int
    test_ratings: int
    test_positives: int
    test_negatives: int

    def to_dict(self) -> dict[str, int]:
        return {
            "total_ratings": int(self.total_ratings),
            "train_ratings": int(self.train_ratings),
            "test_ratings": int(self.test_ratings),
            "test_positives": int(self.test_positives),
            "test_negatives": int(self.test_negatives),
        }


@dataclass(frozen=True)
class InAppBacktestMetrics:
    ndcg_at_10: float
    recall_at_20: float
    brier: float
    ece: float

    def to_dict(self) -> dict[str, float]:
        return {
            "ndcg_at_10": float(self.ndcg_at_10),
            "recall_at_20": float(self.recall_at_20),
            "brier": float(self.brier),
            "ece": float(self.ece),
        }


@dataclass(frozen=True)
class InAppBacktestResult:
    config: InAppBacktestConfig
    counts: InAppBacktestCounts
    metrics: InAppBacktestMetrics
    catalogue_version: str | None
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": BACKTEST_SCHEMA_VERSION,
            "model": BACKTEST_MODEL,
            "config": self.config.to_dict(),
            "artifact_versions": {"catalogue": self.catalogue_version},
            "counts": self.counts.to_dict(),
            "metrics": self.metrics.to_dict(),
            "fingerprint": self.fingerprint,
        }


def _is_valid_rating(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and math.isfinite(float(value))
        and 0.5 <= float(value) <= 5.0
    )


def backtest_fingerprint(user_films: Iterable[UserFilmLike]) -> str:
    """Hash the user's rated TMDB IDs and ratings so cached reports invalidate on changes."""
    pairs: list[tuple[int, float]] = []
    for film in user_films:
        tmdb_id = film.tmdb_id
        rating = film.rating
        if (
            isinstance(tmdb_id, bool)
            or not isinstance(tmdb_id, int)
            or tmdb_id <= 0
            or not _is_valid_rating(rating)
        ):
            continue
        assert isinstance(rating, int | float)
        pairs.append((tmdb_id, float(rating)))
    pairs.sort()
    encoded = json.dumps(pairs, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _usable_ratings(
    catalogue: LoadedCatalogue,
    user_films: Iterable[UserFilmLike],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]:
    catalogue_positions = {
        film.tmdb_id: index for index, film in enumerate(catalogue.films)
    }
    ratings_by_id: dict[int, list[float]] = {}
    for film in user_films:
        tmdb_id = film.tmdb_id
        rating = film.rating
        if (
            isinstance(tmdb_id, bool)
            or not isinstance(tmdb_id, int)
            or tmdb_id <= 0
            or tmdb_id not in catalogue_positions
            or not _is_valid_rating(rating)
        ):
            continue
        assert isinstance(rating, int | float)
        ratings_by_id.setdefault(tmdb_id, []).append(float(rating))

    sorted_ids = sorted(ratings_by_id)
    tmdb_ids = np.asarray(sorted_ids, dtype=np.int64)
    ratings = np.asarray(
        [float(np.mean(ratings_by_id[tmdb_id])) for tmdb_id in sorted_ids],
        dtype=np.float64,
    )
    positions = np.asarray(
        [catalogue_positions[tmdb_id] for tmdb_id in sorted_ids],
        dtype=np.int64,
    )
    return tmdb_ids, ratings, positions


def _rank_ids(ids: NDArray[np.int64], scores: NDArray[np.float64]) -> list[int]:
    safe_scores = np.where(np.isfinite(scores), scores, -np.inf)
    order = np.lexsort((ids, -safe_scores))
    return [int(item) for item in ids[order]]


def run_in_app_backtest(
    catalogue: LoadedCatalogue,
    user_films: Iterable[UserFilmLike],
    *,
    reliability_curve: ReliabilityCurve,
    config: InAppBacktestConfig | None = None,
) -> InAppBacktestResult:
    """Run a deterministic stratified holdout backtest for one user's ratings."""
    resolved = config if config is not None else InAppBacktestConfig()
    films = tuple(user_films)
    tmdb_ids, ratings, positions = _usable_ratings(catalogue, films)
    if tmdb_ids.size < resolved.min_ratings:
        raise IneligibleUserError(
            "too_few_ratings",
            f"at least {resolved.min_ratings} usable catalogue-backed ratings are required "
            f"for backtesting; found {tmdb_ids.size}",
        )

    split = split_user_holdout(
        tmdb_ids,
        ratings,
        holdout_fraction=resolved.holdout_fraction,
        seed=resolved.seed,
    )
    train_indices = np.asarray(split.train_indices, dtype=np.int64)
    test_indices = np.asarray(split.test_indices, dtype=np.int64)
    if train_indices.size == 0 or test_indices.size == 0:
        raise IneligibleUserError(
            "too_few_ratings",
            "backtest holdout must leave at least one training and one hidden rating",
        )

    train_ids = tmdb_ids[train_indices]
    train_ratings = ratings[train_indices]
    train_positions = positions[train_indices]
    test_ids = tmdb_ids[test_indices]
    test_ratings = ratings[test_indices]
    test_positions = positions[test_indices]
    train_target = (train_ratings >= LIKE_RATING_THRESHOLD).astype(np.int64)
    test_target = (test_ratings >= LIKE_RATING_THRESHOLD).astype(np.int64)

    if train_ids.size < MIN_RATINGS:
        raise IneligibleUserError(
            "too_few_ratings",
            f"backtest training split needs at least {MIN_RATINGS} ratings; "
            f"found {train_ids.size}",
        )
    train_counts = np.bincount(train_target, minlength=2)
    positives = int(train_counts[1])
    negatives = int(train_counts[0])
    if positives == 0 or negatives == 0:
        raise IneligibleUserError(
            "single_class",
            "backtest training split must include both ≥3.5★ and <3.5★ ratings",
        )
    minority = min(positives, negatives)
    if minority < 3:
        raise IneligibleUserError(
            "too_few_per_class",
            "backtest training split needs at least 3 positive and 3 negative ratings "
            f"for nested CV; found {positives} positive and {negatives} negative",
        )

    train_matrix = catalogue.feature_matrix[train_positions]
    test_matrix = catalogue.feature_matrix[test_positions]
    outer_splits = min(DEFAULT_FOLDS, minority)
    min_per_class = min(MIN_PER_CLASS, minority)
    fit = train_calibrated_content_model(
        train_matrix,
        train_target,
        prior=reliability_curve,
        prior_strength=resolved.prior_strength,
        c_grid=resolved.c_grid,
        outer_splits=outer_splits,
        seed=resolved.seed,
        min_ratings=MIN_RATINGS,
        min_per_class=min_per_class,
    )

    test_probabilities = np.asarray(fit.predict_proba(test_matrix), dtype=np.float64)
    film_ids = np.asarray([film.tmdb_id for film in catalogue.films], dtype=np.int64)
    unseen_mask = ~np.isin(film_ids, train_ids)
    candidate_positions = np.flatnonzero(unseen_mask)
    candidate_ids = film_ids[candidate_positions]
    candidate_matrix = catalogue.feature_matrix[candidate_positions]
    candidate_scores = np.asarray(fit.predict_proba(candidate_matrix), dtype=np.float64)
    ranked_ids = _rank_ids(candidate_ids, candidate_scores)

    relevant_ids = {
        int(tmdb_id)
        for tmdb_id, target in zip(test_ids, test_target, strict=True)
        if int(target) == 1
    }
    metrics = InAppBacktestMetrics(
        ndcg_at_10=ndcg_at_k(ranked_ids, relevant_ids, k=resolved.ndcg_k),
        recall_at_20=recall_at_k(ranked_ids, relevant_ids, k=resolved.recall_k),
        brier=brier_score(test_probabilities, test_target),
        ece=expected_calibration_error(
            test_probabilities, test_target, n_bins=resolved.ece_bins
        ),
    )
    test_positives = int(test_target.sum())
    manifest = getattr(catalogue, "manifest", None)
    return InAppBacktestResult(
        config=resolved,
        counts=InAppBacktestCounts(
            total_ratings=int(tmdb_ids.size),
            train_ratings=int(train_ids.size),
            test_ratings=int(test_ids.size),
            test_positives=test_positives,
            test_negatives=int(test_ids.size) - test_positives,
        ),
        metrics=metrics,
        catalogue_version=getattr(manifest, "version", None),
        fingerprint=backtest_fingerprint(films),
    )


# Convenience alias for callers that prefer the shorter name.
run_backtest = run_in_app_backtest
