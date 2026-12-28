"""Offline MovieLens holdout benchmarks for Letty's recommendation models.

Each eligible MovieLens user gets a deterministic stratified holdout of their
catalogue-backed ratings. All models are trained without the held-out ratings and
evaluated on the same user cohort:

* ``popularity`` ranks unseen catalogue films by how many users rated them,
* ``content_only`` uses the calibrated per-user sparse content model,
* ``cf_only`` uses frozen SVD++ item factors with ridge fold-in,
* ``hybrid`` combines calibrated content scores and fold-in CF scores via a
  nested-CV stacker.

Ranking metrics treat held-out ratings >= 3.5 stars as relevant. Probability
metrics are computed on the held-out rating rows with available predictions.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from letty.catalogue import CatalogueSnapshot, LoadedCatalogue
from letty.cf import (
    DEFAULT_FOLDIN_RIDGE,
    LoadedSvdppItemFactors,
    cf_probability,
    fold_in_svdpp,
    nested_cf_probabilities,
)
from letty.cf.models import MovieLensDataset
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
    eligibility_reason,
    train_calibrated_content_model,
)
from letty.modeling.hybrid import (
    DEFAULT_HYBRID_SHRINKAGE,
    HybridStackerFit,
    fit_hybrid_stacker,
)

EVALUATION_SCHEMA_VERSION = "offline-evaluation-v1"
LIKE_RATING_THRESHOLD = 3.5

MODEL_POPULARITY = "popularity"
MODEL_CONTENT_ONLY = "content_only"
MODEL_CF_ONLY = "cf_only"
MODEL_HYBRID = "hybrid"

DEFAULT_POPULARITY_PRIOR_STRENGTH = 5.0


def _is_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _validate_positive_int(value: object, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")


@dataclass(frozen=True)
class EvaluationConfig:
    """Settings controlling the MovieLens holdout benchmark."""

    holdout_fraction: float = 0.2
    seed: int = DEFAULT_SEED
    max_users: int | None = 100
    min_ratings: int = MIN_RATINGS
    min_per_class: int = MIN_PER_CLASS
    c_grid: tuple[float, ...] = DEFAULT_C_GRID
    prior_strength: float = 20.0
    ridge_strength: float = DEFAULT_FOLDIN_RIDGE
    hybrid_shrink_strength: float = DEFAULT_HYBRID_SHRINKAGE
    popularity_prior_strength: float = DEFAULT_POPULARITY_PRIOR_STRENGTH
    ndcg_k: int = 10
    recall_k: int = 20
    ece_bins: int = 10

    def __post_init__(self) -> None:
        if not _is_finite_number(self.holdout_fraction) or not (
            0.0 < float(self.holdout_fraction) < 1.0
        ):
            raise ValueError("holdout_fraction must be between 0 and 1")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.max_users is not None and (
            isinstance(self.max_users, bool)
            or not isinstance(self.max_users, int)
            or self.max_users < 1
        ):
            raise ValueError("max_users must be a positive integer or None")
        if (
            isinstance(self.min_ratings, bool)
            or not isinstance(self.min_ratings, int)
            or self.min_ratings < 2
        ):
            raise ValueError("min_ratings must be an integer >= 2")
        if (
            isinstance(self.min_per_class, bool)
            or not isinstance(self.min_per_class, int)
            or self.min_per_class < 2
        ):
            raise ValueError("min_per_class must be an integer >= 2")
        grid = tuple(float(c) for c in self.c_grid)
        if not grid or any(not math.isfinite(c) or c <= 0.0 for c in grid):
            raise ValueError("c_grid must contain finite values > 0")
        object.__setattr__(self, "c_grid", tuple(sorted(set(grid))))
        for name in (
            "prior_strength",
            "ridge_strength",
            "hybrid_shrink_strength",
        ):
            value = getattr(self, name)
            if not _is_finite_number(value) or float(value) < 0.0:
                raise ValueError(f"{name} must be a finite number >= 0")
        if not _is_finite_number(self.popularity_prior_strength) or float(
            self.popularity_prior_strength
        ) <= 0.0:
            raise ValueError("popularity_prior_strength must be a finite number > 0")
        _validate_positive_int(self.ndcg_k, name="ndcg_k")
        _validate_positive_int(self.recall_k, name="recall_k")
        _validate_positive_int(self.ece_bins, name="ece_bins")

    def to_dict(self) -> dict[str, Any]:
        return {
            "holdout_fraction": float(self.holdout_fraction),
            "seed": int(self.seed),
            "max_users": self.max_users,
            "min_ratings": int(self.min_ratings),
            "min_per_class": int(self.min_per_class),
            "c_grid": list(self.c_grid),
            "prior_strength": float(self.prior_strength),
            "ridge_strength": float(self.ridge_strength),
            "hybrid_shrink_strength": float(self.hybrid_shrink_strength),
            "popularity_prior_strength": float(self.popularity_prior_strength),
            "ndcg_k": int(self.ndcg_k),
            "recall_k": int(self.recall_k),
            "ece_bins": int(self.ece_bins),
        }


@dataclass(frozen=True)
class HoldoutSplit:
    """Indices into a user's sorted rating arrays for train and held-out rows."""

    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]


def split_user_holdout(
    tmdb_ids: Sequence[int] | NDArray[np.int64],
    ratings: Sequence[float] | NDArray[np.float64],
    *,
    holdout_fraction: float = 0.2,
    seed: int = DEFAULT_SEED,
) -> HoldoutSplit:
    """Create a deterministic stratified per-user holdout.

    Ratings are sorted by TMDB ID before splitting. Each class contributes at least one
    held-out row when it has at least two rows, while always leaving at least one row
    per class in training when possible.
    """
    if not _is_finite_number(holdout_fraction) or not (
        0.0 < float(holdout_fraction) < 1.0
    ):
        raise ValueError("holdout_fraction must be between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    ids = np.asarray(tmdb_ids, dtype=np.int64)
    values = np.asarray(ratings, dtype=np.float64)
    if ids.ndim != 1 or values.ndim != 1:
        raise ValueError("tmdb_ids and ratings must be one-dimensional")
    if ids.shape != values.shape:
        raise ValueError("tmdb_ids and ratings must have the same length")
    if not np.all(np.isfinite(values)):
        raise ValueError("ratings must be finite")

    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    sorted_ratings = values[order]
    targets = sorted_ratings >= LIKE_RATING_THRESHOLD
    rng = np.random.default_rng(seed)

    test_positions: list[int] = []
    train_positions: list[int] = []
    for class_value in (False, True):
        class_positions = np.flatnonzero(targets == class_value)
        if class_positions.size <= 1:
            train_positions.extend(int(position) for position in class_positions)
            continue
        n_test = max(1, int(round(class_positions.size * float(holdout_fraction))))
        n_test = min(n_test, int(class_positions.size) - 1)
        shuffled = rng.permutation(class_positions)
        test_positions.extend(int(position) for position in shuffled[:n_test])
        train_positions.extend(int(position) for position in shuffled[n_test:])

    train_indices = tuple(
        sorted(train_positions, key=lambda position: int(sorted_ids[position]))
    )
    test_indices = tuple(
        sorted(test_positions, key=lambda position: int(sorted_ids[position]))
    )
    return HoldoutSplit(train_indices=train_indices, test_indices=test_indices)


@dataclass(frozen=True)
class ModelMetrics:
    """Aggregate metrics for one benchmark model."""

    model: str
    ndcg_at_10: float
    recall_at_20: float
    brier: float
    ece: float
    evaluated_users: int
    scored_ratings: int
    ece_bins: int
    ndcg_k: int
    recall_k: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "ndcg_at_10": float(self.ndcg_at_10),
            "recall_at_20": float(self.recall_at_20),
            "brier": float(self.brier),
            "ece": float(self.ece),
            "evaluated_users": int(self.evaluated_users),
            "scored_ratings": int(self.scored_ratings),
            "ece_bins": int(self.ece_bins),
            "ndcg_k": int(self.ndcg_k),
            "recall_k": int(self.recall_k),
        }


@dataclass(frozen=True)
class ProbabilitySample:
    """Out-of-sample binary predictions and outcomes for one user and model."""

    probabilities: tuple[float, ...]
    outcomes: tuple[int, ...]


@dataclass(frozen=True)
class UserModelMetrics:
    ndcg_at_10: float
    recall_at_20: float
    brier: float | None = None
    ece: float | None = None
    scored_ratings: int = 0


@dataclass(frozen=True)
class UserEvaluation:
    user_id: int
    train_ratings: int
    test_ratings: int
    test_positives: int
    total_ratings: int
    models: Mapping[str, UserModelMetrics]
    probability_samples: Mapping[str, ProbabilitySample] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkResult:
    """Result of an offline MovieLens holdout benchmark."""

    metrics: Mapping[str, ModelMetrics]
    users: tuple[UserEvaluation, ...]
    config: EvaluationConfig
    catalogue_version: str | None
    svdpp_version: str | None

    def __getitem__(self, model: str) -> ModelMetrics:
        return self.metrics[_normalize_model_name(model)]

    @property
    def user_count(self) -> int:
        return len(self.users)

    @property
    def rating_count(self) -> int:
        return sum(user.test_ratings for user in self.users)

    @property
    def positive_count(self) -> int:
        return sum(user.test_positives for user in self.users)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "artifact_versions": {
                "catalogue": self.catalogue_version,
                "svdpp_item_factors": self.svdpp_version,
            },
            "config": self.config.to_dict(),
            "user_count": self.user_count,
            "rating_count": self.rating_count,
            "positive_count": self.positive_count,
            "metrics": {
                name: metrics.to_dict() for name, metrics in self.metrics.items()
            },
            "per_user": [
                {
                    "user_id": user.user_id,
                    "total_ratings": user.total_ratings,
                    "train_ratings": user.train_ratings,
                    "test_ratings": user.test_ratings,
                    "test_positives": user.test_positives,
                    "models": {
                        name: {
                            "ndcg_at_10": metrics.ndcg_at_10,
                            "recall_at_20": metrics.recall_at_20,
                            "brier": metrics.brier,
                            "ece": metrics.ece,
                            "scored_ratings": metrics.scored_ratings,
                            "probabilities": list(
                                user.probability_samples[name].probabilities
                            )
                            if name in user.probability_samples
                            else [],
                            "outcomes": list(
                                user.probability_samples[name].outcomes
                            )
                            if name in user.probability_samples
                            else [],
                        }
                        for name, metrics in user.models.items()
                    },
                }
                for user in self.users
            ],
        }


def _normalize_model_name(model: str) -> str:
    return model.strip().casefold().replace("-", "_")


def _group_catalogue_ratings(
    dataset: MovieLensDataset,
    catalogue_positions: Mapping[int, int],
) -> dict[int, tuple[NDArray[np.int64], NDArray[np.float64]]]:
    grouped: dict[int, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for user_id, movie_id, rating in zip(
        dataset.user_ids, dataset.movie_ids, dataset.ratings, strict=True
    ):
        tmdb_id = dataset.links.get(int(movie_id))
        if tmdb_id is None or tmdb_id not in catalogue_positions:
            continue
        value = float(rating)
        if not math.isfinite(value):
            continue
        grouped[int(user_id)][int(tmdb_id)].append(value)

    result: dict[int, tuple[NDArray[np.int64], NDArray[np.float64]]] = {}
    for user_id in sorted(grouped):
        film_ratings = grouped[user_id]
        tmdb_ids = np.asarray(sorted(film_ratings), dtype=np.int64)
        values = np.asarray(
            [float(np.mean(film_ratings[int(tmdb_id)])) for tmdb_id in tmdb_ids],
            dtype=np.float64,
        )
        result[user_id] = (tmdb_ids, values)
    return result


def _rank_ids(ids: NDArray[np.int64], scores: NDArray[np.float64]) -> list[int]:
    safe_scores = np.where(np.isfinite(scores), scores, -np.inf)
    order = np.lexsort((ids, -safe_scores))
    return [int(item) for item in ids[order]]


def _cf_probabilities(predicted_ratings: NDArray[np.float64]) -> NDArray[np.float64]:
    values = np.asarray(predicted_ratings, dtype=np.float64)
    finite = np.isfinite(values)
    probabilities = np.full(values.shape, np.nan, dtype=np.float64)
    if np.any(finite):
        clipped = np.clip(values[finite], 0.5, 5.0)
        probabilities[finite] = (clipped - 0.5) / 4.5
    return probabilities


def _hybrid_scores(
    hybrid_fit: HybridStackerFit,
    content_scores: NDArray[np.float64],
    cf_scores: NDArray[np.float64],
) -> NDArray[np.float64]:
    content = np.asarray(content_scores, dtype=np.float64)
    combined = np.clip(content.copy(), 0.0, 1.0)
    finite = np.isfinite(cf_scores)
    if hybrid_fit.model is not None and bool(np.any(finite)):
        combined[finite] = hybrid_fit.predict(content[finite], cf_scores[finite])
    return np.clip(combined, 0.0, 1.0)


def _add_probability_metrics(
    store: dict[str, tuple[list[float], list[float]]],
    model: str,
    probabilities: NDArray[np.float64],
    outcomes: NDArray[np.int64],
) -> None:
    predictions_list, outcome_list = store[model]
    finite = np.isfinite(probabilities)
    predictions_list.extend(float(value) for value in probabilities[finite])
    outcome_list.extend(int(value) for value in outcomes[finite])


def run_offline_benchmark(
    dataset: MovieLensDataset,
    catalogue: CatalogueSnapshot | LoadedCatalogue,
    *,
    svdpp_item_factors: LoadedSvdppItemFactors | None = None,
    reliability_curve: ReliabilityCurve | None = None,
    config: EvaluationConfig | None = None,
) -> BenchmarkResult:
    """Run popularity, content-only, CF-only, and hybrid MovieLens holdout benchmarks.

    Users are included only when their training split is eligible for the content model
    and, when an SVD++ artifact is supplied, has enough mapped ratings for CF fold-in.
    All reported models are evaluated on the same held-out users.
    """
    resolved = config if config is not None else EvaluationConfig()
    curve = reliability_curve if reliability_curve is not None else ReliabilityCurve.identity()
    films = catalogue.films
    if not films:
        raise ValueError("catalogue must contain at least one film")
    catalogue_positions = {
        film.tmdb_id: index for index, film in enumerate(films)
    }
    film_ids = np.asarray([film.tmdb_id for film in films], dtype=np.int64)
    grouped = _group_catalogue_ratings(dataset, catalogue_positions)
    if not grouped:
        raise ValueError("no MovieLens ratings map to catalogue films")
    dataset_rating_counts = Counter(
        int(user_id) for user_id in np.asarray(dataset.user_ids).tolist()
    )

    global_counts = np.zeros(len(films), dtype=np.float64)
    global_positives = np.zeros(len(films), dtype=np.float64)
    for tmdb_ids, ratings in grouped.values():
        positions = np.asarray(
            [catalogue_positions[int(tmdb_id)] for tmdb_id in tmdb_ids],
            dtype=np.int64,
        )
        global_counts[positions] += 1.0
        global_positives[positions] += (ratings >= LIKE_RATING_THRESHOLD).astype(
            np.float64
        )
    total_global_ratings = float(global_counts.sum())
    global_like_rate = (
        float(global_positives.sum() / total_global_ratings)
        if total_global_ratings > 0.0
        else 0.5
    )

    model_names = [MODEL_POPULARITY, MODEL_CONTENT_ONLY]
    if svdpp_item_factors is not None:
        model_names.extend((MODEL_CF_ONLY, MODEL_HYBRID))

    ranking_scores: dict[str, list[float]] = {name: [] for name in model_names}
    recall_scores: dict[str, list[float]] = {name: [] for name in model_names}
    probability_store: dict[str, tuple[list[float], list[float]]] = {
        name: ([], []) for name in model_names
    }
    user_results: list[UserEvaluation] = []

    for user_id in sorted(grouped):
        if resolved.max_users is not None and len(user_results) >= resolved.max_users:
            break
        all_ids, all_ratings = grouped[user_id]
        user_seed = (resolved.seed + user_id) % (2**32 - 1)
        split = split_user_holdout(
            all_ids,
            all_ratings,
            holdout_fraction=resolved.holdout_fraction,
            seed=user_seed,
        )
        if not split.test_indices:
            continue
        train_indices = np.asarray(split.train_indices, dtype=np.int64)
        test_indices = np.asarray(split.test_indices, dtype=np.int64)
        train_ids = all_ids[train_indices]
        train_ratings = all_ratings[train_indices]
        test_ids = all_ids[test_indices]
        test_ratings = all_ratings[test_indices]
        train_target = (train_ratings >= LIKE_RATING_THRESHOLD).astype(np.int64)
        test_target = (test_ratings >= LIKE_RATING_THRESHOLD).astype(np.int64)
        relevant_ids = {
            int(tmdb_id)
            for tmdb_id, target in zip(test_ids, test_target, strict=True)
            if int(target) == 1
        }
        if not relevant_ids:
            continue

        if (
            eligibility_reason(
                train_target,
                min_ratings=resolved.min_ratings,
                min_per_class=resolved.min_per_class,
            )
            is not None
        ):
            continue

        cf_fit = None
        if svdpp_item_factors is not None:
            cf_fit = fold_in_svdpp(
                svdpp_item_factors,
                train_ids.tolist(),
                train_ratings.tolist(),
                ridge_strength=resolved.ridge_strength,
            )
            if cf_fit is None:
                continue

        train_positions = np.asarray(
            [catalogue_positions[int(tmdb_id)] for tmdb_id in train_ids],
            dtype=np.int64,
        )
        test_positions = np.asarray(
            [catalogue_positions[int(tmdb_id)] for tmdb_id in test_ids],
            dtype=np.int64,
        )
        train_matrix = catalogue.feature_matrix[train_positions]
        test_matrix = catalogue.feature_matrix[test_positions]

        train_counts = np.bincount(train_target, minlength=2)
        minority_count = int(train_counts.min())
        outer_splits = min(DEFAULT_FOLDS, minority_count)
        content_fit = train_calibrated_content_model(
            train_matrix,
            train_target,
            prior=curve,
            prior_strength=resolved.prior_strength,
            c_grid=resolved.c_grid,
            outer_splits=outer_splits,
            seed=user_seed,
            min_ratings=resolved.min_ratings,
            min_per_class=resolved.min_per_class,
        )

        unseen_mask = ~np.isin(film_ids, train_ids)
        candidate_positions = np.flatnonzero(unseen_mask)
        candidate_ids = film_ids[candidate_positions]
        candidate_matrix = catalogue.feature_matrix[candidate_positions]

        content_candidates = content_fit.predict_proba(candidate_matrix)
        content_test = content_fit.predict_proba(test_matrix)

        # Popularity counts exclude this user's held-out rows to avoid self-leakage.
        user_counts = global_counts.copy()
        user_positives = global_positives.copy()
        user_counts[test_positions] -= 1.0
        user_positives[test_positions] -= test_target.astype(np.float64)
        popularity_candidates = user_counts[candidate_positions]
        prior_strength = float(resolved.popularity_prior_strength)
        popularity_test = (
            user_positives[test_positions] + prior_strength * global_like_rate
        ) / (user_counts[test_positions] + prior_strength)

        ranked_lists: dict[str, list[int]] = {
            MODEL_POPULARITY: _rank_ids(candidate_ids, popularity_candidates),
            MODEL_CONTENT_ONLY: _rank_ids(candidate_ids, content_candidates),
        }
        model_probabilities: dict[str, NDArray[np.float64]] = {
            MODEL_POPULARITY: np.asarray(popularity_test, dtype=np.float64),
            MODEL_CONTENT_ONLY: np.asarray(content_test, dtype=np.float64),
        }

        if svdpp_item_factors is not None and cf_fit is not None:
            cf_candidates = _cf_probabilities(cf_fit.predict_rating(candidate_ids))
            cf_test = _cf_probabilities(cf_fit.predict_rating(test_ids))
            cf_oof = nested_cf_probabilities(
                svdpp_item_factors,
                train_ids.tolist(),
                train_ratings.tolist(),
                train_target.tolist(),
                outer_splits=outer_splits,
                seed=user_seed,
                ridge_strength=resolved.ridge_strength,
            )
            fallback_cf = cf_probability(svdpp_item_factors.global_mean)
            cf_oof = np.where(np.isfinite(cf_oof), cf_oof, fallback_cf)
            hybrid_fit = fit_hybrid_stacker(
                content_fit.content.oof.probabilities,
                train_target,
                cf_scores=cf_oof,
                c_grid=resolved.c_grid,
                outer_splits=outer_splits,
                seed=user_seed,
                shrink_strength=resolved.hybrid_shrink_strength,
            )
            hybrid_candidates = _hybrid_scores(
                hybrid_fit, content_candidates, cf_candidates
            )
            hybrid_test = _hybrid_scores(hybrid_fit, content_test, cf_test)
            ranked_lists[MODEL_CF_ONLY] = _rank_ids(candidate_ids, cf_candidates)
            ranked_lists[MODEL_HYBRID] = _rank_ids(candidate_ids, hybrid_candidates)
            model_probabilities[MODEL_CF_ONLY] = cf_test
            model_probabilities[MODEL_HYBRID] = hybrid_test

        user_metrics: dict[str, UserModelMetrics] = {}
        user_samples: dict[str, ProbabilitySample] = {}
        for model in model_names:
            ranked = ranked_lists[model]
            ndcg = ndcg_at_k(ranked, relevant_ids, k=resolved.ndcg_k)
            recall = recall_at_k(ranked, relevant_ids, k=resolved.recall_k)
            ranking_scores[model].append(ndcg)
            recall_scores[model].append(recall)
            _add_probability_metrics(
                probability_store,
                model,
                model_probabilities[model],
                test_target,
            )
            finite_mask = np.isfinite(model_probabilities[model])
            sample_probabilities = tuple(
                float(value) for value in model_probabilities[model][finite_mask]
            )
            sample_outcomes = tuple(
                int(value) for value in test_target[finite_mask]
            )
            user_samples[model] = ProbabilitySample(
                probabilities=sample_probabilities,
                outcomes=sample_outcomes,
            )
            if sample_probabilities:
                outcomes_float = np.asarray(sample_outcomes, dtype=np.float64)
                user_brier = brier_score(
                    np.asarray(sample_probabilities, dtype=np.float64),
                    outcomes_float,
                )
                user_ece = expected_calibration_error(
                    np.asarray(sample_probabilities, dtype=np.float64),
                    outcomes_float,
                    n_bins=resolved.ece_bins,
                )
            else:
                user_brier = None
                user_ece = None
            user_metrics[model] = UserModelMetrics(
                ndcg_at_10=ndcg,
                recall_at_20=recall,
                brier=user_brier,
                ece=user_ece,
                scored_ratings=len(sample_probabilities),
            )
        user_results.append(
            UserEvaluation(
                user_id=user_id,
                train_ratings=int(train_ids.size),
                test_ratings=int(test_ids.size),
                test_positives=len(relevant_ids),
                total_ratings=int(dataset_rating_counts.get(user_id, all_ids.size)),
                models=user_metrics,
                probability_samples=user_samples,
            )
        )

    if not user_results:
        requirement = (
            "training content eligibility and at least 10 mapped CF ratings"
            if svdpp_item_factors is not None
            else "training content eligibility"
        )
        raise ValueError(
            "no eligible MovieLens users for offline evaluation "
            f"(requires catalogue-backed held-out positives, {requirement})"
        )

    aggregate: dict[str, ModelMetrics] = {}
    for model in model_names:
        ndcg_values = ranking_scores[model]
        recall_values = recall_scores[model]
        predictions_list, outcome_list = probability_store[model]
        if predictions_list:
            predictions = np.asarray(predictions_list, dtype=np.float64)
            outcomes = np.asarray(outcome_list, dtype=np.float64)
            brier = brier_score(predictions, outcomes)
            ece = expected_calibration_error(
                predictions, outcomes, n_bins=resolved.ece_bins
            )
        else:
            brier = float("nan")
            ece = float("nan")
        aggregate[model] = ModelMetrics(
            model=model,
            ndcg_at_10=float(np.mean(ndcg_values)),
            recall_at_20=float(np.mean(recall_values)),
            brier=brier,
            ece=ece,
            evaluated_users=len(user_results),
            scored_ratings=len(predictions_list),
            ece_bins=resolved.ece_bins,
            ndcg_k=resolved.ndcg_k,
            recall_k=resolved.recall_k,
        )

    catalogue_manifest = getattr(catalogue, "manifest", None)
    catalogue_version = (
        catalogue_manifest.version if catalogue_manifest is not None else None
    )
    svdpp_version = (
        svdpp_item_factors.manifest.version
        if svdpp_item_factors is not None
        else None
    )
    return BenchmarkResult(
        metrics=aggregate,
        users=tuple(user_results),
        config=resolved,
        catalogue_version=catalogue_version,
        svdpp_version=svdpp_version,
    )
