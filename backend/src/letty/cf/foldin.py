"""SVD++ user fold-in and collaborative probability helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.model_selection import StratifiedKFold

from letty.cf.models import LoadedSvdppItemFactors

CF_MIN_MAPPED_RATINGS = 10
DEFAULT_FOLDIN_RIDGE = 20.0


class CfIneligibleError(ValueError):
    """Raised when a user has too few mapped ratings for collaborative scoring."""


@dataclass(frozen=True)
class SvdppFoldInFit:
    """A user latent vector fitted to a frozen item-factor artifact."""

    global_mean: float
    item_bias: NDArray[np.float64]
    item_factors: NDArray[np.float64]
    implicit_factors: NDArray[np.float64]
    tmdb_ids: NDArray[np.int64]
    user_factors: NDArray[np.float64]
    rated_tmdb_ids: tuple[int, ...]
    rated_count: int
    mapped_count: int
    ridge_strength: float

    def predict_rating(self, tmdb_ids: ArrayLike) -> NDArray[np.float64]:
        ids = np.asarray(tmdb_ids)
        if ids.ndim != 1:
            raise ValueError("tmdb_ids must be one-dimensional")
        predictions = np.full(ids.shape[0], np.nan, dtype=np.float64)
        lookup = {
            int(tmdb_id): index
            for index, tmdb_id in enumerate(self.tmdb_ids)
        }
        implicit_sum = np.zeros(self.user_factors.size, dtype=np.float64)
        for tmdb_id in self.rated_tmdb_ids:
            index = lookup.get(int(tmdb_id))
            if index is not None:
                implicit_sum += self.implicit_factors[index]
        if self.rated_count > 0:
            implicit_mean = implicit_sum / math.sqrt(float(self.rated_count))
        else:
            implicit_mean = np.zeros(self.user_factors.size, dtype=np.float64)

        for position, tmdb_id in enumerate(ids):
            if isinstance(tmdb_id, bool) or not isinstance(tmdb_id, (int, np.integer)):
                continue
            index = lookup.get(int(tmdb_id))
            if index is None:
                continue
            candidate_vector = self.item_factors[index]
            rating = (
                self.global_mean
                + float(self.item_bias[index])
                + float(candidate_vector @ (self.user_factors + implicit_mean))
            )
            predictions[position] = rating
        return predictions


def fold_in_svdpp(
    artifact: LoadedSvdppItemFactors,
    rated_tmdb_ids: Sequence[int],
    ratings: Sequence[float],
    *,
    ridge_strength: float = DEFAULT_FOLDIN_RIDGE,
) -> SvdppFoldInFit | None:
    """Fit a ridge user vector from at least 10 mapped ratings.

    A mapped film absent from the frozen artifact contributes no evidence.
    """
    if isinstance(ridge_strength, bool) or not math.isfinite(ridge_strength) or ridge_strength < 0:
        raise ValueError("ridge_strength must be finite and >= 0")
    if len(rated_tmdb_ids) != len(ratings):
        raise ValueError("rated_tmdb_ids and ratings must have the same length")

    mapped: dict[int, float] = {}
    for tmdb_id, rating in zip(rated_tmdb_ids, ratings, strict=True):
        if (
            isinstance(tmdb_id, bool)
            or not isinstance(tmdb_id, int)
            or tmdb_id <= 0
            or isinstance(rating, bool)
            or not math.isfinite(rating)
            or not 0.5 <= float(rating) <= 5.0
        ):
            continue
        mapped[tmdb_id] = float(rating)

    mapped_items: dict[int, tuple[int, float]] = {}
    for tmdb_id, rating in mapped.items():
        item_index = artifact.item_index(tmdb_id)
        if item_index is not None:
            mapped_items[tmdb_id] = (item_index, rating)
    if len(mapped_items) < CF_MIN_MAPPED_RATINGS:
        return None

    rows: list[np.ndarray] = []
    targets: list[float] = []
    implicit_rows = [
        artifact.implicit_factors[item_index]
        for item_index, _ in mapped_items.values()
    ]
    implicit_mean = (
        np.sum(np.asarray(implicit_rows), axis=0) / math.sqrt(len(implicit_rows))
        if implicit_rows
        else np.zeros(artifact.factor_count, dtype=np.float64)
    )
    for _tmdb_id, (item_index, rating) in mapped_items.items():
        item_vector = artifact.item_factors[item_index]
        target = (
            rating
            - artifact.global_mean
            - float(artifact.item_bias[item_index])
            - float(item_vector @ implicit_mean)
        )
        rows.append(item_vector)
        targets.append(target)

    if len(rows) < CF_MIN_MAPPED_RATINGS:
        return None
    design = np.vstack(rows)
    target_array = np.asarray(targets, dtype=np.float64)
    gram = design.T @ design + ridge_strength * np.eye(design.shape[1])
    rhs = design.T @ target_array
    try:
        user_factors = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        user_factors = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    if not np.isfinite(user_factors).all():
        raise CfIneligibleError("collaborative fold-in produced non-finite factors")

    fit = SvdppFoldInFit(
        global_mean=artifact.global_mean,
        item_bias=artifact.item_bias,
        item_factors=artifact.item_factors,
        implicit_factors=artifact.implicit_factors,
        tmdb_ids=artifact.tmdb_ids,
        user_factors=user_factors,
        rated_tmdb_ids=tuple(mapped_items),
        rated_count=len(mapped_items),
        mapped_count=len(rows),
        ridge_strength=ridge_strength,
    )
    return fit


def count_mapped_ratings(
    artifact: LoadedSvdppItemFactors,
    rated_tmdb_ids: Sequence[int],
    ratings: Sequence[float],
) -> int:
    """Count valid ratings that have a row in the frozen item-factor artifact."""
    if len(rated_tmdb_ids) != len(ratings):
        raise ValueError("rated_tmdb_ids and ratings must have the same length")
    mapped: set[int] = set()
    for tmdb_id, rating in zip(rated_tmdb_ids, ratings, strict=True):
        if (
            isinstance(tmdb_id, bool)
            or not isinstance(tmdb_id, int)
            or tmdb_id <= 0
            or isinstance(rating, bool)
            or not math.isfinite(rating)
            or not 0.5 <= float(rating) <= 5.0
        ):
            continue
        if artifact.item_index(tmdb_id) is not None:
            mapped.add(tmdb_id)
    return len(mapped)


def cf_probability(rating: float) -> float:
    """Map a frozen-factor predicted rating to a bounded probability."""
    if not math.isfinite(rating):
        return float("nan")
    clipped = min(5.0, max(0.5, rating))
    return (clipped - 0.5) / 4.5


def nested_cf_probabilities(
    artifact: LoadedSvdppItemFactors,
    rated_tmdb_ids: Sequence[int],
    ratings: Sequence[float],
    y: Sequence[int],
    *,
    outer_splits: int = 5,
    seed: int = 42,
    ridge_strength: float = DEFAULT_FOLDIN_RIDGE,
) -> NDArray[np.float64]:
    """Generate outer-fold CF probabilities without using held-out ratings for fold-in."""
    if len(rated_tmdb_ids) != len(ratings) or len(rated_tmdb_ids) != len(y):
        raise ValueError("rated_tmdb_ids, ratings, and y must have the same length")
    target = np.asarray(y, dtype=np.int64)
    if target.ndim != 1 or not np.all((target == 0) | (target == 1)):
        raise ValueError("y must be a one-dimensional binary target")
    counts = np.bincount(target, minlength=2)
    if outer_splits < 2 or outer_splits > int(counts.min()):
        raise ValueError("outer_splits cannot be supported by the target class counts")

    ids = np.asarray(rated_tmdb_ids, dtype=np.int64)
    rating_array = np.asarray(ratings, dtype=np.float64)
    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    probabilities = np.full(target.shape[0], np.nan, dtype=np.float64)
    for train_idx, valid_idx in outer.split(ids.reshape(-1, 1), target):
        fit = fold_in_svdpp(
            artifact,
            ids[train_idx].tolist(),
            rating_array[train_idx].tolist(),
            ridge_strength=ridge_strength,
        )
        if fit is None:
            continue
        for position in valid_idx:
            predicted = float(
                fit.predict_rating(np.asarray([int(ids[position])], dtype=np.int64))[0]
            )
            probabilities[position] = cf_probability(predicted)
    if not np.isfinite(probabilities).all():
        return probabilities
    return probabilities
