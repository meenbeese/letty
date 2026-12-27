"""Build a global reliability curve from user-level MovieLens holdout predictions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression

from letty.catalogue.models import CatalogueSnapshot, LoadedCatalogue
from letty.cf.models import MovieLensDataset
from letty.modeling.calibration import ReliabilityCurve
from letty.modeling.content import (
    DEFAULT_C_GRID,
    DEFAULT_SEED,
    MIN_PER_CLASS,
    MIN_RATINGS,
    eligibility_reason,
    nested_oof_probabilities,
)

LIKE_RATING_THRESHOLD = 3.5


@dataclass(frozen=True)
class ReliabilityCurveBuild:
    curve: ReliabilityCurve
    user_count: int
    rating_count: int


def build_reliability_curve_from_movielens(
    dataset: MovieLensDataset,
    catalogue: CatalogueSnapshot | LoadedCatalogue,
    *,
    max_users: int | None = 100,
    seed: int = DEFAULT_SEED,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
) -> ReliabilityCurveBuild:
    """Fit an isotonic prior to nested out-of-fold predictions from MovieLens users.

    Each user's predictions are generated without training on the rating being scored.
    MovieLens IDs are mapped through ``links.csv`` and duplicate user/TMDB ratings are
    averaged before applying the production 3.5-star like threshold.
    """
    if max_users is not None and (
        isinstance(max_users, bool) or not isinstance(max_users, int) or max_users < 1
    ):
        raise ValueError("max_users must be a positive integer or None")

    catalogue_positions = {film.tmdb_id: index for index, film in enumerate(catalogue.films)}
    grouped: dict[int, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for user_id, movie_id, rating in zip(
        dataset.user_ids, dataset.movie_ids, dataset.ratings, strict=True
    ):
        tmdb_id = dataset.links.get(int(movie_id))
        if tmdb_id in catalogue_positions:
            grouped[int(user_id)][tmdb_id].append(float(rating))

    eligible: list[tuple[int, NDArray[np.int64], NDArray[np.int64]]] = []
    for user_id in sorted(grouped):
        film_ratings = grouped[user_id]
        tmdb_ids = np.asarray(sorted(film_ratings), dtype=np.int64)
        ratings = np.asarray(
            [np.mean(film_ratings[int(tmdb_id)]) for tmdb_id in tmdb_ids],
            dtype=np.float64,
        )
        target = (ratings >= LIKE_RATING_THRESHOLD).astype(np.int64)
        if eligibility_reason(target) is not None:
            continue
        indices = np.asarray(
            [catalogue_positions[int(tmdb_id)] for tmdb_id in tmdb_ids],
            dtype=np.int64,
        )
        eligible.append((user_id, indices, target))

    if not eligible:
        raise ValueError(
            "MovieLens has no catalogue-backed users eligible for nested content CV "
            f"(requires {MIN_RATINGS} ratings and {MIN_PER_CLASS} per class)"
        )
    if max_users is not None and len(eligible) > max_users:
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(len(eligible), size=max_users, replace=False))
        eligible = [eligible[int(index)] for index in selected]

    all_scores: list[NDArray[np.float64]] = []
    all_targets: list[NDArray[np.int64]] = []
    rating_count = 0
    for user_id, indices, target in eligible:
        matrix = catalogue.feature_matrix[indices]
        user_seed = (seed + user_id) % (2**32 - 1)
        nested = nested_oof_probabilities(
            matrix,
            target,
            c_grid=c_grid,
            seed=user_seed,
        )
        all_scores.append(nested.probabilities)
        all_targets.append(target)
        rating_count += int(target.size)

    scores = np.concatenate(all_scores)
    targets = np.concatenate(all_targets)
    isotonic = IsotonicRegression(increasing=True, out_of_bounds="clip")
    isotonic.fit(scores, targets)
    x_values = np.unique(np.concatenate(([0.0], scores, [1.0])))
    y_values = np.asarray(isotonic.predict(x_values), dtype=np.float64)
    curve = ReliabilityCurve.from_pairs(
        [(float(x), float(y)) for x, y in zip(x_values, y_values, strict=True)]
    )
    return ReliabilityCurveBuild(
        curve=curve,
        user_count=len(eligible),
        rating_count=rating_count,
    )
