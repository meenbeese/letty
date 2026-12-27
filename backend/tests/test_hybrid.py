from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest
from scipy import sparse

from letty.artifacts import ArtifactFile, ArtifactManifest
from letty.cf import (
    CF_MIN_MAPPED_RATINGS,
    count_mapped_ratings,
    fold_in_svdpp,
    nested_cf_probabilities,
)
from letty.cf.models import LoadedSvdppItemFactors, SvdppConfig
from letty.modeling.bootstrap import bootstrap_recommendation_intervals
from letty.modeling.calibration import ReliabilityCurve
from letty.modeling.hybrid import fit_hybrid_stacker


def _synthetic_artifact() -> LoadedSvdppItemFactors:
    tmdb_ids = np.asarray(list(range(1001, 1013)), dtype=np.int64)
    factor_count = 3
    item_factors = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, -1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 1.0],
            [0.5, -0.5, 0.5],
            [-0.5, -0.5, 1.0],
        ],
        dtype=np.float64,
    )
    manifest = ArtifactManifest(
        kind="movielens_svdpp_item_factors",
        version="test-v1",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        files=(
            ArtifactFile(
                path="items.json",
                sha256="0" * 64,
                size_bytes=2,
                media_type="application/json",
            ),
        ),
    )
    return LoadedSvdppItemFactors(
        manifest=manifest,
        tmdb_ids=tmdb_ids,
        global_mean=3.0,
        item_bias=np.zeros(tmdb_ids.size, dtype=np.float64),
        item_factors=item_factors,
        implicit_factors=np.zeros_like(item_factors),
        config=SvdppConfig(factors=factor_count, epochs=1),
        rating_count=100,
        user_count=10,
        training_rmse=0.5,
    )


def test_fold_in_requires_ten_mapped_ratings_and_rejects_absent_films() -> None:
    artifact = _synthetic_artifact()
    ids = list(range(1001, 1011))
    ratings = [1.0, 2.0, 3.0, 4.0, 5.0, 1.5, 2.5, 3.5, 4.5, 5.0]

    assert fold_in_svdpp(artifact, ids[: CF_MIN_MAPPED_RATINGS - 1], ratings[:9]) is None
    fit = fold_in_svdpp(artifact, ids, ratings)
    assert fit is not None
    assert fit.mapped_count == 10
    assert fit.user_factors.shape == (3,)
    assert np.isfinite(fit.predict_rating([1001, 1002])[0])
    assert np.isnan(fit.predict_rating([9999])[0])


def test_fold_in_counts_only_artifact_mapped_ratings() -> None:
    artifact = _synthetic_artifact()
    ids = list(range(1001, 1010)) + [9999]
    ratings = [3.0] * 10

    assert count_mapped_ratings(artifact, ids, ratings) == 9
    assert fold_in_svdpp(artifact, ids, ratings) is None
    assert count_mapped_ratings(
        artifact,
        ids + [1010],
        ratings + [4.0],
    ) == 10


def test_fold_in_ridge_validation() -> None:
    artifact = _synthetic_artifact()
    with pytest.raises(ValueError, match="same length"):
        fold_in_svdpp(artifact, [1001], [])
    with pytest.raises(ValueError, match="ridge_strength"):
        fold_in_svdpp(
            artifact,
            list(range(1001, 1011)),
            [3.0] * 10,
            ridge_strength=-1.0,
        )


def test_nested_cf_probabilities_are_outer_fold_only() -> None:
    artifact = _synthetic_artifact()
    ids = list(range(1001, 1013)) * 3
    ratings = ([1.0, 2.0, 2.5, 4.0, 5.0, 4.5, 1.5, 2.0, 3.5, 4.5, 5.0, 3.0] * 3)
    y = [1 if rating >= 3.5 else 0 for rating in ratings]

    probabilities = nested_cf_probabilities(
        artifact,
        ids,
        ratings,
        y,
        outer_splits=5,
        seed=42,
    )
    assert probabilities.shape == (36,)
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))


def test_hybrid_stacker_nested_cv_and_shrinkage() -> None:
    rng = np.random.default_rng(7)
    y = np.asarray([0] * 15 + [1] * 15, dtype=np.int64)
    content = rng.uniform(0.0, 1.0, size=30)
    cf = 0.2 + 0.6 * content

    fit = fit_hybrid_stacker(
        content,
        y,
        cf_scores=cf,
        shrink_strength=20.0,
        seed=42,
    )
    assert fit.model is not None
    assert fit.selected_c is not None
    assert len(fit.outer_selected_cs) == 5
    assert fit.oof_probabilities is not None
    assert np.isfinite(fit.oof_probabilities).all()
    assert fit.n_ratings == 30
    assert fit.user_weight == pytest.approx(30 / 50)

    predictions = fit.predict(content[:5], cf[:5])
    assert predictions.shape == (5,)
    assert np.all((predictions >= 0.0) & (predictions <= 1.0))


def test_hybrid_content_only_without_cf() -> None:
    y = np.asarray([0] * 10 + [1] * 10, dtype=np.int64)
    content = np.linspace(0.0, 1.0, 20)
    fit = fit_hybrid_stacker(content, y)
    assert fit.model is None
    assert fit.predict(content) is not None
    assert np.array_equal(fit.predict(content), content)


def test_bootstrap_recommendation_intervals_are_bounded_and_deterministic() -> None:
    rng = np.random.default_rng(11)
    target = np.asarray([0] * 10 + [1] * 10, dtype=np.int64)
    training = sparse.csr_matrix(rng.uniform(0.0, 1.0, size=(20, 8)))
    candidates = sparse.csr_matrix(rng.uniform(0.0, 1.0, size=(4, 8)))

    first = bootstrap_recommendation_intervals(
        training,
        target,
        candidates,
        reliability_curve=ReliabilityCurve.identity(),
        seed=42,
        resamples=20,
    )
    second = bootstrap_recommendation_intervals(
        training,
        target,
        candidates,
        reliability_curve=ReliabilityCurve.identity(),
        seed=42,
        resamples=20,
    )

    low, high = first
    assert np.array_equal(low, second[0])
    assert np.array_equal(high, second[1])
    assert low.shape == (4,)
    assert high.shape == (4,)
    assert np.all((low >= 0.0) & (low <= high) & (high <= 1.0))


def test_bootstrap_resamples_validation() -> None:
    training = sparse.csr_matrix(np.eye(20))
    target = np.asarray([0] * 10 + [1] * 10, dtype=np.int64)
    candidates = sparse.csr_matrix(np.eye(20)[:3])
    with pytest.raises(ValueError, match="resamples"):
        bootstrap_recommendation_intervals(
            training,
            target,
            candidates,
            reliability_curve=ReliabilityCurve.identity(),
            resamples=0,
        )
