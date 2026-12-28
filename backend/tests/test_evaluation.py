from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import numpy as np
import pytest

from letty.artifacts import ArtifactFile, ArtifactManifest
from letty.catalogue import CatalogueConfig, CatalogueSnapshot
from letty.cf.models import LoadedSvdppItemFactors, MovieLensDataset, SvdppConfig
from letty.evaluation import (
    EvaluationConfig,
    brier_score,
    evaluate_aggregate_ece_gate,
    expected_calibration_error,
    ndcg_at_k,
    recall_at_k,
    run_offline_benchmark,
    split_user_holdout,
)
from letty.features import FilmFeatures, FilmFeatureVectorizer
from letty.modeling.calibration import ReliabilityCurve


def test_ranking_metrics() -> None:
    relevant = {1, 3}
    ranked = [1, 2, 3, 4]
    expected_dcg = 1.0 + 1.0 / math.log2(4)
    expected_idcg = 1.0 + 1.0 / math.log2(3)
    assert ndcg_at_k(ranked, relevant, k=4) == pytest.approx(expected_dcg / expected_idcg)
    assert ndcg_at_k(ranked, relevant, k=10) == pytest.approx(expected_dcg / expected_idcg)
    assert ndcg_at_k([2, 4], relevant, k=10) == 0.0
    assert ndcg_at_k(ranked, set(), k=10) == 0.0
    assert recall_at_k(ranked, relevant, k=2) == pytest.approx(0.5)
    assert recall_at_k(ranked, relevant, k=20) == pytest.approx(1.0)
    assert recall_at_k(ranked, set(), k=20) == 0.0

    with pytest.raises(ValueError, match="k must be"):
        ndcg_at_k(ranked, relevant, k=0)
    with pytest.raises(ValueError, match="k must be"):
        recall_at_k(ranked, relevant, k=-1)


def test_probability_metrics() -> None:
    assert brier_score([0.8, 0.2], [1, 0]) == pytest.approx(0.04)
    assert brier_score([0.5, 0.5], [0, 1]) == pytest.approx(0.25)
    assert expected_calibration_error([0.5, 0.5], [0, 1], n_bins=10) == pytest.approx(0.0)
    # One bin at 0.9 with 2/2 positives is under-confident by 0.1.
    assert expected_calibration_error([0.9, 0.9], [1, 1], n_bins=10) == pytest.approx(0.1)
    assert expected_calibration_error([1.0], [0], n_bins=10) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="between 0 and 1"):
        brier_score([1.5], [1])
    with pytest.raises(ValueError, match="binary"):
        brier_score([0.5], [2])
    with pytest.raises(ValueError, match="same length"):
        brier_score([0.5, 0.4], [1])
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([0.5], [1], n_bins=0)


def test_split_user_holdout_is_deterministic_and_stratified() -> None:
    tmdb_ids = np.arange(100, 130, dtype=np.int64)
    ratings = np.asarray([4.0] * 15 + [2.0] * 15, dtype=np.float64)
    first = split_user_holdout(tmdb_ids, ratings, holdout_fraction=0.2, seed=7)
    second = split_user_holdout(tmdb_ids, ratings, holdout_fraction=0.2, seed=7)
    different = split_user_holdout(tmdb_ids, ratings, holdout_fraction=0.2, seed=8)
    assert first == second
    assert first != different
    assert len(first.test_indices) == 6
    assert len(first.train_indices) == 24
    assert set(first.train_indices).isdisjoint(first.test_indices)
    test_ratings = ratings[list(first.test_indices)]
    assert int(np.sum(test_ratings >= 3.5)) == 3
    assert int(np.sum(test_ratings < 3.5)) == 3


def _benchmark_fixture() -> tuple[
    MovieLensDataset,
    CatalogueSnapshot,
    LoadedSvdppItemFactors,
]:
    films = tuple(
        FilmFeatures(
            tmdb_id=1000 + index,
            title=f"Film {index}",
            genres=("Signal",) if index < 15 else ("Other",),
            keywords=("good",) if index < 15 else ("bad",),
            vote_average=8.0 if index < 15 else 5.0,
            vote_count=1000 + index,
        )
        for index in range(30)
    )
    vectorizer = FilmFeatureVectorizer(min_df=1)
    matrix = vectorizer.fit_transform(list(films))
    catalogue = CatalogueSnapshot(
        films=films,
        vectorizer=vectorizer,
        feature_matrix=matrix,
        edges=(),
        config=CatalogueConfig(min_df=1, edge_source_ids=()),
    )

    user_ids: list[int] = []
    movie_ids: list[int] = []
    ratings: list[float] = []
    for user_id in (1, 2):
        for index in range(30):
            user_ids.append(user_id)
            movie_ids.append(index + 1)
            if index < 15:
                ratings.append(4.0 if index % 2 == 0 else 5.0)
            else:
                ratings.append(1.5 if index % 2 == 0 else 2.5)
    dataset = MovieLensDataset(
        user_ids=np.asarray(user_ids, dtype=np.int64),
        movie_ids=np.asarray(movie_ids, dtype=np.int64),
        ratings=np.asarray(ratings, dtype=np.float64),
        links={index + 1: 1000 + index for index in range(30)},
    )

    tmdb_ids = np.asarray([1000 + index for index in range(30)], dtype=np.int64)
    item_factors = np.zeros((30, 2), dtype=np.float64)
    item_factors[:15, 0] = 1.0
    item_factors[15:, 0] = -1.0
    item_factors[:, 1] = np.linspace(-0.2, 0.2, 30)
    manifest = ArtifactManifest(
        kind="movielens_svdpp_item_factors",
        version="test-svdpp-v1",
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
    svdpp = LoadedSvdppItemFactors(
        manifest=manifest,
        tmdb_ids=tmdb_ids,
        global_mean=3.0,
        item_bias=np.zeros(30, dtype=np.float64),
        item_factors=item_factors,
        implicit_factors=np.zeros_like(item_factors),
        config=SvdppConfig(factors=2, epochs=1),
        rating_count=60,
        user_count=2,
        training_rmse=0.5,
    )
    return dataset, catalogue, svdpp


def test_offline_benchmark_reports_all_models_and_metrics() -> None:
    dataset, catalogue, svdpp = _benchmark_fixture()
    config = EvaluationConfig(max_users=2, c_grid=(1.0,), seed=42)
    result = run_offline_benchmark(
        dataset,
        catalogue,
        svdpp_item_factors=svdpp,
        reliability_curve=ReliabilityCurve.identity(),
        config=config,
    )

    assert set(result.metrics) == {
        "popularity",
        "content_only",
        "cf_only",
        "hybrid",
    }
    assert result.user_count == 2
    assert result.rating_count == 12
    assert result["cf-only"].model == "cf_only"
    for metrics in result.metrics.values():
        assert metrics.evaluated_users == 2
        assert metrics.scored_ratings == 12
        assert 0.0 <= metrics.ndcg_at_10 <= 1.0
        assert 0.0 <= metrics.recall_at_20 <= 1.0
        assert 0.0 <= metrics.brier <= 1.0
        assert 0.0 <= metrics.ece <= 1.0
        assert math.isfinite(metrics.ndcg_at_10)
        assert math.isfinite(metrics.brier)
        assert math.isfinite(metrics.ece)

    # A perfectly separating synthetic signal should be learned by CF and hybrid.
    assert result["cf_only"].ndcg_at_10 >= result["popularity"].ndcg_at_10
    assert result["hybrid"].ndcg_at_10 >= result["popularity"].ndcg_at_10
    assert result["cf_only"].brier < result["popularity"].brier

    payload = result.to_dict()
    assert payload["artifact_versions"]["svdpp_item_factors"] == "test-svdpp-v1"
    assert payload["metrics"]["hybrid"]["ndcg_at_10"] == pytest.approx(
        result["hybrid"].ndcg_at_10
    )
    assert len(payload["per_user"]) == 2
    first_user = payload["per_user"][0]
    assert first_user["total_ratings"] == 30
    assert len(first_user["models"]["hybrid"]["probabilities"]) == 6
    assert len(first_user["models"]["hybrid"]["outcomes"]) == 6
    gate = evaluate_aggregate_ece_gate(payload, min_user_ratings=30)
    assert gate.actual == pytest.approx(result["hybrid"].ece)
    json.dumps(payload)


def test_offline_benchmark_supports_content_only_without_cf_artifact() -> None:
    dataset, catalogue, _ = _benchmark_fixture()
    result = run_offline_benchmark(
        dataset,
        catalogue,
        config=EvaluationConfig(max_users=1, c_grid=(1.0,), seed=42),
    )
    assert set(result.metrics) == {"popularity", "content_only"}
    assert result.user_count == 1


def test_offline_benchmark_rejects_no_eligible_users() -> None:
    _, catalogue, _ = _benchmark_fixture()
    dataset = MovieLensDataset(
        user_ids=np.ones(2, dtype=np.int64),
        movie_ids=np.asarray([1, 2], dtype=np.int64),
        ratings=np.asarray([4.0, 4.0], dtype=np.float64),
        links={1: 1000, 2: 1001},
    )
    with pytest.raises(ValueError, match="no eligible MovieLens users"):
        run_offline_benchmark(
            dataset,
            catalogue,
            config=EvaluationConfig(max_users=1, c_grid=(1.0,)),
        )
