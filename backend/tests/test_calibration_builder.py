from __future__ import annotations

import numpy as np
import pytest

from letty.catalogue.models import CatalogueConfig, CatalogueSnapshot
from letty.cf.models import MovieLensDataset
from letty.features import FilmFeatureVectorizer
from letty.features.film import FilmFeatures
from letty.modeling.calibration_builder import build_reliability_curve_from_movielens


def _catalogue(count: int) -> CatalogueSnapshot:
    films = tuple(
        FilmFeatures(
            tmdb_id=2000 + index,
            title=f"Film {index}",
            genres=("liked",) if index >= count // 2 else ("not-liked",),
            keywords=(f"keyword-{index}",),
        )
        for index in range(count)
    )
    vectorizer = FilmFeatureVectorizer(min_df=1)
    matrix = vectorizer.fit_transform(list(films))
    return CatalogueSnapshot(
        films=films,
        vectorizer=vectorizer,
        feature_matrix=matrix,
        edges=(),
        config=CatalogueConfig(edge_source_ids=()),
    )


def test_builds_monotonic_reliability_curve_from_nested_user_oof_scores() -> None:
    catalogue = _catalogue(30)
    dataset = MovieLensDataset(
        user_ids=np.ones(30, dtype=np.int64),
        movie_ids=np.arange(1, 31, dtype=np.int64),
        ratings=np.asarray([2.0] * 15 + [4.0] * 15),
        links={index: 1999 + index for index in range(1, 31)},
    )

    result = build_reliability_curve_from_movielens(
        dataset,
        catalogue,
        max_users=10,
        c_grid=(0.1,),
    )

    assert result.user_count == 1
    assert result.rating_count == 30
    assert result.curve.x[0] == 0.0
    assert result.curve.x[-1] == 1.0
    assert all(
        later >= earlier
        for earlier, later in zip(result.curve.y, result.curve.y[1:], strict=False)
    )


def test_reliability_curve_build_requires_an_eligible_movie_lens_user() -> None:
    dataset = MovieLensDataset(
        user_ids=np.ones(10, dtype=np.int64),
        movie_ids=np.arange(1, 11, dtype=np.int64),
        ratings=np.asarray([4.0] * 10),
        links={index: 1999 + index for index in range(1, 11)},
    )

    with pytest.raises(ValueError, match="no catalogue-backed users eligible"):
        build_reliability_curve_from_movielens(dataset, _catalogue(10))
