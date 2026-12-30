from __future__ import annotations

import numpy as np
import pytest

from letty.features import FilmFeatures, FilmFeatureVectorizer, runtime_bucket
from letty.features.film import decade_bucket


def _film(tmdb_id: int, title: str, year: int | None, **overrides: object) -> FilmFeatures:
    defaults: dict[str, object] = {
        "tmdb_id": tmdb_id,
        "title": title,
        "year": year,
        "genres": (),
        "keywords": (),
        "director": "Christopher Nolan",
        "top_cast": (),
        "collection": None,
        "runtime": 120,
        "original_language": "en",
        "certification": "PG-13",
        "vote_average": 8.0,
        "vote_count": 1000,
    }
    defaults.update(overrides)
    return FilmFeatures(**defaults)  # type: ignore[arg-type]


def _catalog() -> list[FilmFeatures]:
    return [
        _film(
            1,
            "Inception",
            2010,
            genres=("Sci-Fi", "Thriller"),
            keywords=("Dream", "Heist"),
            top_cast=("Leonardo DiCaprio", "Joseph Gordon-Levitt"),
            runtime=148,
            vote_average=8.4,
            vote_count=35_000,
        ),
        _film(
            2,
            "Interstellar",
            2014,
            genres=("Sci-Fi", "Drama"),
            keywords=("Space",),
            top_cast=("Matthew McConaughey",),
            runtime=169,
            vote_average=8.4,
            vote_count=30_000,
        ),
        _film(
            3,
            "The Dark Knight",
            2008,
            genres=("Action", "Crime", "Drama"),
            top_cast=("Christian Bale",),
            runtime=152,
            vote_average=8.5,
            vote_count=32_000,
        ),
        _film(
            4,
            "Memento",
            2000,
            genres=("Mystery", "Thriller"),
            top_cast=("Guy Pearce",),
            runtime=113,
            vote_average=8.2,
            vote_count=12_000,
        ),
        _film(
            5,
            "Dunkirk",
            2017,
            genres=("Action", "Drama"),
            runtime=106,
            vote_average=7.3,
            vote_count=15_000,
        ),
    ]


def test_runtime_and_decade_buckets() -> None:
    assert runtime_bucket(None) == "unknown"
    assert runtime_bucket(79) == "under_80"
    assert runtime_bucket(80) == "80_99"
    assert runtime_bucket(99) == "80_99"
    assert runtime_bucket(100) == "100_119"
    assert runtime_bucket(120) == "120_139"
    assert runtime_bucket(140) == "140_plus"
    assert decade_bucket(None) == "unknown"
    assert decade_bucket(1999) == "1990s"
    assert decade_bucket(2010) == "2010s"


def test_frequency_floor_drops_rare_tokens_and_keeps_frequent_ones() -> None:
    films = _catalog()
    vectorizer = FilmFeatureVectorizer(min_df=2)
    matrix = vectorizer.fit_transform(films)
    names = set(vectorizer.feature_names)

    # Genres appearing at least twice survive; one-off Mystery does not.
    assert {"genre:Drama", "genre:Sci-Fi", "genre:Action"} <= names
    assert "genre:Mystery" not in names
    # Keywords and top-cast names are all one-offs at floor 2.
    assert not any(name.startswith(("keyword:", "cast:")) for name in names)
    # Director appears in all five films.
    assert "director:Christopher Nolan" in names
    # Decade / runtime buckets are themselves frequency-floored.
    assert {"decade:2010s", "decade:2000s", "runtime:140_plus", "runtime:100_119"} <= names
    assert "decade:2020s" not in names
    assert matrix.shape == (5, len(names))
    # Categorical values are binary; numeric columns are the last two.
    categorical = matrix[:, : vectorizer.n_features - 2].toarray()
    assert set(np.unique(categorical)) <= {0.0, 1.0}
    # Rows have no duplicate column entries after sum_duplicates().
    for i in range(5):
        start, end = matrix.indptr[i], matrix.indptr[i + 1]
        assert len(set(matrix.indices[start:end])) == end - start


def test_per_group_floor_keeps_cast_and_keywords() -> None:
    vectorizer = FilmFeatureVectorizer(
        min_df=2, min_df_by_group={"cast": 1, "keyword": 1, "runtime": 1}
    )
    names = set(vectorizer.fit(_catalog()).feature_names)
    assert "cast:Leonardo DiCaprio" in names
    assert "keyword:dream" in names  # keywords are casefolded
    assert "runtime:140_plus" in names
    assert "runtime:100_119" in names


def test_numeric_features_are_standardized_and_missing_values_imputed_to_zero() -> None:
    films = _catalog() + [
        _film(6, "Unknown Stats", 2022, vote_average=None, vote_count=None, genres=("Drama",))
    ]
    vectorizer = FilmFeatureVectorizer(min_df=2)
    matrix = vectorizer.fit_transform(films).toarray()
    names = vectorizer.feature_names
    avg_idx = names.index("numeric:vote_average")
    votes_idx = names.index("numeric:log_vote_count")

    known = [f.vote_average for f in films[:-1]]
    assert known == [8.4, 8.4, 8.5, 8.2, 7.3]
    assert matrix[-1, avg_idx] == 0.0
    assert matrix[-1, votes_idx] == 0.0
    # Standardization is over non-missing values.
    expected_z = (8.5 - np.mean(known)) / np.std(known)
    assert matrix[2, avg_idx] == pytest.approx(expected_z)
    assert np.mean(matrix[:-1, avg_idx]) == pytest.approx(0.0, abs=1e-12)
    assert np.std(matrix[:-1, avg_idx]) == pytest.approx(1.0)


def test_transform_ignores_unseen_tokens_and_tracks_shape() -> None:
    vectorizer = FilmFeatureVectorizer(min_df=2)
    vectorizer.fit(_catalog())
    before = vectorizer.n_features
    unseen = _film(
        99,
        "Unseen",
        2024,
        genres=("Drama", "Western"),
        director="Someone New",
        top_cast=("Nobody",),
        runtime=95,
        original_language="fr",
        certification="R",
        vote_average=8.4,
        vote_count=30_000,
    )
    transformed = vectorizer.transform([unseen])
    assert vectorizer.n_features == before
    assert transformed.shape == (1, before)
    names = vectorizer.feature_names
    row = transformed.toarray().reshape(-1)
    assert row[names.index("genre:Drama")] == 1.0
    assert "genre:Western" not in names
    assert "director:Someone New" not in names
    # Unseen bucket vocabulary values are simply absent.
    assert "runtime:80_99" not in names
    # Numeric features still use the fitted statistics.
    assert row[names.index("numeric:vote_average")] == pytest.approx(
        (8.4 - np.mean([8.4, 8.4, 8.5, 8.2, 7.3])) / np.std([8.4, 8.4, 8.5, 8.2, 7.3])
    )


def test_version_is_deterministic_and_sensitive_to_configuration() -> None:
    a = FilmFeatureVectorizer(min_df=2).fit(_catalog())
    b = FilmFeatureVectorizer(min_df=2).fit(_catalog())
    c = FilmFeatureVectorizer(min_df=1).fit(_catalog())
    assert a.version == b.version
    assert a.version.startswith("film-features-v1:")
    assert a.version != c.version
    assert a.feature_names == b.feature_names


def test_vectorizer_validation_and_unfitted_errors() -> None:
    with pytest.raises(ValueError):
        FilmFeatureVectorizer(min_df=-1)
    with pytest.raises(ValueError):
        FilmFeatureVectorizer(min_df_by_group={"bogus": 1})
    unfitted = FilmFeatureVectorizer()
    with pytest.raises(RuntimeError):
        unfitted.transform(_catalog())
    with pytest.raises(ValueError):
        FilmFeatureVectorizer().fit([])


def test_film_features_to_dict_round_trips_without_neighbour_fields() -> None:
    film = _film(
        1,
        "Inception",
        2010,
        genres=("Sci-Fi", "Thriller"),
        keywords=("Dream",),
        top_cast=("Leonardo DiCaprio",),
        collection="Inception Collection",
    )
    payload = film.to_dict()
    assert "similar_movie_ids" not in payload
    assert "recommendation_movie_ids" not in payload
    assert FilmFeatures.from_dict(payload) == film
    assert set(payload) == {
        "tmdb_id",
        "title",
        "year",
        "genres",
        "keywords",
        "director",
        "top_cast",
        "collection",
        "runtime",
        "original_language",
        "certification",
        "vote_average",
        "vote_count",
        "poster_path",
        "overview",
    }


def test_vectorizer_state_round_trips_and_rejects_tampering() -> None:
    vectorizer = FilmFeatureVectorizer(min_df=2, min_df_by_group={"cast": 1, "keyword": 1})
    original_matrix = vectorizer.fit_transform(_catalog())
    state = vectorizer.to_state()

    restored = FilmFeatureVectorizer.from_state(state)
    assert restored.version == vectorizer.version
    assert restored.feature_names == vectorizer.feature_names
    assert restored.n_features == vectorizer.n_features
    assert restored.min_df == 2
    assert restored.min_df_by_group == {"cast": 1, "keyword": 1}
    assert np.allclose(restored.transform(_catalog()).toarray(), original_matrix.toarray())
    assert np.array_equal(restored.transform(_catalog()).toarray(), original_matrix.toarray())

    with pytest.raises(ValueError, match="schema"):
        FilmFeatureVectorizer.from_state({**state, "schema": "other"})
    with pytest.raises(ValueError, match="version"):
        FilmFeatureVectorizer.from_state({**state, "version": state["version"] + "x"})

    numeric = dict(state["numeric"])
    numeric["vote_average"] = {**numeric["vote_average"], "mean": 0.0}
    with pytest.raises(ValueError, match="version"):
        FilmFeatureVectorizer.from_state({**state, "numeric": numeric})

    with pytest.raises(ValueError, match="feature_names"):
        FilmFeatureVectorizer.from_state({**state, "feature_names": []})
    with pytest.raises(ValueError, match="unique"):
        FilmFeatureVectorizer.from_state(
            {**state, "feature_names": [*state["feature_names"][:-1], state["feature_names"][-2]]}
        )
    with pytest.raises(ValueError, match="numeric"):
        FilmFeatureVectorizer.from_state(
            {
                **state,
                "numeric": {
                    **state["numeric"],
                    "vote_average": {**state["numeric"]["vote_average"], "std": 0},
                },
            }
        )


def test_film_features_from_dict_limits_cast_and_normalises_fields() -> None:
    film = FilmFeatures.from_dict(
        {
            "tmdb_id": 5,
            "title": "Dunkirk",
            "year": 2017,
            "genres": ["Action", " Drama ", ""],
            "top_cast": ["A", "B", "C", "D", "E", "F"],
            "original_language": "EN",
            "certification": "pg-13",
            "runtime": 106,
        }
    )
    assert film.genres == ("Action", "Drama")
    assert film.top_cast == ("A", "B", "C", "D", "E")
    assert film.original_language == "en"
    assert film.certification == "PG-13"
    assert film.vote_average is None
