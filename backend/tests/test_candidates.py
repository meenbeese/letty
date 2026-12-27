from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from letty.artifacts import FileSystemArtifactStore
from letty.candidates import (
    CandidatePool,
    CandidatePoolConfig,
    CfEvidence,
    generate_candidate_pool,
)
from letty.catalogue import (
    CatalogueConfig,
    LoadedCatalogue,
    build_catalogue_artifact,
    load_catalogue_artifact,
)
from letty.tmdb import TmdbMovieDetails

CREATED = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
LOAD_NOW = CREATED + timedelta(days=1)


@dataclass
class UserFilmStub:
    tmdb_id: int | None
    rating: float | None = None
    watched: bool = False
    seen: bool = False
    watchlist: bool = False


def _details(tmdb_id: int, title: str, vote_count: int) -> TmdbMovieDetails:
    return TmdbMovieDetails(
        tmdb_id=tmdb_id,
        title=title,
        original_title=title,
        year=2000 + tmdb_id,
        genres=("Drama", "Sci-Fi") if tmdb_id % 2 else ("Comedy",),
        keywords=("theme", f"keyword-{tmdb_id}"),
        director=f"Director {tmdb_id}",
        top_cast=(f"Actor {tmdb_id}",),
        runtime=100 + tmdb_id,
        original_language="en" if tmdb_id % 2 else "fr",
        certification="PG-13" if tmdb_id % 3 else None,
        vote_average=5.0 + tmdb_id / 10,
        vote_count=vote_count,
    )


def _films() -> list[TmdbMovieDetails]:
    return [
        _details(1, "Alpha", 500),
        _details(2, "Beta", 100),
        _details(3, "Gamma", 40),
        _details(4, "Delta", 50),
        _details(5, "Seen", 500),
        _details(6, "Watchlist", 500),
        _details(7, "Low", 20),
        _details(8, "Epsilon", 100),
        _details(9, "Zeta", 50),
    ]


class FakeCatalogueClient:
    def __init__(
        self,
        films: list[TmdbMovieDetails],
        similar: dict[int, list[int]],
        recommendations: dict[int, list[int]],
    ) -> None:
        self.films = films
        self.similar = similar
        self.recommendations = recommendations

    def discover_movie_ids(self, vote_floor: int, *, max_pages: int | None = None) -> list[int]:
        return [film.tmdb_id for film in self.films]

    def movie_details(self, tmdb_id: int) -> TmdbMovieDetails:
        for film in self.films:
            if film.tmdb_id == tmdb_id:
                return film
        raise AssertionError(f"unexpected details request: {tmdb_id}")

    def similar_movie_ids(self, tmdb_id: int) -> list[int]:
        return list(self.similar.get(tmdb_id, []))

    def recommendation_movie_ids(self, tmdb_id: int) -> list[int]:
        return list(self.recommendations.get(tmdb_id, []))


@pytest.fixture
def catalogue(tmp_path: Path) -> LoadedCatalogue:
    client = FakeCatalogueClient(
        _films(),
        similar={
            1: [2, 3, 5, 99],
            2: [3],
            4: [7],
            5: [8],
            6: [8],
            8: [9],
        },
        recommendations={
            1: [3, 6],
            4: [9],
        },
    )
    store = FileSystemArtifactStore(tmp_path / "artifacts")
    build_catalogue_artifact(
        store,
        client,
        config=CatalogueConfig(vote_floor=10, min_df=1),
        version="cat-v1",
        created_at=CREATED,
    )
    return load_catalogue_artifact(store, version="cat-v1", now=LOAD_NOW)


def _user_films() -> list[UserFilmStub]:
    return [
        # Liked seed films: excluded as candidates, expanded as neighbour seeds.
        UserFilmStub(tmdb_id=1, rating=4.5, watched=True, seen=True),
        UserFilmStub(tmdb_id=4, rating=4.0, watched=True, seen=True),
        # Rated below 4.0: excluded, not a neighbour seed.
        UserFilmStub(tmdb_id=2, rating=3.5, watched=True, seen=True),
        # Watched-only: excluded, not a seed.
        UserFilmStub(tmdb_id=5, watched=True, seen=True),
        # Watchlist-only: still eligible as a recommendation, but never a positive signal or seed.
        UserFilmStub(tmdb_id=6, watchlist=True),
        # Unmatched row cannot match or seed a TMDB ID.
        UserFilmStub(tmdb_id=None, rating=5.0, watchlist=True),
    ]


def test_candidate_pool_applies_exclusions_vote_floor_and_neighbour_sources(
    catalogue: LoadedCatalogue,
) -> None:
    pool = generate_candidate_pool(catalogue, _user_films())

    assert pool.catalogue_version == "cat-v1"
    assert pool.seed_tmdb_ids == (1, 4)
    assert pool.excluded_tmdb_ids == frozenset({1, 2, 4, 5})
    assert pool.min_vote_count == 50
    assert pool.neighbour_min_rating == 4.0
    assert len(pool) == len(pool.candidates)
    assert pool.tmdb_ids == (3, 6, 7, 8, 9, 99)

    gamma = pool.candidate_for(3)
    assert gamma is not None
    # Only the liked seed 1 qualifies (both edge kinds); film 2 is rated below 4.0.
    assert [(edge.source_tmdb_id, edge.kind) for edge in gamma.neighbour_edges] == [
        (1, "recommendation"),
        (1, "similar"),
    ]
    assert gamma.sources == ("similar", "recommendation")
    assert gamma.base_pool is False
    assert gamma.in_catalogue is True
    assert gamma.has_features is True
    assert gamma.catalogue_index == 2

    low = pool.candidate_for(7)
    assert low is not None
    assert low.sources == ("similar",)
    assert low.base_pool is False
    assert low.in_catalogue is True

    epsilon = pool.candidate_for(8)
    assert epsilon is not None
    # Edges from watched-only (5) and watchlist-only (6) films are never expanded.
    assert epsilon.neighbour_edges == ()
    assert epsilon.sources == ("catalogue",)
    assert epsilon.base_pool is True

    watchlist = pool.candidate_for(6)
    assert watchlist is not None
    assert watchlist.base_pool is True
    assert watchlist.sources == ("catalogue", "recommendation")

    zeta = pool.candidate_for(9)
    assert zeta is not None
    assert zeta.sources == ("catalogue", "recommendation")
    assert zeta.base_pool is True
    assert [(edge.source_tmdb_id, edge.kind) for edge in zeta.neighbour_edges] == [
        (4, "recommendation")
    ]

    external = pool.candidate_for(99)
    assert external is not None
    # Neighbour targets outside the catalogue remain candidates but have no features yet.
    assert external.film is None
    assert external.catalogue_index is None
    assert external.has_features is False
    assert external.in_catalogue is False
    assert external.sources == ("similar",)
    assert [(edge.source_tmdb_id, edge.kind) for edge in external.neighbour_edges] == [
        (1, "similar")
    ]

    assert pool.candidate_for(1) is None
    assert pool.candidate_for(2) is None
    assert pool.candidate_for(5) is None
    assert [candidate.tmdb_id for candidate in pool.scorable_candidates] == [3, 6, 7, 8, 9]


def test_candidate_pool_config_changes_floor_and_seed_threshold(
    catalogue: LoadedCatalogue,
) -> None:
    pool: CandidatePool = generate_candidate_pool(
        catalogue,
        _user_films(),
        config=CandidatePoolConfig(min_vote_count=40, neighbour_min_rating=4.5),
    )
    assert pool.seed_tmdb_ids == (1,)
    assert pool.min_vote_count == 40
    assert pool.neighbour_min_rating == 4.5

    gamma = pool.candidate_for(3)  # 40 votes now meets the floor
    assert gamma is not None
    assert gamma.base_pool is True
    assert gamma.sources == ("catalogue", "similar", "recommendation")

    # Its only edge comes from 4.0-rated film 4, which is below the 4.5 seed threshold.
    assert pool.candidate_for(7) is None

    delta_edge_target = pool.candidate_for(9)
    assert delta_edge_target is not None
    assert delta_edge_target.base_pool is True
    assert delta_edge_target.sources == ("catalogue",)


def test_candidate_pool_cf_hook_respects_seed_threshold_ranking_and_exclusions(
    catalogue: LoadedCatalogue,
) -> None:
    pool = generate_candidate_pool(
        catalogue,
        _user_films(),
        cf_top_items={
            1: [99, 106, 99, 5, 1],
            2: [200],  # rated 3.5, not a >=4 seed
            4: [8, 107, 6],
            999: [201],  # not one of the user's films
        },
    )

    assert pool.tmdb_ids == (3, 6, 7, 8, 9, 99, 106, 107)

    external = pool.candidate_for(99)
    assert external is not None
    assert external.sources == ("similar", "cf")
    assert external.cf_evidence == (CfEvidence(source_tmdb_id=1, rank=1),)

    cf_only = pool.candidate_for(106)
    assert cf_only is not None
    assert cf_only.film is None
    assert cf_only.has_features is False
    assert cf_only.sources == ("cf",)
    # Duplicate CF entries keep the best (lowest) rank.
    assert cf_only.cf_evidence == (CfEvidence(source_tmdb_id=1, rank=2),)

    epsilon = pool.candidate_for(8)
    assert epsilon is not None
    assert epsilon.sources == ("catalogue", "cf")
    assert epsilon.has_features is True
    assert epsilon.cf_evidence == (CfEvidence(source_tmdb_id=4, rank=1),)

    cf_external = pool.candidate_for(107)
    assert cf_external is not None
    assert cf_external.sources == ("cf",)
    assert cf_external.cf_evidence == (CfEvidence(source_tmdb_id=4, rank=2),)

    assert pool.candidate_for(200) is None
    assert pool.candidate_for(201) is None
    watchlist = pool.candidate_for(6)
    assert watchlist is not None
    assert watchlist.cf_evidence == (CfEvidence(source_tmdb_id=4, rank=3),)


def test_candidate_pool_optional_filters(catalogue: LoadedCatalogue) -> None:
    pool = generate_candidate_pool(
        catalogue,
        _user_films(),
        config=CandidatePoolConfig(
            genres=("Drama",),
            languages=("en",),
            year_min=2003,
            year_max=2008,
            runtime_min=103,
            runtime_max=108,
        ),
    )

    assert pool.tmdb_ids == (3, 7)
    assert pool.candidate_for(99) is None
    assert pool.candidate_for(3) is not None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"year_min": 1800},
        {"year_max": 2200},
        {"runtime_min": 0},
        {"runtime_max": 601},
        {"year_min": 2010, "year_max": 2000},
        {"runtime_min": 120, "runtime_max": 100},
    ],
)
def test_candidate_pool_filter_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        CandidatePoolConfig(**kwargs)  # type: ignore[arg-type]


def test_candidate_pool_can_be_empty(catalogue: LoadedCatalogue) -> None:
    all_ids = [film.tmdb_id for film in catalogue.films]
    user_films = [UserFilmStub(tmdb_id=tmdb_id, watched=True, seen=True) for tmdb_id in all_ids]
    pool = generate_candidate_pool(catalogue, user_films)
    assert pool.candidates == ()
    assert pool.tmdb_ids == ()
    assert pool.scorable_candidates == ()
    assert len(pool) == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_vote_count": -1},
        {"min_vote_count": True},
        {"min_vote_count": 1.5},
        {"neighbour_min_rating": 0.0},
        {"neighbour_min_rating": -1.0},
        {"neighbour_min_rating": 5.5},
        {"neighbour_min_rating": True},
        {"neighbour_min_rating": float("nan")},
        {"neighbour_min_rating": float("inf")},
    ],
)
def test_candidate_pool_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        CandidatePoolConfig(**kwargs)  # type: ignore[arg-type]
