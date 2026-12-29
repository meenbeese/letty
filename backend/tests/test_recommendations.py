from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from letty.artifacts import FileSystemArtifactStore
from letty.catalogue import (
    CatalogueConfig,
    LoadedCatalogue,
    build_catalogue_artifact,
    load_catalogue_artifact,
)
from letty.db import build_engine, build_session_factory
from letty.modeling.calibration import ReliabilityCurve
from letty.modeling.content import IneligibleUserError
from letty.models import Base, Recommendation, RecommendationRun, SessionRecord, UserFilm
from letty.normalize import normalize_title
from letty.recommendations import (
    DEFAULT_TOP_N,
    DISPLAY_PERCENT_CAP,
    DiversityConfig,
    build_and_persist_content_recommendations,
    build_content_recommendations,
)
from letty.tmdb import TmdbMovieDetails

CREATED = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
LOAD_NOW = CREATED + timedelta(days=1)


def _details(
    tmdb_id: int,
    title: str,
    *,
    genres: tuple[str, ...],
    director: str,
    keywords: tuple[str, ...],
    year: int = 2010,
    collection: str | None = None,
    vote_average: float = 7.0,
    vote_count: int = 1000,
) -> TmdbMovieDetails:
    return TmdbMovieDetails(
        tmdb_id=tmdb_id,
        title=title,
        original_title=title,
        year=year,
        genres=genres,
        keywords=keywords,
        director=director,
        top_cast=(f"Actor {tmdb_id}",),
        collection=collection,
        runtime=100 + (tmdb_id % 30),
        original_language="en",
        certification="PG-13",
        vote_average=vote_average,
        vote_count=vote_count,
    )


def _catalogue_films() -> list[TmdbMovieDetails]:
    films: list[TmdbMovieDetails] = []
    for i in range(1, 16):
        films.append(
            _details(
                i,
                f"Loved {i}",
                genres=("Loved", "Drama"),
                director="Dir Shared",
                keywords=("good",),
                year=2000 + i,
                vote_average=7.5,
                vote_count=1000 + i,
            )
        )
    for i in range(16, 31):
        films.append(
            _details(
                i,
                f"Meh {i}",
                genres=("Meh", "Comedy"),
                director="Dir Shared",
                keywords=("bad",),
                year=2000 + (i - 15),
                vote_average=6.5,
                vote_count=1000 + i,
            )
        )
    for i in range(31, 46):
        films.append(
            _details(
                i,
                f"Candidate {i}",
                genres=("Loved", "Drama"),
                director="Duo" if i <= 35 else f"Candidate Dir {i}",
                keywords=("good",),
                year=2010,
                collection="Saga" if i <= 35 else None,
                vote_average=7.5,
                vote_count=1500 + i,
            )
        )
    for i in range(46, 61):
        films.append(
            _details(
                i,
                f"Candidate {i}",
                genres=("Meh", "Comedy"),
                director=f"Neg Candidate Dir {i}",
                keywords=("bad",),
                year=2010,
                vote_average=6.5,
                vote_count=1500 + i,
            )
        )
    return films


class FakeCatalogueClient:
    def __init__(
        self,
        films: list[TmdbMovieDetails],
        *,
        similar: dict[int, list[int]] | None = None,
        recommendations: dict[int, list[int]] | None = None,
    ) -> None:
        self.films = films
        self.similar = similar or {}
        self.recommendations = recommendations or {}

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
        _catalogue_films(),
        similar={1: [31]},
        recommendations={1: [999]},
    )
    store = FileSystemArtifactStore(tmp_path / "artifacts")
    build_catalogue_artifact(
        store,
        client,
        config=CatalogueConfig(vote_floor=50, min_df=1),
        version="cat-v1",
        created_at=CREATED,
    )
    return load_catalogue_artifact(store, version="cat-v1", now=LOAD_NOW)


@pytest.fixture
def db() -> Iterator[Session]:
    engine = build_engine("sqlite://")
    Base.metadata.create_all(bind=engine)
    factory = build_session_factory(engine)
    with factory() as session:
        yield session
    engine.dispose()


def _user_specs(
    *,
    positives: int = 15,
    negatives: int = 15,
    include_non_seed_rows: bool = True,
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    positive_ratings = (4.0, 4.5, 5.0)
    negative_ratings = (1.0, 2.0, 3.0)
    for i in range(1, positives + 1):
        specs.append(
            {
                "tmdb_id": i,
                "title": f"Loved {i}",
                "year": 2000 + i,
                "rating": positive_ratings[(i - 1) % len(positive_ratings)],
                "watched": True,
                "seen": True,
                "watchlist": False,
            }
        )
    for offset in range(negatives):
        film_id = 16 + offset
        specs.append(
            {
                "tmdb_id": film_id,
                "title": f"Meh {film_id}",
                "year": 2000 + offset + 1,
                "rating": negative_ratings[offset % len(negative_ratings)],
                "watched": True,
                "seen": True,
                "watchlist": False,
            }
        )
    if include_non_seed_rows:
        specs.extend(
            [
                {
                    "tmdb_id": 40,
                    "title": "Candidate 40",
                    "year": 2010,
                    "rating": None,
                    "watched": True,
                    "seen": True,
                    "watchlist": False,
                },
                {
                    "tmdb_id": 45,
                    "title": "Candidate 45",
                    "year": 2010,
                    "rating": None,
                    "watched": False,
                    "seen": False,
                    "watchlist": True,
                },
                {
                    "tmdb_id": 5000,
                    "title": "Outside Film",
                    "year": 1999,
                    "rating": 5.0,
                    "watched": True,
                    "seen": True,
                    "watchlist": False,
                },
            ]
        )
    return specs


def _stub_films(specs: list[dict[str, Any]] | None = None) -> list[Any]:
    return [SimpleNamespace(**spec) for spec in (specs if specs is not None else _user_specs())]


def _persist_session(db: Session, specs: list[dict[str, Any]]) -> SessionRecord:
    session = SessionRecord(status="matched")
    for spec in specs:
        title = spec["title"]
        session.films.append(
            UserFilm(
                tmdb_id=spec["tmdb_id"],
                title=title,
                year=spec["year"],
                normalized_title=normalize_title(title),
                rating=spec["rating"],
                watched=spec["watched"],
                seen=spec["seen"],
                watchlist=spec["watchlist"],
                match_status="matched",
                matched_title=title,
                matched_year=spec["year"],
                match_candidates=[],
                match_metadata={},
            )
        )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def test_build_and_persist_content_recommendations(
    db: Session, catalogue: LoadedCatalogue
) -> None:
    session = _persist_session(db, _user_specs())
    run = build_and_persist_content_recommendations(
        db,
        session,
        catalogue=catalogue,
        reliability_curve=ReliabilityCurve.identity(),
        diversity=DiversityConfig(
            max_per_genre=None,
            max_per_collection=None,
            max_per_director=None,
        ),
        top_n=DEFAULT_TOP_N,
    )

    assert run.id is not None
    assert run.session_id == session.id
    assert run.model_version.startswith("content-only-v1-")
    assert len(run.model_version) <= 64
    assert session.status == "ready"
    assert session.model_version == run.model_version
    assert session.error is None
    assert session.metadata_json["recommendation"]["run_id"] == run.id
    expected_returned_count = min(DEFAULT_TOP_N, 29)
    assert (
        session.metadata_json["recommendation"]["returned_count"]
        == expected_returned_count
    )

    metadata = run.metadata_json
    assert metadata["catalogue_version"] == "cat-v1"
    card = metadata["model_card"]
    assert card["schema_version"] == "recommendation-model-card-v1"
    assert card["model_family"] == "content-only-v1"
    assert card["data"]["usable_ratings"] == 30
    assert card["data"]["positives"] == 15
    assert card["data"]["negatives"] == 15
    assert card["content"]["selected_c"] == metadata["training"]["selected_c"]
    assert len(card["content"]["outer_selected_cs"]) == 5
    assert card["hybrid"]["eligible"] is False
    assert card["ranking"]["top_n"] == DEFAULT_TOP_N
    assert metadata["candidate_pool"]["candidate_count"] == 30
    assert metadata["candidate_pool"]["scorable_count"] == 29
    assert metadata["candidate_pool"]["unscorable_count"] == 1
    assert metadata["training"] == {
        "ratings": 30,
        "positives": 15,
        "negatives": 15,
        "selected_c": metadata["training"]["selected_c"],
        "outer_selected_cs": metadata["training"]["outer_selected_cs"],
    }
    assert len(metadata["training"]["outer_selected_cs"]) == 5
    assert metadata["calibration"]["n_scores"] == 30
    assert metadata["calibration"]["prior_strength"] == 20.0
    assert metadata["ranking"]["scored_count"] == 29
    assert metadata["ranking"]["returned_count"] == expected_returned_count

    items = sorted(run.recommendations, key=lambda item: item.position)
    assert len(items) == expected_returned_count
    assert [item.position for item in items] == list(
        range(1, expected_returned_count + 1)
    )
    assert len({item.tmdb_id for item in items}) == expected_returned_count
    scores = [item.score for item in items]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)

    excluded_ids = {*range(1, 31), 40, 5000, 999}
    assert not ({item.tmdb_id for item in items} & excluded_ids)
    high_available = set(range(31, 46)) - {40}
    assert {item.tmdb_id for item in items[: len(high_available)]} == high_available
    assert sum(item.score for item in items[: len(high_available)]) > sum(
        item.score for item in items[len(high_available) :]
    )

    for item in items:
        assert item.title.startswith("Candidate ")
        assert item.year == 2010
        assert item.ci_low is None
        assert item.ci_high is None
        assert item.display_percent == min(
            DISPLAY_PERCENT_CAP, int(round(item.score * 100))
        )
        assert 0 <= item.display_percent <= DISPLAY_PERCENT_CAP
        assert item.feedback is None
        assert item.feedback_rating is None
        assert item.feedback_at is None
        assert item.film_metadata["sources"]
        assert item.film_metadata["tmdb_url"] == (
            f"https://www.themoviedb.org/movie/{item.tmdb_id}"
        )

    top = items[0]
    assert {reason["kind"] for reason in top.reasons} >= {"feature"}
    assert any(
        reason["kind"] == "feature" and reason["label"] == "genre:Loved"
        for reason in top.reasons
    )
    assert any(reason["kind"] == "rated" for reason in top.reasons)
    rated_reasons = [reason for reason in top.reasons if reason["kind"] == "rated"]
    assert rated_reasons[0]["weight"] is not None
    assert "cosine similarity" in (rated_reasons[0]["detail"] or "")

    candidate_31 = next(item for item in items if item.tmdb_id == 31)
    neighbour_reasons = [
        reason for reason in candidate_31.reasons if reason["kind"] == "neighbour"
    ]
    assert neighbour_reasons
    assert neighbour_reasons[0]["label"] == "TMDB similar from Loved 1"
    assert "rated" in neighbour_reasons[0]["detail"]

    assert 999 not in {item.tmdb_id for item in items}
    assert db.scalars(select(RecommendationRun)).all() == [run]
    assert len(db.scalars(select(Recommendation)).all()) == expected_returned_count


def test_diversity_caps_fill_to_top_n_instead_of_exhausting_pool(
    catalogue: LoadedCatalogue,
) -> None:
    # Default caps (3 per genre/director, 1 per collection) would select only a
    # handful from this two-genre candidate pool in the first pass; the fill
    # pass must still return every scorable candidate up to top_n.
    result = build_content_recommendations(
        catalogue,
        _stub_films(),
        reliability_curve=ReliabilityCurve.identity(),
    )

    assert result.metadata["candidate_pool"]["scorable_count"] == 29
    assert len(result.recommendations) == 29
    assert len({item.tmdb_id for item in result.recommendations}) == 29
    assert result.metadata["ranking"]["returned_count"] == 29


def test_content_recommendations_are_deterministic_and_preserve_run_history(
    db: Session, catalogue: LoadedCatalogue
) -> None:
    specs = _user_specs(positives=10, negatives=10)
    session = _persist_session(db, specs)
    kwargs = {
        "catalogue": catalogue,
        "reliability_curve": ReliabilityCurve.identity(),
        "diversity": DiversityConfig(
            max_per_genre=None,
            max_per_collection=None,
            max_per_director=None,
        ),
        "top_n": 5,
    }
    first = build_and_persist_content_recommendations(db, session, **kwargs)
    second = build_and_persist_content_recommendations(db, session, **kwargs)

    assert first.id != second.id
    assert first.model_version == second.model_version
    assert [(item.tmdb_id, item.score) for item in first.recommendations] == [
        (item.tmdb_id, item.score) for item in second.recommendations
    ]
    assert first.session_id == second.session_id == session.id
    persisted = db.scalars(
        select(RecommendationRun).where(RecommendationRun.session_id == session.id)
    ).all()
    assert len(persisted) == 2
    assert session.status == "ready"
    assert session.metadata_json["recommendation"]["run_id"] == second.id


def test_diversity_caps_limit_genre_collection_and_director(
    catalogue: LoadedCatalogue,
) -> None:
    specs = _stub_films()
    default = build_content_recommendations(
        catalogue,
        specs,
        reliability_curve=ReliabilityCurve.identity(),
        top_n=20,
    )
    assert default.recommendations
    # Caps alone would stop at 6 (3 per genre pair); the fill pass tops the
    # list up to top_n, appended after the capped picks.
    assert len(default.recommendations) == 20
    genre_counts: dict[str, int] = {}
    for draft in default.recommendations[:6]:
        for genre in draft.film_metadata["genres"]:
            genre_counts[genre] = genre_counts.get(genre, 0) + 1
    assert max(genre_counts.values()) <= 3

    collection_limited = build_content_recommendations(
        catalogue,
        specs,
        reliability_curve=ReliabilityCurve.identity(),
        diversity=DiversityConfig(
            max_per_genre=None,
            max_per_collection=1,
            max_per_director=None,
        ),
        top_n=20,
    )
    assert len(collection_limited.recommendations) == 20
    saga_items = [
        draft
        for draft in collection_limited.recommendations
        if draft.film_metadata.get("collection") == "Saga"
    ]
    assert len(saga_items) == 1

    director_limited = build_content_recommendations(
        catalogue,
        specs,
        reliability_curve=ReliabilityCurve.identity(),
        diversity=DiversityConfig(
            max_per_genre=None,
            max_per_collection=None,
            max_per_director=2,
        ),
        top_n=20,
    )
    assert len(director_limited.recommendations) == 20
    duo_items = [
        draft
        for draft in director_limited.recommendations
        if draft.film_metadata.get("director") == "Duo"
    ]
    assert len(duo_items) == 2


def test_display_percent_is_capped_at_95_when_calibrated_probability_is_high(
    catalogue: LoadedCatalogue,
) -> None:
    result = build_content_recommendations(
        catalogue,
        _stub_films(),
        reliability_curve=ReliabilityCurve.from_pairs([(0.0, 0.99), (1.0, 1.0)]),
        prior_strength=1_000_000.0,
        diversity=DiversityConfig(
            max_per_genre=None,
            max_per_collection=None,
            max_per_director=None,
        ),
        top_n=5,
    )
    assert result.recommendations
    assert all(draft.score > 0.95 for draft in result.recommendations)
    assert all(draft.display_percent == 95 for draft in result.recommendations)


def test_ineligible_user_raises_without_persisting_or_mutating_session(
    db: Session, catalogue: LoadedCatalogue
) -> None:
    session = _persist_session(db, _user_specs(positives=3, negatives=3)[:6])
    with pytest.raises(IneligibleUserError) as exc_info:
        build_and_persist_content_recommendations(
            db,
            session,
            catalogue=catalogue,
            reliability_curve=ReliabilityCurve.identity(),
        )
    assert exc_info.value.reason == "too_few_ratings"
    assert session.status == "matched"
    assert session.model_version is None
    assert session.recommendation_runs == []
    assert db.scalars(select(RecommendationRun)).all() == []
    assert db.scalars(select(Recommendation)).all() == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_per_genre": 0},
        {"max_per_collection": True},
        {"max_per_director": -1},
        {"max_per_director": 1.5},
    ],
)
def test_diversity_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        DiversityConfig(**kwargs)


def test_build_rejects_invalid_top_n(catalogue: LoadedCatalogue) -> None:
    for top_n in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            build_content_recommendations(
                catalogue,
                _stub_films(),
                reliability_curve=ReliabilityCurve.identity(),
                top_n=top_n,  # type: ignore[arg-type]
            )
