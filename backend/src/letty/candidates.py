"""Generate recommendation candidate pools from a loaded TMDB catalogue.

Candidates come from three sources:

* unseen catalogue films at or above the vote floor,
* TMDB similar/recommendation neighbours of the user's >=4-star films,
* optional collaborative-filtering top items for those same >=4-star films.

Seen films (rated, watched, or explicitly marked seen) and watchlist films are never
candidates. Watchlist membership is only an exclusion filter; it is never a positive signal.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from letty.catalogue import CandidateEdge, LoadedCatalogue
from letty.features import FilmFeatures

CandidateSource = Literal["catalogue", "similar", "recommendation", "cf"]


class UserFilmLike(Protocol):
    """The subset of a persisted user-film row needed for candidate generation."""

    tmdb_id: int | None
    rating: float | None
    watched: bool
    seen: bool
    watchlist: bool


def _is_valid_tmdb_id(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


def _is_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and math.isfinite(float(value))
    )


def _normalize_filter_values(values: object) -> tuple[str, ...]:
    if isinstance(values, str):
        values = (values,)
    if not isinstance(values, Iterable):
        raise ValueError("filter values must be a string or iterable of strings")
    normalized: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise ValueError("filter values must be strings")
        cleaned = value.strip().casefold()
        if cleaned:
            normalized.add(cleaned)
    return tuple(sorted(normalized))


@dataclass(frozen=True)
class CandidatePoolConfig:
    """Policy settings for candidate pool generation."""

    min_vote_count: int = 50
    neighbour_min_rating: float = 4.0
    genres: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    certifications: tuple[str, ...] = ()
    year_min: int | None = None
    year_max: int | None = None
    runtime_min: int | None = None
    runtime_max: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.min_vote_count, bool) or not isinstance(self.min_vote_count, int):
            raise ValueError("min_vote_count must be an integer >= 0")
        if self.min_vote_count < 0:
            raise ValueError("min_vote_count must be an integer >= 0")
        if not _is_finite_number(self.neighbour_min_rating):
            raise ValueError("neighbour_min_rating must be a finite number")
        threshold = float(self.neighbour_min_rating)
        if not 0.0 < threshold <= 5.0:
            raise ValueError("neighbour_min_rating must be greater than 0 and at most 5.0")
        object.__setattr__(self, "genres", _normalize_filter_values(self.genres))
        object.__setattr__(self, "languages", _normalize_filter_values(self.languages))
        object.__setattr__(
            self,
            "certifications",
            _normalize_filter_values(self.certifications),
        )
        for name, value in (
            ("year_min", self.year_min),
            ("year_max", self.year_max),
            ("runtime_min", self.runtime_min),
            ("runtime_max", self.runtime_max),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int)
            ):
                raise ValueError(f"{name} must be an integer or None")
        if self.year_min is not None and not 1870 <= self.year_min <= 2100:
            raise ValueError("year_min must be between 1870 and 2100")
        if self.year_max is not None and not 1870 <= self.year_max <= 2100:
            raise ValueError("year_max must be between 1870 and 2100")
        if (
            self.year_min is not None
            and self.year_max is not None
            and self.year_min > self.year_max
        ):
            raise ValueError("year_min must not exceed year_max")
        if self.runtime_min is not None and not 1 <= self.runtime_min <= 600:
            raise ValueError("runtime_min must be between 1 and 600")
        if self.runtime_max is not None and not 1 <= self.runtime_max <= 600:
            raise ValueError("runtime_max must be between 1 and 600")
        if (
            self.runtime_min is not None
            and self.runtime_max is not None
            and self.runtime_min > self.runtime_max
        ):
            raise ValueError("runtime_min must not exceed runtime_max")


@dataclass(frozen=True)
class CfEvidence:
    """A CF top-item inclusion attributed to one liked seed film."""

    source_tmdb_id: int
    rank: int


@dataclass(frozen=True)
class Candidate:
    """One candidate film and the catalogue/neighbour evidence that selected it."""

    tmdb_id: int
    film: FilmFeatures | None
    catalogue_index: int | None
    base_pool: bool
    neighbour_edges: tuple[CandidateEdge, ...] = ()
    cf_evidence: tuple[CfEvidence, ...] = ()

    @property
    def in_catalogue(self) -> bool:
        return self.catalogue_index is not None

    @property
    def has_features(self) -> bool:
        return self.catalogue_index is not None and self.film is not None

    @property
    def sources(self) -> tuple[CandidateSource, ...]:
        """Distinct candidate sources in stable presentation order."""
        sources: list[CandidateSource] = []
        if self.base_pool:
            sources.append("catalogue")
        edge_kinds = {edge.kind for edge in self.neighbour_edges}
        if "similar" in edge_kinds:
            sources.append("similar")
        if "recommendation" in edge_kinds:
            sources.append("recommendation")
        if self.cf_evidence:
            sources.append("cf")
        return tuple(sources)


@dataclass(frozen=True)
class CandidatePool:
    """Deterministic candidate set for one user and one catalogue snapshot."""

    catalogue_version: str
    candidates: tuple[Candidate, ...]
    seed_tmdb_ids: tuple[int, ...]
    excluded_tmdb_ids: frozenset[int]
    min_vote_count: int
    neighbour_min_rating: float

    def __len__(self) -> int:
        return len(self.candidates)

    @property
    def tmdb_ids(self) -> tuple[int, ...]:
        return tuple(candidate.tmdb_id for candidate in self.candidates)

    @property
    def scorable_candidates(self) -> tuple[Candidate, ...]:
        """Candidates backed by a catalogue feature row."""
        return tuple(candidate for candidate in self.candidates if candidate.has_features)

    def candidate_for(self, tmdb_id: int) -> Candidate | None:
        for candidate in self.candidates:
            if candidate.tmdb_id == tmdb_id:
                return candidate
        return None


def candidate_matches_filters(film: FilmFeatures, config: CandidatePoolConfig) -> bool:
    """Return whether catalogue metadata satisfies optional candidate filters."""
    if config.genres:
        genres = {genre.strip().casefold() for genre in film.genres}
        if not genres.intersection(config.genres):
            return False
    if config.languages:
        if film.original_language is None:
            return False
        if film.original_language.strip().casefold() not in config.languages:
            return False
    if config.certifications:
        if film.certification is None:
            return False
        if film.certification.strip().casefold() not in config.certifications:
            return False
    if config.year_min is not None and (
        film.year is None or film.year < config.year_min
    ):
        return False
    if config.year_max is not None and (
        film.year is None or film.year > config.year_max
    ):
        return False
    if config.runtime_min is not None and (
        film.runtime is None or film.runtime < config.runtime_min
    ):
        return False
    return not (
        config.runtime_max is not None
        and (film.runtime is None or film.runtime > config.runtime_max)
    )


def generate_candidate_pool(
    catalogue: LoadedCatalogue,
    user_films: Iterable[UserFilmLike],
    *,
    config: CandidatePoolConfig | None = None,
    cf_top_items: Mapping[int, Sequence[int]] | None = None,
) -> CandidatePool:
    """Build a deterministic candidate pool from a loaded catalogue.

    ``cf_top_items`` maps a liked seed film's TMDB ID to that seed's ordered CF top-item TMDB
    IDs. Only seeds at or above ``neighbour_min_rating`` are used, and CF targets still obey
    seen/watchlist exclusion and can carry a catalogue feature row when present.
    """
    resolved = config if config is not None else CandidatePoolConfig()
    catalogue_by_id = {film.tmdb_id: (index, film) for index, film in enumerate(catalogue.films)}

    excluded: set[int] = set()
    seed_ids: set[int] = set()
    for user_film in user_films:
        tmdb_id = user_film.tmdb_id
        if not _is_valid_tmdb_id(tmdb_id):
            continue
        assert isinstance(tmdb_id, int)
        has_rating = user_film.rating is not None
        if user_film.seen or user_film.watched or has_rating or user_film.watchlist:
            excluded.add(tmdb_id)
        rating = user_film.rating
        if (
            rating is not None
            and not isinstance(rating, bool)
            and math.isfinite(rating)
            and rating >= resolved.neighbour_min_rating
        ):
            seed_ids.add(tmdb_id)

    base_ids: set[int] = {
        film.tmdb_id
        for film in catalogue.films
        if film.tmdb_id not in excluded
        and film.vote_count is not None
        and film.vote_count >= resolved.min_vote_count
    }

    neighbour_edges: dict[int, set[CandidateEdge]] = defaultdict(set)
    for edge in catalogue.edges:
        if edge.source_tmdb_id not in seed_ids:
            continue
        if edge.target_tmdb_id in excluded or edge.target_tmdb_id == edge.source_tmdb_id:
            continue
        if not _is_valid_tmdb_id(edge.target_tmdb_id):
            continue
        neighbour_edges[edge.target_tmdb_id].add(edge)

    cf_ranks: dict[int, dict[int, int]] = defaultdict(dict)
    if cf_top_items is not None:
        for seed_id, target_ids in cf_top_items.items():
            if not _is_valid_tmdb_id(seed_id) or seed_id not in seed_ids:
                continue
            for rank, target_id in enumerate(target_ids, start=1):
                if not _is_valid_tmdb_id(target_id):
                    continue
                if target_id in excluded or target_id == seed_id:
                    continue
                existing = cf_ranks[target_id].get(seed_id)
                if existing is None or rank < existing:
                    cf_ranks[target_id][seed_id] = rank

    candidate_ids = sorted(base_ids | set(neighbour_edges) | set(cf_ranks))
    candidates: list[Candidate] = []
    for tmdb_id in candidate_ids:
        catalogue_entry = catalogue_by_id.get(tmdb_id)
        catalogue_index = catalogue_entry[0] if catalogue_entry is not None else None
        film = catalogue_entry[1] if catalogue_entry is not None else None
        if film is not None:
            if not candidate_matches_filters(film, resolved):
                continue
        elif (
            resolved.genres
            or resolved.languages
            or resolved.certifications
            or resolved.year_min is not None
            or resolved.year_max is not None
            or resolved.runtime_min is not None
            or resolved.runtime_max is not None
        ):
            continue
        edges = tuple(
            sorted(
                neighbour_edges.get(tmdb_id, ()),
                key=lambda edge: (edge.source_tmdb_id, edge.kind),
            )
        )
        cf_evidence = tuple(
            CfEvidence(source_tmdb_id=seed_id, rank=rank)
            for seed_id, rank in sorted(cf_ranks.get(tmdb_id, {}).items())
        )
        candidates.append(
            Candidate(
                tmdb_id=tmdb_id,
                film=film,
                catalogue_index=catalogue_index,
                base_pool=tmdb_id in base_ids,
                neighbour_edges=edges,
                cf_evidence=cf_evidence,
            )
        )

    return CandidatePool(
        catalogue_version=catalogue.manifest.version,
        candidates=tuple(candidates),
        seed_tmdb_ids=tuple(sorted(seed_ids)),
        excluded_tmdb_ids=frozenset(excluded),
        min_vote_count=resolved.min_vote_count,
        neighbour_min_rating=resolved.neighbour_min_rating,
    )
