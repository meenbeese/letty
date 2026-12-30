from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FilmFeatures:
    """The TMDB-derived film fields allowed as model features.

    Similar/recommendation neighbours are intentionally absent: they are candidate sources only.
    Runtime and director are kept for matching/evidence as well as feature encoding.
    """

    tmdb_id: int
    title: str
    year: int | None = None
    genres: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    director: str | None = None
    top_cast: tuple[str, ...] = ()
    collection: str | None = None
    runtime: int | None = None
    original_language: str | None = None
    certification: str | None = None
    vote_average: float | None = None
    vote_count: int | None = None
    poster_path: str | None = None
    overview: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tmdb_id": self.tmdb_id,
            "title": self.title,
            "year": self.year,
            "genres": list(self.genres),
            "keywords": list(self.keywords),
            "director": self.director,
            "top_cast": list(self.top_cast),
            "collection": self.collection,
            "runtime": self.runtime,
            "original_language": self.original_language,
            "certification": self.certification,
            "vote_average": self.vote_average,
            "vote_count": self.vote_count,
            "poster_path": self.poster_path,
            "overview": self.overview,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FilmFeatures:
        def strings(key: str) -> tuple[str, ...]:
            raw = payload.get(key) or ()
            if not isinstance(raw, list | tuple):
                return ()
            return tuple(str(value).strip() for value in raw if str(value).strip())

        def optional_int(value: Any) -> int | None:
            if isinstance(value, int | float) and not isinstance(value, bool):
                return int(value)
            return None

        def optional_float(value: Any) -> float | None:
            if isinstance(value, int | float) and not isinstance(value, bool):
                return float(value)
            return None

        return cls(
            tmdb_id=int(payload["tmdb_id"]),
            title=str(payload.get("title") or ""),
            year=optional_int(payload.get("year")),
            genres=strings("genres"),
            keywords=strings("keywords"),
            director=str(payload["director"]).strip() if payload.get("director") else None,
            top_cast=strings("top_cast")[:5],
            collection=str(payload["collection"]).strip() if payload.get("collection") else None,
            runtime=optional_int(payload.get("runtime")),
            original_language=(
                str(payload["original_language"]).strip().lower()
                if payload.get("original_language")
                else None
            ),
            certification=(
                str(payload["certification"]).strip().upper()
                if payload.get("certification")
                else None
            ),
            vote_average=optional_float(payload.get("vote_average")),
            vote_count=optional_int(payload.get("vote_count")),
            poster_path=(
                str(payload["poster_path"]).strip()
                if isinstance(payload.get("poster_path"), str) and payload["poster_path"].strip()
                else None
            ),
            overview=(
                str(payload["overview"]).strip()
                if isinstance(payload.get("overview"), str) and payload["overview"].strip()
                else None
            ),
        )


def runtime_bucket(minutes: int | None) -> str:
    if minutes is None or minutes <= 0:
        return "unknown"
    if minutes < 80:
        return "under_80"
    if minutes < 100:
        return "80_99"
    if minutes < 120:
        return "100_119"
    if minutes < 140:
        return "120_139"
    return "140_plus"


def decade_bucket(year: int | None) -> str:
    if year is None or year < 1870:
        return "unknown"
    return f"{year // 10 * 10}s"


def categorical_groups(film: FilmFeatures) -> dict[str, set[str]]:
    """Return categorical group -> values for one film.

    Values are stripped per group; keywords are casefolded because TMDB keyword casing varies.
    """

    def clean(value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    language = clean(film.original_language)
    certification = clean(film.certification)
    groups: dict[str, set[str]] = {
        "genre": {v for g in film.genres if (v := clean(g)) is not None},
        "keyword": {v.casefold() for k in film.keywords if (v := clean(k)) is not None},
        "director": set(),
        "cast": {v for c in film.top_cast[:5] if (v := clean(c)) is not None},
        "collection": set(),
        "decade": {decade_bucket(film.year)},
        "runtime": {runtime_bucket(film.runtime)},
        "language": {language.lower()} if language else {"unknown"},
        "certification": {certification.upper()} if certification else {"unrated"},
    }
    if (director := clean(film.director)) is not None:
        groups["director"].add(director)
    if (collection := clean(film.collection)) is not None:
        groups["collection"].add(collection)
    return groups


def categorical_feature_names(groups: dict[str, set[str]]) -> set[str]:
    return {f"{group}:{value}" for group, values in groups.items() for value in values}
