"""Strict MovieLens Latest CSV loading and ``links.csv`` TMDB linkage."""

from __future__ import annotations

import csv
import math
import re
from array import array
from pathlib import Path
from typing import TextIO

import numpy as np
from numpy.typing import NDArray

from letty.cf.models import MovieLensDataError, MovieLensDataset

RATINGS_FILENAME = "ratings.csv"
LINKS_FILENAME = "links.csv"

_RATINGS_REQUIRED = frozenset({"userId", "movieId", "rating"})
_RATINGS_OPTIONAL = frozenset({"timestamp"})
_LINKS_REQUIRED = frozenset({"movieId", "tmdbId"})
_LINKS_OPTIONAL = frozenset({"imdbId"})
_POSITIVE_INT_RE = re.compile(r"^[1-9][0-9]*$")
_MIN_RATING = 0.5
_MAX_RATING = 5.0


def _parse_positive_int(value: str, *, field: str, path: Path, line: int) -> int:
    stripped = value.strip()
    if not _POSITIVE_INT_RE.fullmatch(stripped):
        raise MovieLensDataError(
            f"{path.name} line {line}: {field} must be a positive integer, got {value!r}"
        )
    return int(stripped)


def _parse_rating(value: str, *, path: Path, line: int) -> float:
    stripped = value.strip()
    try:
        rating = float(stripped)
    except ValueError as exc:
        raise MovieLensDataError(
            f"{path.name} line {line}: rating must be a number, got {value!r}"
        ) from exc
    if not math.isfinite(rating) or not _MIN_RATING <= rating <= _MAX_RATING:
        raise MovieLensDataError(
            f"{path.name} line {line}: rating must be between {_MIN_RATING} and "
            f"{_MAX_RATING}, got {value!r}"
        )
    return rating


def _open_reader(
    path: Path,
    *,
    required: frozenset[str],
    optional: frozenset[str],
) -> tuple[csv.DictReader[str], TextIO]:
    if not path.is_file():
        raise MovieLensDataError(f"MovieLens file not found: {path}")
    try:
        handle = path.open(encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise MovieLensDataError(f"could not open MovieLens file {path}: {exc}") from exc
    reader = csv.DictReader(handle)
    fieldnames = reader.fieldnames
    if fieldnames is None:
        handle.close()
        raise MovieLensDataError(f"{path.name} is empty and has no header row")
    if any(not name or name != name.strip() for name in fieldnames):
        handle.close()
        raise MovieLensDataError(f"{path.name} has a blank or padded header column")
    if len(fieldnames) != len(set(fieldnames)):
        handle.close()
        raise MovieLensDataError(f"{path.name} has duplicate header columns")
    header = set(fieldnames)
    missing = required - header
    if missing:
        handle.close()
        raise MovieLensDataError(
            f"{path.name} is missing required columns: {', '.join(sorted(missing))}"
        )
    unknown = header - (required | optional)
    if unknown:
        handle.close()
        raise MovieLensDataError(
            f"{path.name} has unexpected columns: {', '.join(sorted(unknown))}"
        )
    return reader, handle


def _has_extra_columns(row: dict[str, str]) -> bool:
    return any(key is None for key in row)


def _load_ratings(
    path: Path,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    reader, handle = _open_reader(
        path, required=_RATINGS_REQUIRED, optional=_RATINGS_OPTIONAL
    )
    user_ids = array("q")
    movie_ids = array("q")
    ratings = array("d")
    try:
        for line, row in enumerate(reader, start=2):
            if _has_extra_columns(row):
                raise MovieLensDataError(f"{path.name} line {line}: too many columns")
            raw_user = row.get("userId")
            raw_movie = row.get("movieId")
            raw_rating = row.get("rating")
            if raw_user is None or raw_movie is None or raw_rating is None:
                raise MovieLensDataError(f"{path.name} line {line}: missing values")
            user_ids.append(
                _parse_positive_int(raw_user, field="userId", path=path, line=line)
            )
            movie_ids.append(
                _parse_positive_int(raw_movie, field="movieId", path=path, line=line)
            )
            ratings.append(_parse_rating(raw_rating, path=path, line=line))
    except csv.Error as exc:
        raise MovieLensDataError(f"{path.name} is not valid CSV: {exc}") from exc
    finally:
        handle.close()

    if not user_ids:
        raise MovieLensDataError(f"{path.name} contains no ratings")
    if user_ids.itemsize != 8 or ratings.itemsize != 8:
        raise MovieLensDataError("unsupported platform integer or float size")
    return (
        np.frombuffer(user_ids, dtype=np.int64).copy(),
        np.frombuffer(movie_ids, dtype=np.int64).copy(),
        np.frombuffer(ratings, dtype=np.float64).copy(),
    )


def _check_duplicate_ratings(
    user_ids: NDArray[np.int64],
    movie_ids: NDArray[np.int64],
    *,
    path: Path,
) -> None:
    pairs = np.empty(user_ids.size, dtype=[("user", np.int64), ("movie", np.int64)])
    pairs["user"] = user_ids
    pairs["movie"] = movie_ids
    if np.unique(pairs).size != user_ids.size:
        raise MovieLensDataError(
            f"{path.name} contains duplicate (userId, movieId) ratings"
        )


def _load_links(path: Path) -> dict[int, int]:
    reader, handle = _open_reader(path, required=_LINKS_REQUIRED, optional=_LINKS_OPTIONAL)
    links: dict[int, int] = {}
    try:
        for line, row in enumerate(reader, start=2):
            if _has_extra_columns(row):
                raise MovieLensDataError(f"{path.name} line {line}: too many columns")
            raw_movie = row.get("movieId")
            if raw_movie is None:
                raise MovieLensDataError(f"{path.name} line {line}: missing movieId")
            movie_id = _parse_positive_int(
                raw_movie, field="movieId", path=path, line=line
            )
            raw_tmdb = row.get("tmdbId")
            if raw_tmdb is None:
                raise MovieLensDataError(f"{path.name} line {line}: missing tmdbId")
            stripped = raw_tmdb.strip()
            if stripped == "" or stripped.lower() == "nan":
                # MovieLens leaves tmdbId blank for a small set of unlinked movies.
                continue
            tmdb_id = _parse_positive_int(
                stripped, field="tmdbId", path=path, line=line
            )
            if movie_id in links:
                raise MovieLensDataError(
                    f"{path.name} line {line}: duplicate movieId {movie_id}"
                )
            links[movie_id] = tmdb_id
    except csv.Error as exc:
        raise MovieLensDataError(f"{path.name} is not valid CSV: {exc}") from exc
    finally:
        handle.close()
    return links


def load_movielens_files(
    ratings_path: str | Path, links_path: str | Path
) -> MovieLensDataset:
    """Load MovieLens ``ratings.csv`` and ``links.csv`` with strict validation.

    Rows without a usable TMDB link remain in the ratings arrays; the SVD++ trainer
    drops them when building item factors. Timestamps are ignored.
    """
    ratings_file = Path(ratings_path)
    links_file = Path(links_path)
    user_ids, movie_ids, ratings = _load_ratings(ratings_file)
    links = _load_links(links_file)
    _check_duplicate_ratings(user_ids, movie_ids, path=ratings_file)
    return MovieLensDataset(
        user_ids=user_ids,
        movie_ids=movie_ids,
        ratings=ratings,
        links=links,
    )


def load_movielens_dataset(dataset_dir: str | Path) -> MovieLensDataset:
    """Load a MovieLens Latest directory containing ratings.csv and links.csv."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise MovieLensDataError(f"MovieLens directory not found: {root}")
    return load_movielens_files(root / RATINGS_FILENAME, root / LINKS_FILENAME)
