"""Optional live smoke check for TMDB authentication and payload parsing.

Run manually with ``uv run python -m letty.tmdb_smoke`` when either
``LETTY_TMDB_BEARER_TOKEN`` or ``LETTY_TMDB_API_KEY`` is configured. The pytest test marked
``live_tmdb`` uses the same helper and skips when no credential is available.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

from letty.config import Settings
from letty.tmdb import (
    TmdbError,
    TmdbNotConfiguredError,
    TmdbUpstreamError,
    build_tmdb_client,
)


@dataclass(frozen=True)
class TmdbSmokeResult:
    auth_mode: str
    query: str
    year: int | None
    search_candidate_count: int
    tmdb_id: int
    title: str
    detail_title: str
    detail_genres: tuple[str, ...]
    poster_path: str | None


def run_tmdb_smoke(
    settings: Settings | None = None,
    *,
    query: str = "Dune",
    year: int | None = 2021,
) -> TmdbSmokeResult:
    """Exercise authenticated TMDB search and movie-details requests."""
    resolved = settings if settings is not None else Settings()
    client = build_tmdb_client(resolved)
    if client is None:
        raise TmdbNotConfiguredError(
            "TMDB is not configured. Set LETTY_TMDB_API_KEY or "
            "LETTY_TMDB_BEARER_TOKEN to run the live smoke test."
        )
    if not query.strip():
        raise ValueError("query must not be blank")
    candidates = client.search_movies(query, year)
    if not candidates:
        raise TmdbUpstreamError(f"TMDB smoke search for {query!r} returned no candidates")
    exact = [
        candidate
        for candidate in candidates
        if candidate.title.strip().casefold() == query.strip().casefold()
        and (year is None or candidate.year in {year - 1, year, year + 1})
    ]
    candidate = exact[0] if exact else candidates[0]
    details = client.movie_details(candidate.tmdb_id)
    if details.tmdb_id != candidate.tmdb_id:
        raise TmdbUpstreamError(
            f"TMDB details returned id {details.tmdb_id} for requested id {candidate.tmdb_id}"
        )
    if not details.title.strip():
        raise TmdbUpstreamError("TMDB details returned an empty title")
    return TmdbSmokeResult(
        auth_mode=client.auth_mode,
        query=query,
        year=year,
        search_candidate_count=len(candidates),
        tmdb_id=details.tmdb_id,
        title=details.title,
        detail_title=details.title,
        detail_genres=details.genres,
        poster_path=details.poster_path,
    )


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a live TMDB authentication and payload smoke test."
    )
    parser.add_argument("--query", default="Dune")
    parser.add_argument("--year", type=int, default=2021)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        result = run_tmdb_smoke(Settings(), query=args.query, year=args.year)
    except (TmdbError, ValueError) as exc:
        raise SystemExit(f"TMDB smoke test failed: {exc}") from exc
    print(
        f"TMDB smoke test passed via {result.auth_mode}: searched {result.query!r} "
        f"({result.search_candidate_count} candidates), fetched TMDB {result.tmdb_id} "
        f"{result.title!r} with {len(result.detail_genres)} genre(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
