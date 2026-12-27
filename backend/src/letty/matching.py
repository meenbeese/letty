from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from letty.normalize import normalize_title
from letty.tmdb import TmdbCandidate

MatchStatus = Literal["matched", "ambiguous", "unmatched"]


@dataclass(frozen=True)
class MatchDecision:
    status: MatchStatus
    matched: TmdbCandidate | None
    candidates: tuple[TmdbCandidate, ...]


def _title_matches(query_norm: str, candidate: TmdbCandidate) -> bool:
    if not query_norm:
        return False
    titles = (candidate.title, candidate.original_title)
    return any(t and normalize_title(t) == query_norm for t in titles)


def _sort_candidates(
    candidates: list[TmdbCandidate], query_year: int | None
) -> list[TmdbCandidate]:
    def key(candidate: TmdbCandidate) -> tuple[int, int]:
        if query_year is None:
            year_distance = 0
        elif candidate.year is None:
            year_distance = 99
        else:
            year_distance = abs(candidate.year - query_year)
        return (year_distance, -(candidate.vote_count or 0))

    return sorted(candidates, key=key)


def decide_match(
    title: str, year: int | None, candidates: list[TmdbCandidate]
) -> MatchDecision:
    """Apply the strict matching rules.

    - Title must equal the candidate's title or original title after normalisation.
    - A year is mandatory for an automatic match and must be within ±1.
    - Exactly one surviving candidate is required; anything else goes to manual review.
    - The matcher never chooses among multiple plausible films.
    """
    query_norm = normalize_title(title)
    if not query_norm:
        return MatchDecision("unmatched", None, ())

    by_id: dict[int, TmdbCandidate] = {}
    title_matches: list[TmdbCandidate] = []
    for candidate in candidates:
        if candidate.tmdb_id in by_id or not _title_matches(query_norm, candidate):
            continue
        by_id[candidate.tmdb_id] = candidate
        title_matches.append(candidate)

    if not title_matches:
        return MatchDecision("unmatched", None, ())

    if year is None:
        ordered = tuple(_sort_candidates(title_matches, None))
        return MatchDecision("ambiguous", None, ordered)

    in_year_window = [
        candidate
        for candidate in title_matches
        if candidate.year is not None and abs(candidate.year - year) <= 1
    ]
    if len(in_year_window) == 1:
        return MatchDecision("matched", in_year_window[0], ())
    if len(in_year_window) > 1:
        ordered = tuple(_sort_candidates(in_year_window, year))
        return MatchDecision("ambiguous", None, ordered)

    # Title matched but no candidate survived the year window (or dates were missing).
    # Expose those near-titles for a manual pick, but never auto-accept them.
    ordered = tuple(_sort_candidates(title_matches, year))
    return MatchDecision("unmatched", None, ordered)
