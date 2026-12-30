from __future__ import annotations

import math
from dataclasses import dataclass

from letty.normalize import normalize_title
from letty.status import MatchStatus
from letty.tmdb import TmdbCandidate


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
    def key(candidate: TmdbCandidate) -> tuple[float, int, int, int]:
        year_distance = (
            abs(candidate.year - query_year)
            if query_year is not None and candidate.year is not None
            else 999
        )
        return (
            -_candidate_score(candidate, query_year),
            year_distance,
            -(candidate.vote_count or 0),
            candidate.tmdb_id,
        )

    return sorted(candidates, key=key)


def _candidate_score(candidate: TmdbCandidate, query_year: int | None) -> float:
    """Rank title-equivalent candidates using the evidence available from TMDB."""
    score = 4.0
    if query_year is not None:
        if candidate.year is None:
            score += 0.0
        else:
            distance = abs(candidate.year - query_year)
            if distance == 0:
                score += 80.0
            elif distance == 1:
                score += 30.0
            else:
                score -= min(40.0, 15.0 + 6.0 * (distance - 2))

    if candidate.vote_average is not None and candidate.vote_average > 0:
        score += 2.5 * candidate.vote_average
    if candidate.vote_count is not None and candidate.vote_count > 0:
        score += min(20.0, 4.0 * math.log10(candidate.vote_count + 1))
    overview_length = len((candidate.overview or "").strip())
    if overview_length >= 80:
        score += 4.0
    elif overview_length > 0:
        score += 2.0
    if candidate.poster_path:
        score += 1.0
    return score


def _confident_candidate(
    candidates: list[TmdbCandidate], query_year: int | None
) -> TmdbCandidate | None:
    if not candidates:
        return None
    ranked = _sort_candidates(candidates, query_year)
    best = ranked[0]
    if len(ranked) == 1:
        if query_year is not None and best.year is not None:
            return best if abs(best.year - query_year) <= 1 else None
        return best if _candidate_score(best, None) >= 16.0 else None

    margin = _candidate_score(best, query_year) - _candidate_score(ranked[1], query_year)
    if query_year is not None:
        if best.year is not None and abs(best.year - query_year) > 1:
            return None
        if best.year is None and _candidate_score(best, None) < 16.0:
            return None
        required_margin = 12.0 if best.year is None else 4.0
    else:
        required_margin = 6.0
    return best if margin >= required_margin else None


def decide_match(
    title: str, year: int | None, candidates: list[TmdbCandidate]
) -> MatchDecision:
    """Match exact normalized titles, then rank close duplicates using TMDB evidence.

    Automatic choices require a clear score margin and a plausible release year.
    Close or year-conflicting candidates remain available for manual review.
    """
    query_norm = normalize_title(title)
    if not query_norm:
        return MatchDecision(MatchStatus.UNMATCHED, None, ())

    by_id: dict[int, TmdbCandidate] = {}
    title_matches: list[TmdbCandidate] = []
    for candidate in candidates:
        if candidate.tmdb_id in by_id or not _title_matches(query_norm, candidate):
            continue
        by_id[candidate.tmdb_id] = candidate
        title_matches.append(candidate)

    if not title_matches:
        return MatchDecision(MatchStatus.UNMATCHED, None, ())

    if year is None:
        ordered_candidates = _sort_candidates(title_matches, None)
        confident = _confident_candidate(ordered_candidates, None)
        if confident is not None:
            return MatchDecision(MatchStatus.MATCHED, confident, ())
        ordered = tuple(ordered_candidates)
        return MatchDecision(MatchStatus.AMBIGUOUS, None, ordered)

    in_year_window = [
        candidate
        for candidate in title_matches
        if candidate.year is not None and abs(candidate.year - year) <= 1
    ]
    if len(in_year_window) == 1:
        return MatchDecision(MatchStatus.MATCHED, in_year_window[0], ())
    if len(in_year_window) > 1:
        ordered_candidates = _sort_candidates(in_year_window, year)
        confident = _confident_candidate(ordered_candidates, year)
        if confident is not None:
            return MatchDecision(MatchStatus.MATCHED, confident, ())
        ordered = tuple(ordered_candidates)
        return MatchDecision(MatchStatus.AMBIGUOUS, None, ordered)

    # No candidate survived the strict year window. A strong metadata match can
    # still resolve a candidate with a missing year; conflicting years stay manual.
    ordered_candidates = _sort_candidates(title_matches, year)
    confident = _confident_candidate(ordered_candidates, year)
    if confident is not None:
        return MatchDecision(MatchStatus.MATCHED, confident, ())
    ordered = tuple(ordered_candidates)
    return MatchDecision(MatchStatus.UNMATCHED, None, ordered)
