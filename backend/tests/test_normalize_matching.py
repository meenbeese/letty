from __future__ import annotations

import pytest

from letty.matching import decide_match
from letty.normalize import normalize_title
from letty.tmdb import TmdbCandidate


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Léon: The Professional", "leon the professional"),
        ("Fast & Furious", "fast and furious"),
        ("Spider-Man", "spider man"),
        ("  WALL·E  ", "wall e"),
        ("Amélie", "amelie"),
        ("千と千尋の神隠し", "千と千尋の神隠し"),
        ("Don't Look Up", "don t look up"),
    ],
)
def test_normalize_title(raw: str, expected: str) -> None:
    assert normalize_title(raw) == expected


def _candidate(tmdb_id: int, title: str, year: int | None, *, original: str | None = None, votes: int = 100) -> TmdbCandidate:
    return TmdbCandidate(
        tmdb_id=tmdb_id,
        title=title,
        original_title=original,
        year=year,
        vote_count=votes,
    )


def test_unique_title_and_year_matches_within_one_year() -> None:
    decision = decide_match("Dune", 2021, [_candidate(1, "Dune", 2020), _candidate(2, "Dune", 1984)])
    assert decision.status == "matched"
    assert decision.matched is not None
    assert decision.matched.tmdb_id == 1
    assert decision.candidates == ()


def test_original_title_is_equivalent() -> None:
    decision = decide_match("Léon", 1994, [_candidate(1, "The Professional", 1994, original="Léon")])
    assert decision.status == "matched"
    assert decision.matched is not None
    assert decision.matched.tmdb_id == 1


def test_multiple_in_window_candidates_are_ambiguous_and_never_guessed() -> None:
    candidates = [_candidate(1, "Dune", 2021, votes=10), _candidate(2, "Dune", 2022, votes=5000)]
    decision = decide_match("Dune", 2021, candidates)
    assert decision.status == "ambiguous"
    assert decision.matched is None
    # Ordered by year distance, then popularity, for a useful picker.
    assert [c.tmdb_id for c in decision.candidates] == [1, 2]


def test_year_outside_window_is_unmatched_but_candidate_is_kept_for_manual_pick() -> None:
    decision = decide_match("Heat", 1995, [_candidate(3, "Heat", 1986)])
    assert decision.status == "unmatched"
    assert decision.matched is None
    assert [c.tmdb_id for c in decision.candidates] == [3]


def test_missing_year_never_auto_matches() -> None:
    decision = decide_match("Inception", None, [_candidate(1, "Inception", 2010)])
    assert decision.status == "ambiguous"
    assert decision.matched is None


def test_missing_candidate_year_cannot_verify_year_window() -> None:
    decision = decide_match("Inception", 2010, [_candidate(1, "Inception", None)])
    assert decision.status == "unmatched"
    assert [c.tmdb_id for c in decision.candidates] == [1]


def test_title_punctuation_and_articles_are_not_fuzzy_matched() -> None:
    # "Heat" must not match "The Heat"; fuzzy/substring matching is deliberately absent.
    decision = decide_match("Heat", 1995, [_candidate(9, "The Heat", 1995)])
    assert decision.status == "unmatched"
    assert decision.candidates == ()


def test_no_title_match_is_unmatched_with_no_candidates() -> None:
    decision = decide_match("Nonexistent Film", 2020, [_candidate(1, "Something Else", 2020)])
    assert decision.status == "unmatched"
    assert decision.candidates == ()


def test_duplicate_search_results_are_deduplicated_by_tmdb_id() -> None:
    duplicate = _candidate(1, "Dune", 2021)
    decision = decide_match("Dune", 2021, [duplicate, duplicate])
    assert decision.status == "matched"
    assert decision.matched is not None
    assert decision.matched.tmdb_id == 1
