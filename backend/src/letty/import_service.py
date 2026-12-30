from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from sqlalchemy.orm import Session

from letty.matching import MatchDecision, decide_match
from letty.models import SessionRecord, UserFilm
from letty.normalize import normalize_title
from letty.schemas import (
    ConfirmMatchesIn,
    IgnoreMatchIn,
    MatchCandidateOut,
    MatchCounts,
    MatchItemOut,
    MatchSearchIn,
    UploadRatingsIn,
)
from letty.status import MatchStatus, SessionStatus
from letty.tmdb import TmdbCandidate, TmdbClient

# Session lifecycle:
# created -> queued/matching -> needs_review -> matched -> scoring -> ready
# Any job failure sets status="failed" with a human-readable error.
REVIEW_STATUSES = (MatchStatus.AMBIGUOUS, MatchStatus.UNMATCHED)
# Persist matching progress in batches so a TMDB failure partway through a large
# upload does not discard every decision already made.
_MATCH_COMMIT_BATCH_SIZE = 100


class SessionNotFoundError(LookupError):
    pass


class MatchCorrectionError(ValueError):
    pass


class UploadLimitError(ValueError):
    pass


@dataclass
class _MergedRow:
    title: str
    year: int | None
    normalized_title: str
    rating: float | None = None
    watched: bool = False


def get_session(db: Session, session_id: str) -> SessionRecord:
    session = db.get(SessionRecord, session_id)
    if session is None:
        raise SessionNotFoundError(session_id)
    return session


def _merge_upload(payload: UploadRatingsIn) -> list[_MergedRow]:
    merged: dict[tuple[str, int | None], _MergedRow] = {}

    def entry(title: str, year: int | None) -> _MergedRow:
        norm = normalize_title(title)
        key = (norm, year)
        if key not in merged:
            merged[key] = _MergedRow(title=title, year=year, normalized_title=norm)
        return merged[key]

    for rating_row in payload.ratings:
        item = entry(rating_row.title, rating_row.year)
        item.rating = rating_row.rating
        item.watched = True

    for watched_row in payload.watched:
        entry(watched_row.title, watched_row.year).watched = True

    return list(merged.values())


def compute_counts(session: SessionRecord) -> MatchCounts:
    counts = MatchCounts(total=len(session.films))
    for film in session.films:
        if film.rating is not None:
            counts.rated += 1
        if film.seen:
            counts.seen += 1
        if film.match_status in (MatchStatus.MATCHED, MatchStatus.MANUAL):
            counts.matched += 1
        elif film.match_status == MatchStatus.IGNORED:
            counts.ignored += 1
        elif film.match_status == MatchStatus.AMBIGUOUS:
            counts.ambiguous += 1
        elif film.match_status == MatchStatus.UNMATCHED:
            counts.unmatched += 1
        elif film.match_status == MatchStatus.PENDING:
            counts.pending += 1
    counts.needs_review = counts.ambiguous + counts.unmatched
    return counts


def _candidate_dicts(decision: MatchDecision) -> list[dict[str, object]]:
    return [candidate.to_dict() for candidate in decision.candidates]


def _apply_decision(film: UserFilm, decision: MatchDecision) -> None:
    if decision.status == MatchStatus.MATCHED and decision.matched is not None:
        candidate = decision.matched
        film.match_status = MatchStatus.MATCHED
        film.tmdb_id = candidate.tmdb_id
        film.matched_title = candidate.title
        film.matched_year = candidate.year
        film.match_metadata = candidate.to_dict()
        film.match_candidates = []
    else:
        film.match_status = decision.status
        film.tmdb_id = None
        film.matched_title = None
        film.matched_year = None
        film.match_metadata = {}
        film.match_candidates = _candidate_dicts(decision)


def _apply_candidates(film: UserFilm, candidates: list[TmdbCandidate]) -> None:
    decision = decide_match(film.title, film.year, candidates)
    if decision.status == MatchStatus.UNMATCHED and not decision.candidates:
        film.match_status = MatchStatus.IGNORED
        film.match_candidates = []
        film.match_metadata = {"reason": "no_tmdb_movie_candidates"}
    else:
        _apply_decision(film, decision)


def _merge_duplicate_tmdb_films(session: SessionRecord) -> None:
    """Collapse rows that resolved to the same TMDB ID, as required by the spec."""
    groups: dict[int, list[UserFilm]] = defaultdict(list)
    for film in session.films:
        if film.tmdb_id is not None:
            groups[film.tmdb_id].append(film)

    for group in groups.values():
        if len(group) < 2:
            continue
        # Prefer a rated row as the surviving record, then the oldest row.
        group.sort(key=lambda f: (f.rating is None, f.id))
        primary, duplicates = group[0], group[1:]
        for duplicate in duplicates:
            if primary.rating is None and duplicate.rating is not None:
                primary.rating = duplicate.rating
            primary.watched = primary.watched or duplicate.watched
            primary.seen = primary.seen or duplicate.seen
            if (
                primary.match_status != MatchStatus.MANUAL
                and duplicate.match_status == MatchStatus.MANUAL
            ):
                primary.match_status = MatchStatus.MANUAL
            session.films.remove(duplicate)


def finalize_matching_status(session: SessionRecord) -> None:
    counts = compute_counts(session)
    if counts.total == 0:
        session.status = SessionStatus.MATCHED
    elif counts.pending > 0:
        session.status = SessionStatus.MATCHING
    elif counts.needs_review > 0:
        session.status = SessionStatus.NEEDS_REVIEW
    else:
        session.status = SessionStatus.MATCHED


def store_upload(
    db: Session,
    session: SessionRecord,
    payload: UploadRatingsIn,
    *,
    max_rows: int,
    initial_status: str = SessionStatus.MATCHING,
) -> int:
    """Validate and replace the session's uploaded film set. Does not call TMDB."""
    input_rows = len(payload.ratings) + len(payload.watched)
    if max_rows > 0 and input_rows > max_rows:
        raise UploadLimitError(f"upload exceeds the {max_rows}-row limit")
    rows = _merge_upload(payload)
    if max_rows > 0 and len(rows) > max_rows:
        raise UploadLimitError(f"upload exceeds the {max_rows}-row limit")

    # Re-uploading replaces the previous film set and invalidates old recommendations.
    session.films.clear()
    session.recommendation_runs.clear()
    db.flush()

    for row in rows:
        session.films.append(
            UserFilm(
                title=row.title,
                year=row.year,
                normalized_title=row.normalized_title,
                rating=row.rating,
                watched=row.watched,
                seen=row.watched,
                match_status=MatchStatus.PENDING,
                match_candidates=[],
                match_metadata={},
            )
        )

    session.status = initial_status
    session.error = None
    session.model_version = None
    session.metadata_json = {"upload": {"input_rows": len(rows)}}
    db.commit()
    db.refresh(session)
    return len(rows)


def match_pending_films(
    db: Session, session: SessionRecord, tmdb_client: TmdbClient, *, max_workers: int = 8
) -> MatchCounts:
    """Resolve every pending film, merge duplicate TMDB IDs, and persist the outcome.

    Searches run on a bounded thread pool (TMDB calls are network-bound) with
    results applied in pending-film order on this thread, so DB writes stay
    single-threaded. Identical (title, year) searches are done once, and
    decisions are committed in batches so a mid-run TMDB failure keeps the
    progress already made instead of rolling everything back.
    """
    pending = [film for film in session.films if film.match_status == MatchStatus.PENDING]

    groups: dict[tuple[str, int | None], list[UserFilm]] = {}
    for film in pending:
        groups.setdefault((film.title, film.year), []).append(film)

    applied = 0

    def apply_group(key: tuple[str, int | None], candidates: list[TmdbCandidate]) -> None:
        nonlocal applied
        for film in groups[key]:
            _apply_candidates(film, candidates)
            applied += 1
            if applied % _MATCH_COMMIT_BATCH_SIZE == 0:
                db.commit()

    effective_workers = max(1, min(max_workers, len(groups))) if groups else 1
    if effective_workers == 1:
        for key in groups:
            apply_group(key, tmdb_client.search_movies(key[0], key[1]))
    else:
        executor = ThreadPoolExecutor(
            max_workers=effective_workers, thread_name_prefix="tmdb-search"
        )
        futures = {
            executor.submit(tmdb_client.search_movies, title, year): (title, year)
            for title, year in groups
        }
        try:
            for future, key in futures.items():
                apply_group(key, future.result())
        except BaseException:
            for future in futures:
                future.cancel()
            raise
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    _merge_duplicate_tmdb_films(session)
    finalize_matching_status(session)
    session.error = None
    session.metadata_json = {
        **session.metadata_json,
        "matching": compute_counts(session).model_dump(),
    }
    db.commit()
    db.refresh(session)
    return compute_counts(session)


def mark_failed(db: Session, session_id: str, error: str) -> None:
    session = db.get(SessionRecord, session_id)
    if session is None:
        return
    session.status = SessionStatus.FAILED
    session.error = error[:2000]
    db.commit()


def _ordered_review_items(session: SessionRecord) -> list[MatchItemOut]:
    films = [f for f in session.films if f.match_status in REVIEW_STATUSES]
    films.sort(
        key=lambda f: (
            0 if f.match_status == MatchStatus.AMBIGUOUS else 1,
            0 if f.rating is not None else 1,
            -(f.rating or 0.0),
            f.normalized_title,
            f.year or 0,
        )
    )
    return [
        MatchItemOut(
            film_id=film.id,
            title=film.title,
            year=film.year,
            rating=film.rating,
            status=film.match_status,
            candidates=[MatchCandidateOut.model_validate(c) for c in film.match_candidates],
        )
        for film in films
    ]


def review_items(session: SessionRecord) -> list[MatchItemOut]:
    return _ordered_review_items(session)


def unsupported_items(session: SessionRecord) -> list[MatchItemOut]:
    films = [
        film
        for film in session.films
        if film.match_status == MatchStatus.IGNORED
        and film.match_metadata.get("reason") == "no_tmdb_movie_candidates"
    ]
    films.sort(key=lambda film: (film.normalized_title, film.year or 0))
    return [
        MatchItemOut(
            film_id=film.id,
            title=film.title,
            year=film.year,
            rating=film.rating,
            status=film.match_status,
            candidates=[],
        )
        for film in films
    ]


def search_review_candidates(
    db: Session,
    session: SessionRecord,
    payload: MatchSearchIn,
    tmdb_client: TmdbClient,
) -> MatchCounts:
    film = next((item for item in session.films if item.id == payload.film_id), None)
    if film is None:
        raise MatchCorrectionError(
            f"film {payload.film_id} does not belong to this session"
        )
    if film.match_status not in REVIEW_STATUSES:
        raise MatchCorrectionError(
            f"film {payload.film_id} is not awaiting review "
            f"(status: {film.match_status})"
        )

    candidates = tmdb_client.search_movies(payload.query, film.year)
    film.match_candidates = [candidate.to_dict() for candidate in candidates]
    db.commit()
    db.refresh(session)
    return compute_counts(session)


def ignore_review_film(
    db: Session,
    session: SessionRecord,
    payload: IgnoreMatchIn,
) -> MatchCounts:
    film = next((item for item in session.films if item.id == payload.film_id), None)
    if film is None:
        raise MatchCorrectionError(
            f"film {payload.film_id} does not belong to this session"
        )
    if film.match_status not in REVIEW_STATUSES:
        raise MatchCorrectionError(
            f"film {payload.film_id} is not awaiting review "
            f"(status: {film.match_status})"
        )

    film.match_status = MatchStatus.IGNORED
    film.match_candidates = []
    film.match_metadata = {}
    finalize_matching_status(session)
    session.error = None
    session.metadata_json = {
        **session.metadata_json,
        "matching": compute_counts(session).model_dump(),
    }
    db.commit()
    db.refresh(session)
    return compute_counts(session)


def confirm_matches(
    db: Session, session: SessionRecord, payload: ConfirmMatchesIn
) -> MatchCounts:
    films_by_id = {film.id: film for film in session.films}
    selected: dict[int, UserFilm] = {}

    # Validate everything before mutating so a bad row cannot leave a partial correction.
    for correction in payload.corrections:
        film = films_by_id.get(correction.film_id)
        if film is None:
            raise MatchCorrectionError(
                f"film {correction.film_id} does not belong to this session"
            )
        if film.match_status not in REVIEW_STATUSES:
            raise MatchCorrectionError(
                f"film {correction.film_id} is not awaiting review "
                f"(status: {film.match_status})"
            )
        candidate = next(
            (
                c
                for c in film.match_candidates
                if isinstance(c, dict) and c.get("tmdb_id") == correction.tmdb_id
            ),
            None,
        )
        if candidate is None:
            raise MatchCorrectionError(
                f"TMDB id {correction.tmdb_id} is not one of the candidates for "
                f"film {correction.film_id}; search/refresh is required"
            )
        selected[film.id] = film

    for correction in payload.corrections:
        film = selected[correction.film_id]
        candidate = next(
            c for c in film.match_candidates if isinstance(c, dict)
            and c.get("tmdb_id") == correction.tmdb_id
        )
        film.match_status = MatchStatus.MANUAL
        film.tmdb_id = int(correction.tmdb_id)
        film.matched_title = str(candidate.get("title") or film.title)
        matched_year = candidate.get("year")
        film.matched_year = int(matched_year) if isinstance(matched_year, int) else None
        film.match_metadata = {**candidate, "confirmed": "manual"}
        # Keep candidates so a later correction within the same snapshot remains possible.

    _merge_duplicate_tmdb_films(session)
    finalize_matching_status(session)
    session.error = None
    session.metadata_json = {
        **session.metadata_json,
        "matching": compute_counts(session).model_dump(),
    }
    db.commit()
    db.refresh(session)
    return compute_counts(session)


def clear_recommendation_history(session: SessionRecord) -> None:
    session.recommendation_runs.clear()
