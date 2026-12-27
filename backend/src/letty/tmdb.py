from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import httpx

from letty.config import Settings

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class TmdbError(RuntimeError):
    """Base class for TMDB failures."""


class TmdbNotConfiguredError(TmdbError):
    """Raised when no TMDB API token has been configured."""


class TmdbUpstreamError(TmdbError):
    """Raised when TMDB is unreachable or returns an unexpected response."""


@dataclass(frozen=True)
class TmdbCandidate:
    tmdb_id: int
    title: str
    original_title: str | None = None
    year: int | None = None
    overview: str | None = None
    poster_path: str | None = None
    vote_average: float | None = None
    vote_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _year_from_release_date(value: object) -> int | None:
    if not isinstance(value, str) or len(value) < 4:
        return None
    prefix = value[:4]
    if not prefix.isdigit():
        return None
    return int(prefix)


def candidate_from_tmdb(payload: dict[str, Any]) -> TmdbCandidate | None:
    tmdb_id = payload.get("id")
    title = payload.get("title")
    if not isinstance(tmdb_id, int) or not isinstance(title, str) or not title.strip():
        return None
    original_title = payload.get("original_title")
    overview = payload.get("overview")
    poster_path = payload.get("poster_path")
    vote_average = payload.get("vote_average")
    vote_count = payload.get("vote_count")
    return TmdbCandidate(
        tmdb_id=tmdb_id,
        title=title.strip(),
        original_title=original_title.strip()
        if isinstance(original_title, str) and original_title.strip()
        else None,
        year=_year_from_release_date(payload.get("release_date")),
        # Keep picker payloads small; they are persisted as a review snapshot.
        overview=overview[:600] if isinstance(overview, str) and overview else None,
        poster_path=poster_path if isinstance(poster_path, str) else None,
        vote_average=float(vote_average) if isinstance(vote_average, int | float) else None,
        vote_count=int(vote_count) if isinstance(vote_count, int) else None,
    )


class TmdbClient(Protocol):
    def search_movies(self, title: str, year: int | None) -> list[TmdbCandidate]: ...


class LiveTmdbClient:
    """Small TMDB v3 client. Only search is needed for matching.

    Candidate snapshots are persisted per session so the review UI does not re-query TMDB.
    Catalogue/feature builders will get their own versioned artifact pipeline.
    """

    def __init__(
        self,
        bearer_token: str | None,
        *,
        base_url: str = "https://api.themoviedb.org/3",
        timeout: float = 10.0,
        max_attempts: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not bearer_token or not bearer_token.strip():
            raise TmdbNotConfiguredError(
                "TMDB is not configured. Set LETTY_TMDB_BEARER_TOKEN on the API."
            )
        self._bearer_token = bearer_token.strip()
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._transport = transport

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self._base_url,
            timeout=self._timeout,
            transport=self._transport,
            headers={
                "Authorization": f"Bearer {self._bearer_token}",
                "Accept": "application/json",
            },
        )

    def search_movies(self, title: str, year: int | None) -> list[TmdbCandidate]:
        # Deliberately do NOT send TMDB's exact `year` filter: the matcher allows ±1 year.
        params: dict[str, Any] = {
            "query": title,
            "include_adult": "false",
            "language": "en-US",
            "page": 1,
        }
        payload = self._get("/search/movie", params=params)
        results = payload.get("results")
        if not isinstance(results, list):
            raise TmdbUpstreamError("TMDB search returned no results array")
        candidates: list[TmdbCandidate] = []
        seen: set[int] = set()
        for item in results:
            if not isinstance(item, dict):
                continue
            candidate = candidate_from_tmdb(item)
            if candidate is not None and candidate.tmdb_id not in seen:
                seen.add(candidate.tmdb_id)
                candidates.append(candidate)
        return candidates

    def _get(self, path: str, *, params: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        with self._client() as client:
            for attempt in range(1, self._max_attempts + 1):
                try:
                    response = client.get(path, params=params)
                except httpx.HTTPError as exc:
                    last_error = exc
                    if attempt < self._max_attempts:
                        time.sleep(0.25 * 2 ** (attempt - 1))
                        continue
                    raise TmdbUpstreamError(f"TMDB request failed: {exc}") from exc

                if response.status_code in RETRYABLE_STATUS:
                    if attempt < self._max_attempts:
                        retry_after = response.headers.get("Retry-After")
                        delay = _retry_delay(retry_after, attempt)
                        time.sleep(delay)
                        continue
                    raise TmdbUpstreamError(
                        f"TMDB request failed with status {response.status_code}"
                    )
                if response.status_code >= 400:
                    raise TmdbUpstreamError(
                        f"TMDB request failed with status {response.status_code}"
                    )
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise TmdbUpstreamError("TMDB returned invalid JSON") from exc
                if not isinstance(payload, dict):
                    raise TmdbUpstreamError("TMDB returned an unexpected payload")
                return payload
        raise TmdbUpstreamError(f"TMDB request failed: {last_error}")


def _retry_delay(retry_after: str | None, attempt: int) -> float:
    if retry_after is not None:
        try:
            return float(min(max(float(retry_after), 0.0), 2.0))
        except ValueError:
            pass
    return float(0.25 * 2 ** (attempt - 1))


def build_tmdb_client(settings: Settings) -> LiveTmdbClient | None:
    if not settings.tmdb_bearer_token:
        return None
    try:
        return LiveTmdbClient(
            settings.tmdb_bearer_token,
            base_url=settings.tmdb_base_url,
        )
    except TmdbNotConfiguredError:
        return None
