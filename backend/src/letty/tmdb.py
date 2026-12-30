from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol

import httpx2

from letty.config import Settings

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
TmdbAuthMode = Literal["bearer", "api_key"]


class TmdbError(RuntimeError):
    """Base class for TMDB failures."""


class TmdbNotConfiguredError(TmdbError):
    """Raised when no TMDB API token has been configured."""


class TmdbUpstreamError(TmdbError):
    """Raised when TMDB is unreachable or returns an unexpected response."""


class TmdbNotFoundError(TmdbUpstreamError):
    """Raised when TMDB no longer has the requested resource."""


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


@dataclass(frozen=True)
class TmdbMovieDetails:
    """Feature-bearing metadata parsed from a TMDB movie-details response."""

    tmdb_id: int
    title: str
    original_title: str | None = None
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


def _optional_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _named_values(value: object, *, unwrap_key: str | None = None) -> tuple[str, ...]:
    if isinstance(value, dict) and unwrap_key is not None:
        value = value.get(unwrap_key)
    if not isinstance(value, list):
        return ()
    names: list[str] = []
    seen: set[str] = set()
    for item in value:
        raw_name = item.get("name") if isinstance(item, dict) else item
        name = _optional_text(raw_name)
        if name is not None and name not in seen:
            seen.add(name)
            names.append(name)
    return tuple(names)


def _parse_credits(payload: dict[str, Any]) -> tuple[str | None, tuple[str, ...]]:
    credits = payload.get("credits")
    if not isinstance(credits, dict):
        return None, ()
    director: str | None = None
    crew = credits.get("crew")
    if isinstance(crew, list):
        for member in crew:
            if not isinstance(member, dict) or member.get("job") != "Director":
                continue
            director = _optional_text(member.get("name"))
            if director is not None:
                break
    cast_names: list[str] = []
    seen: set[str] = set()
    cast = credits.get("cast")
    if isinstance(cast, list):
        for member in cast:
            if not isinstance(member, dict):
                continue
            name = _optional_text(member.get("name"))
            if name is not None and name not in seen:
                seen.add(name)
                cast_names.append(name)
                if len(cast_names) >= 5:
                    break
    return director, tuple(cast_names)


def _parse_certification(payload: dict[str, Any]) -> str | None:
    release_dates = payload.get("release_dates")
    if not isinstance(release_dates, dict):
        return None
    results = release_dates.get("results")
    if not isinstance(results, list):
        return None
    ratings: list[tuple[str, str]] = []
    for country in results:
        if not isinstance(country, dict):
            continue
        iso = country.get("iso_3166_1")
        country_code = iso.strip().upper() if isinstance(iso, str) else ""
        releases = country.get("release_dates")
        if not isinstance(releases, list):
            continue
        for release in releases:
            if not isinstance(release, dict):
                continue
            certification = _optional_text(release.get("certification"))
            if certification is not None:
                ratings.append((country_code, certification.upper()))
    for country_code, rating in ratings:
        if country_code == "US":
            return rating
    return ratings[0][1] if ratings else None


def movie_details_from_payload(payload: dict[str, Any]) -> TmdbMovieDetails:
    tmdb_id = payload.get("id")
    if isinstance(tmdb_id, bool) or not isinstance(tmdb_id, int) or tmdb_id <= 0:
        raise TmdbUpstreamError("TMDB movie details payload has an invalid id")
    title = _optional_text(payload.get("title"))
    if title is None:
        raise TmdbUpstreamError(f"TMDB movie details for {tmdb_id} has no title")

    collection_payload = payload.get("belongs_to_collection")
    collection = (
        _optional_text(collection_payload.get("name"))
        if isinstance(collection_payload, dict)
        else None
    )
    runtime_value = payload.get("runtime")
    runtime = None
    if (
        not isinstance(runtime_value, bool)
        and isinstance(runtime_value, int | float)
        and math.isfinite(runtime_value)
        and runtime_value > 0
    ):
        runtime = int(runtime_value)
    vote_average_value = payload.get("vote_average")
    vote_average = None
    if (
        not isinstance(vote_average_value, bool)
        and isinstance(vote_average_value, int | float)
        and math.isfinite(vote_average_value)
    ):
        vote_average = float(vote_average_value)
    vote_count_value = payload.get("vote_count")
    vote_count = None
    if (
        not isinstance(vote_count_value, bool)
        and isinstance(vote_count_value, int)
        and vote_count_value >= 0
    ):
        vote_count = vote_count_value
    original_language = _optional_text(payload.get("original_language"))
    director, top_cast = _parse_credits(payload)
    return TmdbMovieDetails(
        tmdb_id=tmdb_id,
        title=title,
        original_title=_optional_text(payload.get("original_title")),
        year=_year_from_release_date(payload.get("release_date")),
        genres=_named_values(payload.get("genres")),
        keywords=_named_values(payload.get("keywords"), unwrap_key="keywords"),
        director=director,
        top_cast=top_cast,
        collection=collection,
        runtime=runtime,
        original_language=original_language.lower() if original_language is not None else None,
        certification=_parse_certification(payload),
        vote_average=vote_average,
        vote_count=vote_count,
        poster_path=_optional_text(payload.get("poster_path")),
        overview=_optional_text(payload.get("overview")),
    )


def _require_tmdb_id(tmdb_id: int) -> int:
    if isinstance(tmdb_id, bool) or not isinstance(tmdb_id, int) or tmdb_id <= 0:
        raise ValueError("tmdb_id must be a positive integer")
    return tmdb_id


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
    """Small TMDB v3 client for matching and offline catalogue builds.

    Supports either a v3 ``api_key`` query parameter (``auth_mode="api_key"``) or a v4
    read access token sent as a bearer header (``auth_mode="bearer"``).
    Candidate snapshots are persisted per session so the review UI does not re-query TMDB.
    """

    def __init__(
        self,
        credential: str | None,
        *,
        auth_mode: TmdbAuthMode = "bearer",
        base_url: str = "https://api.themoviedb.org/3",
        timeout: float = 10.0,
        max_attempts: int = 3,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        if auth_mode not in {"bearer", "api_key"}:
            raise ValueError("auth_mode must be 'bearer' or 'api_key'")
        if not credential or not credential.strip():
            raise TmdbNotConfiguredError(
                "TMDB is not configured. Set LETTY_TMDB_API_KEY or "
                "LETTY_TMDB_BEARER_TOKEN on the API."
            )
        self._credential = credential.strip()
        self._auth_mode: TmdbAuthMode = auth_mode
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._transport = transport
        # One shared client for the life of this instance: creating a fresh
        # httpx2.Client per request paid a new connection/TLS handshake (and
        # pool) for every TMDB call. Shared clients are safe for concurrent
        # use and keep connections alive between requests.
        self._shared_client: httpx2.Client | None = None
        self._client_lock = threading.Lock()

    @property
    def auth_mode(self) -> TmdbAuthMode:
        return self._auth_mode

    def _redact(self, text: str) -> str:
        return text.replace(self._credential, "***")

    def _auth_params(self, **params: Any) -> dict[str, Any]:
        if self._auth_mode == "api_key":
            params["api_key"] = self._credential
        return params

    def _client(self) -> httpx2.Client:
        client = self._shared_client
        if client is None:
            with self._client_lock:
                client = self._shared_client
                if client is None:
                    headers = {"Accept": "application/json"}
                    if self._auth_mode == "bearer":
                        headers["Authorization"] = f"Bearer {self._credential}"
                    client = httpx2.Client(
                        base_url=self._base_url,
                        timeout=self._timeout,
                        transport=self._transport,
                        headers=headers,
                    )
                    self._shared_client = client
        return client

    def close(self) -> None:
        """Release the shared client's connection pool. Safe to call repeatedly."""
        with self._client_lock:
            client = self._shared_client
            self._shared_client = None
        if client is not None:
            client.close()

    def search_movies(self, title: str, year: int | None) -> list[TmdbCandidate]:
        # Deliberately do NOT send TMDB's exact `year` filter: the matcher allows ±1 year.
        params = self._auth_params(
            query=title,
            include_adult="false",
            language="en-US",
            page=1,
        )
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

    def discover_movie_ids(
        self, vote_floor: int = 50, *, max_pages: int | None = None
    ) -> list[int]:
        if isinstance(vote_floor, bool) or not isinstance(vote_floor, int) or vote_floor < 0:
            raise ValueError("vote_floor must be an integer >= 0")
        if max_pages is not None and (
            isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1
        ):
            raise ValueError("max_pages must be a positive integer or None")
        # TMDB discover only serves the first 500 pages.
        last_page = 500 if max_pages is None else min(max_pages, 500)
        ids: list[int] = []
        seen: set[int] = set()
        page = 1
        while page <= last_page:
            params = self._auth_params(
                sort_by="popularity.desc",
                include_adult="false",
                language="en-US",
                page=page,
            )
            params["vote_count.gte"] = str(vote_floor)
            payload = self._get("/discover/movie", params=params)
            results = payload.get("results")
            if not isinstance(results, list):
                raise TmdbUpstreamError("TMDB discover returned no results array")
            for item in results:
                if not isinstance(item, dict):
                    continue
                tmdb_id = item.get("id")
                if (
                    isinstance(tmdb_id, int)
                    and not isinstance(tmdb_id, bool)
                    and tmdb_id > 0
                    and tmdb_id not in seen
                ):
                    seen.add(tmdb_id)
                    ids.append(tmdb_id)
            total_pages = payload.get("total_pages")
            if (
                not results
                or not isinstance(total_pages, int)
                or isinstance(total_pages, bool)
                or page >= min(total_pages, 500)
            ):
                break
            page += 1
        return ids

    def movie_details(self, tmdb_id: int) -> TmdbMovieDetails:
        tmdb_id = _require_tmdb_id(tmdb_id)
        payload = self._get(
            f"/movie/{tmdb_id}",
            params=self._auth_params(
                language="en-US",
                append_to_response="credits,keywords,release_dates",
            ),
        )
        return movie_details_from_payload(payload)

    def _related_movie_ids(self, tmdb_id: int, endpoint: str) -> list[int]:
        tmdb_id = _require_tmdb_id(tmdb_id)
        payload = self._get(
            f"/movie/{tmdb_id}/{endpoint}",
            params=self._auth_params(language="en-US", page=1),
        )
        results = payload.get("results")
        if not isinstance(results, list):
            raise TmdbUpstreamError(f"TMDB {endpoint} returned no results array")
        ids: list[int] = []
        seen: set[int] = set()
        for item in results:
            if not isinstance(item, dict):
                continue
            related_id = item.get("id")
            if (
                isinstance(related_id, int)
                and not isinstance(related_id, bool)
                and related_id > 0
                and related_id not in seen
            ):
                seen.add(related_id)
                ids.append(related_id)
        return ids

    def similar_movie_ids(self, tmdb_id: int) -> list[int]:
        return self._related_movie_ids(tmdb_id, "similar")

    def recommendation_movie_ids(self, tmdb_id: int) -> list[int]:
        return self._related_movie_ids(tmdb_id, "recommendations")

    def _get(self, path: str, *, params: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        # Shared client is intentionally not closed here; it lives as long as
        # this LiveTmdbClient (see close()).
        client = self._client()
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = client.get(path, params=params)
            except httpx2.HTTPError as exc:
                last_error = exc
                if attempt < self._max_attempts:
                    time.sleep(0.25 * 2 ** (attempt - 1))
                    continue
                raise TmdbUpstreamError(
                    f"TMDB request failed: {self._redact(str(exc))}"
                ) from exc

            if response.status_code in RETRYABLE_STATUS:
                if attempt < self._max_attempts:
                    retry_after = response.headers.get("Retry-After")
                    delay = _retry_delay(retry_after, attempt)
                    time.sleep(delay)
                    continue
                raise TmdbUpstreamError(
                    f"TMDB request failed with status {response.status_code}"
                )
            if response.status_code == 404:
                raise TmdbNotFoundError(f"TMDB resource not found: {path}")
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
        raise TmdbUpstreamError(f"TMDB request failed: {self._redact(str(last_error))}")


def _retry_delay(retry_after: str | None, attempt: int) -> float:
    if retry_after is not None:
        try:
            # Honour TMDB's Retry-After (bounded) instead of retrying into a rate limit,
            # which matters more now that matching searches run concurrently.
            return float(min(max(float(retry_after), 0.0), 30.0))
        except ValueError:
            pass
    return float(0.25 * 2 ** (attempt - 1))


def build_tmdb_client(settings: Settings) -> LiveTmdbClient | None:
    """Build a client from a v4 bearer token (preferred when both are set) or a v3 API key."""
    try:
        if settings.tmdb_bearer_token:
            return LiveTmdbClient(
                settings.tmdb_bearer_token,
                auth_mode="bearer",
                base_url=settings.tmdb_base_url,
            )
        if settings.tmdb_api_key:
            return LiveTmdbClient(
                settings.tmdb_api_key,
                auth_mode="api_key",
                base_url=settings.tmdb_base_url,
            )
    except TmdbNotConfiguredError:
        return None
    return None
