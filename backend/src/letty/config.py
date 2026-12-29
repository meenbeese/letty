from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

MAX_TMDB_CACHE_DAYS = 180


class Settings(BaseSettings):
    """Runtime configuration. Every field can be set with a LETTY_* env var."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_prefix="LETTY_",
        extra="ignore",
        case_sensitive=False,
    )

    environment: str = "development"
    database_url: str = "sqlite:///./letty.db"
    queue_mode: Literal["inline", "rq"] = "inline"
    redis_url: str = "redis://localhost:6379/0"

    # v3 API key or v4 read access token. Bearer token wins if both are set.
    tmdb_api_key: str | None = None
    tmdb_bearer_token: str | None = None
    tmdb_base_url: str = "https://api.themoviedb.org/3"
    # Bounded parallelism for TMDB title searches during matching (1 = sequential).
    tmdb_search_concurrency: int = 8
    tmdb_cache_days: int = MAX_TMDB_CACHE_DAYS

    artifact_dir: Path = Path("./artifacts")
    artifact_store: Literal["filesystem", "s3"] = "filesystem"
    artifact_s3_bucket: str | None = None
    artifact_s3_prefix: str = "artifacts"
    artifact_s3_endpoint_url: str | None = None
    artifact_s3_region: str | None = None
    cors_origins: str = "http://localhost:3000"
    max_upload_rows: int = 10_000

    @field_validator("tmdb_search_concurrency")
    @classmethod
    def _valid_tmdb_search_concurrency(cls, value: int) -> int:
        if not 1 <= value <= 32:
            raise ValueError("tmdb_search_concurrency must be between 1 and 32")
        return value

    @field_validator("tmdb_cache_days")
    @classmethod
    def _valid_tmdb_cache_days(cls, value: int) -> int:
        if not 1 <= value <= MAX_TMDB_CACHE_DAYS:
            raise ValueError(
                f"tmdb_cache_days must be between 1 and {MAX_TMDB_CACHE_DAYS}"
            )
        return value

    @field_validator("tmdb_api_key", "tmdb_bearer_token", mode="before")
    @classmethod
    def _empty_secret_is_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
