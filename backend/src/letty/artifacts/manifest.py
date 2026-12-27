"""Versioned artifact manifest schema and canonical JSON encoding."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MANIFEST_SCHEMA_VERSION: Literal["artifact-manifest-v1"] = "artifact-manifest-v1"
MANIFEST_FILENAME = "manifest.json"
KIND_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"
# No path separators, and the validator rejects ".." so versions are safe path segments.
VERSION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"
MAX_FILE_PATH_LENGTH = 512
MAX_MEDIA_TYPE_LENGTH = 127

_KIND_RE = re.compile(KIND_PATTERN)
_VERSION_RE = re.compile(VERSION_PATTERN)


def is_valid_kind(value: str) -> bool:
    return bool(_KIND_RE.fullmatch(value))


def is_valid_version(value: str) -> bool:
    return ".." not in value and bool(_VERSION_RE.fullmatch(value))


def validate_artifact_path(path: str) -> str:
    """Validate a relative POSIX payload path. Returns the path unchanged."""
    if not path:
        raise ValueError("artifact file path must not be empty")
    if len(path) > MAX_FILE_PATH_LENGTH:
        raise ValueError(f"artifact file path exceeds {MAX_FILE_PATH_LENGTH} characters")
    if path != path.strip():
        raise ValueError("artifact file path must not have leading or trailing whitespace")
    if "\\" in path or path.startswith("/") or "\x00" in path:
        raise ValueError("artifact file path must be a relative POSIX path")
    segments = path.split("/")
    if any(segment in {"", ".", ".."} for segment in segments):
        raise ValueError("artifact file path must not contain empty, '.' or '..' segments")
    if path == MANIFEST_FILENAME:
        raise ValueError(f"{MANIFEST_FILENAME!r} is reserved for the artifact manifest")
    return path


def _as_utc(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


class ArtifactFile(BaseModel):
    """One immutable payload file recorded in a manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(min_length=1, max_length=MAX_FILE_PATH_LENGTH)
    sha256: str = Field(pattern=SHA256_PATTERN)
    size_bytes: int = Field(ge=0)
    media_type: str = Field(
        default="application/octet-stream", min_length=1, max_length=MAX_MEDIA_TYPE_LENGTH
    )

    @field_validator("path")
    @classmethod
    def _valid_path(cls, value: str) -> str:
        return validate_artifact_path(value)

    @field_validator("media_type")
    @classmethod
    def _valid_media_type(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("media_type must not be blank")
        if cleaned != value:
            raise ValueError("media_type must not have leading or trailing whitespace")
        return cleaned


class ArtifactManifest(BaseModel):
    """Self-describing metadata for one immutable artifact version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["artifact-manifest-v1"] = MANIFEST_SCHEMA_VERSION
    kind: str = Field(pattern=KIND_PATTERN)
    version: str = Field(pattern=VERSION_PATTERN)
    created_at: datetime
    expires_at: datetime | None = None
    files: tuple[ArtifactFile, ...] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("version")
    @classmethod
    def _safe_version(cls, value: str) -> str:
        if ".." in value:
            raise ValueError("version must not contain '..'")
        return value

    @field_validator("created_at")
    @classmethod
    def _created_utc(cls, value: datetime) -> datetime:
        return _as_utc(value, field_name="created_at")

    @field_validator("expires_at")
    @classmethod
    def _expires_utc(cls, value: datetime | None) -> datetime | None:
        return None if value is None else _as_utc(value, field_name="expires_at")

    @model_validator(mode="after")
    def _consistent(self) -> ArtifactManifest:
        if self.expires_at is not None and self.expires_at <= self.created_at:
            raise ValueError("expires_at must be later than created_at")
        paths = [entry.path for entry in self.files]
        if len(paths) != len(set(paths)):
            raise ValueError("manifest contains duplicate file paths")
        return self

    def is_expired(self, now: datetime | None = None) -> bool:
        """True when ``now`` is at or after ``expires_at``. No expiry means never expired."""
        if self.expires_at is None:
            return False
        current = datetime.now(UTC) if now is None else _as_utc(now, field_name="now")
        return current >= self.expires_at


def dump_manifest(manifest: ArtifactManifest) -> str:
    """Canonical, deterministic JSON for on-disk manifests."""
    payload = manifest.model_dump(mode="json")
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"manifest JSON must not contain {value}")


def load_manifest_text(text: str) -> ArtifactManifest:
    """Parse manifest JSON. Raises ValueError on malformed JSON or schema violations."""
    try:
        payload = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"manifest is not valid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ValueError("manifest JSON must be an object")
    return ArtifactManifest.model_validate(payload)
