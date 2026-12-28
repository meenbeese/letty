"""Immutable, versioned artifact storage with a local filesystem adapter."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import ValidationError

from letty.artifacts.errors import (
    ArtifactAlreadyExistsError,
    ArtifactError,
    ArtifactExpiredError,
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    ArtifactValidationError,
)
from letty.artifacts.manifest import (
    MANIFEST_FILENAME,
    ArtifactFile,
    ArtifactManifest,
    dump_manifest,
    is_valid_kind,
    is_valid_version,
    load_manifest_text,
    validate_artifact_path,
)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _require_aware_utc(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ArtifactValidationError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


def _require_kind(kind: str) -> str:
    if not isinstance(kind, str) or not is_valid_kind(kind):
        raise ArtifactValidationError(
            "artifact kind must match ^[a-z][a-z0-9_]{0,63}$"
        )
    return kind


def _require_version(version: str) -> str:
    if not isinstance(version, str) or not is_valid_version(version):
        raise ArtifactValidationError(
            "artifact version must be a safe single path segment matching "
            "^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ and must not contain '..'"
        )
    return version


def _require_artifact_path(path: str) -> str:
    try:
        return validate_artifact_path(path)
    except ValueError as exc:
        raise ArtifactValidationError(str(exc)) from exc


@runtime_checkable
class ArtifactStore(Protocol):
    """Storage interface. An object-storage adapter can implement the same methods later."""

    def publish(
        self,
        *,
        kind: str,
        version: str,
        files: Mapping[str, bytes],
        metadata: Mapping[str, Any] | None = None,
        media_types: Mapping[str, str] | None = None,
        created_at: datetime | None = None,
        expires_at: datetime | None = None,
    ) -> ArtifactManifest: ...

    def get_manifest(self, kind: str, version: str) -> ArtifactManifest: ...

    def list_manifests(self, kind: str) -> list[ArtifactManifest]: ...

    def resolve(
        self,
        kind: str,
        *,
        now: datetime | None = None,
        allow_expired: bool = False,
    ) -> ArtifactManifest: ...

    def read_bytes(
        self,
        kind: str,
        version: str,
        path: str,
        *,
        verify: bool = True,
    ) -> bytes: ...

    def verify(self, kind: str, version: str) -> ArtifactManifest: ...

    def delete(self, kind: str, version: str) -> bool: ...


class FileSystemArtifactStore:
    """Publish-once artifact store rooted at a local directory.

    Layout::

        <root>/<kind>/<version>/manifest.json
        <root>/<kind>/<version>/<payload files...>
        <root>/.staging/<random>/            # transient; renamed into place atomically

    Artifacts are immutable: publishing an existing ``(kind, version)`` is rejected. Every
    payload file is checksummed in the manifest. ``resolve`` returns the newest unexpired
    version, while direct lookups by version remain possible for diagnostics and migration.
    """

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root).expanduser().resolve()
        self._staging_root = self._root / ".staging"

    @property
    def root(self) -> Path:
        return self._root

    def publish(
        self,
        *,
        kind: str,
        version: str,
        files: Mapping[str, bytes],
        metadata: Mapping[str, Any] | None = None,
        media_types: Mapping[str, str] | None = None,
        created_at: datetime | None = None,
        expires_at: datetime | None = None,
    ) -> ArtifactManifest:
        kind = _require_kind(kind)
        version = _require_version(version)
        if not files:
            raise ArtifactValidationError("an artifact must contain at least one payload file")

        created = (
            datetime.now(UTC)
            if created_at is None
            else _require_aware_utc(created_at, field_name="created_at")
        )
        expires = (
            None
            if expires_at is None
            else _require_aware_utc(expires_at, field_name="expires_at")
        )
        metadata_dict = self._validate_metadata(metadata)
        payloads = self._normalise_payloads(files, media_types)

        try:
            entries = tuple(
                ArtifactFile(
                    path=path,
                    sha256=sha256_hex(data),
                    size_bytes=len(data),
                    media_type=media_type,
                )
                for path, data, media_type in payloads
            )
            manifest = ArtifactManifest(
                kind=kind,
                version=version,
                created_at=created,
                expires_at=expires,
                files=entries,
                metadata=metadata_dict,
            )
            manifest_text = dump_manifest(manifest)
        except ValidationError as exc:
            raise ArtifactValidationError(str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise ArtifactValidationError(f"manifest is not JSON-serializable: {exc}") from exc

        target = self._root / kind / version
        if target.exists():
            raise ArtifactAlreadyExistsError(
                f"artifact {kind!r} version {version!r} already exists and is immutable"
            )

        staging = self._staging_root / uuid.uuid4().hex
        try:
            staging.mkdir(parents=True)
            for path, data, _media_type in payloads:
                destination = staging / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
            (staging / MANIFEST_FILENAME).write_text(manifest_text, encoding="utf-8")

            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise ArtifactAlreadyExistsError(
                    f"artifact {kind!r} version {version!r} already exists and is immutable"
                )
            try:
                os.replace(staging, target)
            except OSError as exc:
                if target.exists():
                    raise ArtifactAlreadyExistsError(
                        f"artifact {kind!r} version {version!r} already exists and is immutable"
                    ) from exc
                raise ArtifactError(
                    f"could not publish artifact {kind!r} {version!r}: {exc}"
                ) from exc
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

        return manifest

    def get_manifest(self, kind: str, version: str) -> ArtifactManifest:
        kind = _require_kind(kind)
        version = _require_version(version)
        artifact_dir = self._root / kind / version
        if not artifact_dir.is_dir():
            raise ArtifactNotFoundError(f"artifact {kind!r} version {version!r} was not found")
        manifest = self._read_manifest_file(artifact_dir, kind=kind, version=version)
        return manifest

    def list_manifests(self, kind: str) -> list[ArtifactManifest]:
        kind = _require_kind(kind)
        kind_dir = self._root / kind
        if not kind_dir.exists():
            return []
        if not kind_dir.is_dir():
            raise ArtifactIntegrityError(f"artifact kind path {kind_dir} is not a directory")

        manifests: list[ArtifactManifest] = []
        for child in sorted(kind_dir.iterdir(), key=lambda path: path.name):
            if child.name.startswith(".") or not child.is_dir():
                continue
            version = _require_version(child.name)
            manifests.append(self._read_manifest_file(child, kind=kind, version=version))
        manifests.sort(key=lambda item: (item.created_at, item.version), reverse=True)
        return manifests

    def resolve(
        self,
        kind: str,
        *,
        now: datetime | None = None,
        allow_expired: bool = False,
    ) -> ArtifactManifest:
        manifests = self.list_manifests(kind)
        if not manifests:
            raise ArtifactNotFoundError(f"no versions exist for artifact kind {kind!r}")
        current = (
            datetime.now(UTC)
            if now is None
            else _require_aware_utc(now, field_name="now")
        )
        if allow_expired:
            return manifests[0]
        for manifest in manifests:
            if not manifest.is_expired(current):
                return manifest
        raise ArtifactExpiredError(
            f"all {len(manifests)} version(s) of artifact kind {kind!r} are expired at "
            f"{current.isoformat()}"
        )

    def read_bytes(
        self,
        kind: str,
        version: str,
        path: str,
        *,
        verify: bool = True,
    ) -> bytes:
        manifest = self.get_manifest(kind, version)
        entry = self._find_entry(manifest, path)
        disk_path = self._payload_path(manifest, entry.path)
        if not disk_path.is_file():
            raise ArtifactIntegrityError(
                f"payload file {entry.path!r} is missing from artifact "
                f"{manifest.kind!r} {manifest.version!r}"
            )
        try:
            data = disk_path.read_bytes()
        except OSError as exc:
            raise ArtifactIntegrityError(
                f"could not read payload file {entry.path!r}: {exc}"
            ) from exc
        if verify:
            self._verify_entry(entry, data)
        return data

    def delete(self, kind: str, version: str) -> bool:
        """Delete an artifact version, returning whether it existed.

        Used by retention jobs for expired or superseded artifacts. Published artifacts stay
        immutable while present; deleting is an explicit retention action.
        """
        kind = _require_kind(kind)
        version = _require_version(version)
        artifact_dir = self._artifact_dir(kind, version)
        root = self._root.resolve()
        if artifact_dir.exists():
            resolved = artifact_dir.resolve()
            if resolved.parent != (root / kind).resolve() or resolved.parent.parent != root:
                raise ArtifactValidationError("artifact path escapes the artifact root")
            if not resolved.is_dir():
                raise ArtifactIntegrityError(
                    f"artifact {kind!r} version {version!r} is not a directory"
                )
            try:
                shutil.rmtree(resolved)
            except OSError as exc:
                raise ArtifactError(
                    f"could not delete artifact {kind!r} version {version!r}: {exc}"
                ) from exc
            return True
        return False

    def verify(self, kind: str, version: str) -> ArtifactManifest:
        manifest = self.get_manifest(kind, version)
        artifact_dir = self._root / manifest.kind / manifest.version

        for entry in manifest.files:
            disk_path = self._payload_path(manifest, entry.path)
            if not disk_path.is_file():
                raise ArtifactIntegrityError(
                    f"payload file {entry.path!r} is missing from artifact "
                    f"{manifest.kind!r} {manifest.version!r}"
                )
            try:
                data = disk_path.read_bytes()
            except OSError as exc:
                raise ArtifactIntegrityError(
                    f"could not read payload file {entry.path!r}: {exc}"
                ) from exc
            self._verify_entry(entry, data)

        expected = {MANIFEST_FILENAME, *(entry.path for entry in manifest.files)}
        actual = {
            path.relative_to(artifact_dir).as_posix()
            for path in artifact_dir.rglob("*")
            if path.is_file() or path.is_symlink()
        }
        unexpected = sorted(actual - expected)
        if unexpected:
            raise ArtifactIntegrityError(
                f"artifact {manifest.kind!r} {manifest.version!r} contains unlisted files: "
                + ", ".join(unexpected[:5])
            )
        return manifest

    @staticmethod
    def _validate_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
        if metadata is None:
            return {}
        if not isinstance(metadata, Mapping):
            raise ArtifactValidationError("artifact metadata must be a mapping")
        result = dict(metadata)
        try:
            json.dumps(result, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ArtifactValidationError(
                f"artifact metadata must be JSON-serializable: {exc}"
            ) from exc
        return result

    @staticmethod
    def _normalise_payloads(
        files: Mapping[str, bytes],
        media_types: Mapping[str, str] | None,
    ) -> list[tuple[str, bytes, str]]:
        if not isinstance(files, Mapping):
            raise ArtifactValidationError("artifact files must be a mapping")
        media = dict(media_types or {})
        for path in media:
            if path not in files:
                raise ArtifactValidationError(
                    f"media type given for unknown payload file {path!r}"
                )
        payloads: list[tuple[str, bytes, str]] = []
        for raw_path in sorted(files, key=lambda item: str(item)):
            if not isinstance(raw_path, str):
                raise ArtifactValidationError("artifact file paths must be strings")
            path = _require_artifact_path(raw_path)
            data = files[raw_path]
            if not isinstance(data, bytes | bytearray | memoryview):
                raise ArtifactValidationError(f"payload for {path!r} must be bytes")
            media_type = media.get(path, "application/octet-stream")
            if not isinstance(media_type, str) or not media_type.strip():
                raise ArtifactValidationError(f"invalid media type for {path!r}")
            payloads.append((path, bytes(data), media_type.strip()))
        if not payloads:
            raise ArtifactValidationError("an artifact must contain at least one payload file")
        return payloads

    def _artifact_dir(self, kind: str, version: str) -> Path:
        return self._root / kind / version

    def _read_manifest_file(
        self, artifact_dir: Path, *, kind: str, version: str
    ) -> ArtifactManifest:
        manifest_path = artifact_dir / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise ArtifactIntegrityError(
                f"artifact {kind!r} {version!r} is missing {MANIFEST_FILENAME}"
            )
        try:
            text = manifest_path.read_text(encoding="utf-8")
            manifest = load_manifest_text(text)
        except (OSError, ValueError) as exc:
            raise ArtifactIntegrityError(
                f"artifact {kind!r} {version!r} has an invalid manifest: {exc}"
            ) from exc
        if manifest.kind != kind or manifest.version != version:
            raise ArtifactIntegrityError(
                f"manifest identity {manifest.kind!r}/{manifest.version!r} does not match "
                f"storage location {kind!r}/{version!r}"
            )
        return manifest

    @staticmethod
    def _find_entry(manifest: ArtifactManifest, path: str) -> ArtifactFile:
        path = _require_artifact_path(path)
        for entry in manifest.files:
            if entry.path == path:
                return entry
        raise ArtifactNotFoundError(
            f"file {path!r} is not listed in artifact {manifest.kind!r} {manifest.version!r}"
        )

    def _payload_path(self, manifest: ArtifactManifest, path: str) -> Path:
        artifact_dir = self._artifact_dir(manifest.kind, manifest.version)
        resolved_dir = artifact_dir.resolve()
        payload = (artifact_dir / path).resolve()
        if not payload.is_relative_to(resolved_dir):
            raise ArtifactIntegrityError(
                f"payload path {path!r} escapes artifact directory {artifact_dir}"
            )
        return payload

    @staticmethod
    def _verify_entry(entry: ArtifactFile, data: bytes) -> None:
        if len(data) != entry.size_bytes:
            raise ArtifactIntegrityError(
                f"size mismatch for {entry.path!r}: expected {entry.size_bytes}, got {len(data)}"
            )
        digest = sha256_hex(data)
        if digest != entry.sha256:
            raise ArtifactIntegrityError(
                f"checksum mismatch for {entry.path!r}: expected {entry.sha256}, got {digest}"
            )
