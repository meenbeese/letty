"""Immutable S3-compatible object storage for versioned artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, Protocol

import boto3
from botocore.exceptions import ClientError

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
from letty.artifacts.store import sha256_hex


class S3Client(Protocol):
    def get_object(self, **kwargs: Any) -> Any: ...

    def put_object(self, **kwargs: Any) -> Any: ...

    def delete_object(self, **kwargs: Any) -> Any: ...

    def delete_objects(self, **kwargs: Any) -> Any: ...

    def head_object(self, **kwargs: Any) -> Any: ...

    def list_objects_v2(self, **kwargs: Any) -> Any: ...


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


def _require_aware_utc(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ArtifactValidationError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


class S3ArtifactStore:
    """Publish-once artifact store backed by S3 or an S3-compatible object service.

    Objects use ``<prefix>/<kind>/<version>/<payload path>`` and
    ``<prefix>/<kind>/<version>/manifest.json`` layouts.
    """

    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "artifacts",
        client: S3Client | None = None,
        endpoint_url: str | None = None,
        region_name: str | None = None,
    ) -> None:
        if not isinstance(bucket, str) or not bucket.strip():
            raise ArtifactValidationError("bucket must be a non-empty string")
        cleaned_prefix = prefix.strip().strip("/")
        if "\x00" in cleaned_prefix or "\\" in cleaned_prefix or ".." in cleaned_prefix:
            raise ArtifactValidationError("object prefix contains an invalid path segment")
        self.bucket = bucket
        self.prefix = cleaned_prefix
        self._client = client or boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=region_name,
        )

    def _kind_prefix(self, kind: str) -> str:
        parts = [self.prefix, kind] if self.prefix else [kind]
        return "/".join(parts).rstrip("/") + "/"

    def _object_key(self, kind: str, version: str, path: str) -> str:
        return f"{self._kind_prefix(kind)}{version}/{path}"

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
            try:
                path = validate_artifact_path(raw_path)
            except ValueError as exc:
                raise ArtifactValidationError(str(exc)) from exc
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

    @staticmethod
    def _validate_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
        if metadata is None:
            return {}
        if not isinstance(metadata, Mapping):
            raise ArtifactValidationError("artifact metadata must be a mapping")
        import json

        result = dict(metadata)
        try:
            json.dumps(result, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ArtifactValidationError(
                f"artifact metadata must be JSON-serializable: {exc}"
            ) from exc
        return result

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
        payloads = self._normalise_payloads(files, media_types)
        metadata_dict = self._validate_metadata(metadata)

        manifest = ArtifactManifest(
            kind=kind,
            version=version,
            created_at=created,
            expires_at=expires,
            files=tuple(
                ArtifactFile(
                    path=path,
                    sha256=sha256_hex(data),
                    size_bytes=len(data),
                    media_type=media_type,
                )
                for path, data, media_type in payloads
            ),
            metadata=metadata_dict,
        )
        manifest_key = self._object_key(kind, version, MANIFEST_FILENAME)
        if self._object_exists(manifest_key):
            raise ArtifactAlreadyExistsError(
                f"artifact {kind!r} version {version!r} already exists and is immutable"
            )

        try:
            for path, data, media_type in payloads:
                self._client.put_object(
                    Bucket=self.bucket,
                    Key=self._object_key(kind, version, path),
                    Body=data,
                    ContentType=media_type,
                )
            self._client.put_object(
                Bucket=self.bucket,
                Key=manifest_key,
                Body=dump_manifest(manifest).encode("utf-8"),
                ContentType="application/json",
                IfNoneMatch="*",
            )
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in {"412", "409", "PreconditionFailed"}:
                raise ArtifactAlreadyExistsError(
                    f"artifact {kind!r} version {version!r} already exists and is immutable"
                ) from exc
            raise ArtifactError(
                f"could not publish artifact {kind!r} {version!r}: {exc}"
            ) from exc
        except Exception as exc:
            raise ArtifactError(
                f"could not publish artifact {kind!r} {version!r}: {exc}"
            ) from exc
        return manifest

    def _object_exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket, Key=key)
            return True
        except (KeyError, LookupError):
            return False
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
                return False
            raise ArtifactError(f"could not inspect object {key!r}: {exc}") from exc
        except Exception as exc:
            raise ArtifactError(f"could not inspect object {key!r}: {exc}") from exc

    def _get_bytes(self, key: str, *, missing_label: str) -> bytes:
        try:
            response = self._client.get_object(Bucket=self.bucket, Key=key)
            body = response["Body"]
            data = body.read()
            return bytes(data)
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
                raise ArtifactNotFoundError(missing_label) from exc
            raise ArtifactError(f"could not read object {key!r}: {exc}") from exc
        except KeyError as exc:
            raise ArtifactIntegrityError(f"object {key!r} returned no body") from exc
        except Exception as exc:
            raise ArtifactError(f"could not read object {key!r}: {exc}") from exc

    def get_manifest(self, kind: str, version: str) -> ArtifactManifest:
        kind = _require_kind(kind)
        version = _require_version(version)
        key = self._object_key(kind, version, MANIFEST_FILENAME)
        data = self._get_bytes(
            key,
            missing_label=f"artifact {kind!r} version {version!r} was not found",
        )
        try:
            text = data.decode("utf-8")
            manifest = load_manifest_text(text)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ArtifactIntegrityError(
                f"artifact {kind!r} {version!r} has an invalid manifest: {exc}"
            ) from exc
        if manifest.kind != kind or manifest.version != version:
            raise ArtifactIntegrityError(
                f"manifest identity {manifest.kind!r}/{manifest.version!r} does not match "
                f"storage location {kind!r}/{version!r}"
            )
        return manifest

    def list_manifests(self, kind: str) -> list[ArtifactManifest]:
        kind = _require_kind(kind)
        prefix = self._kind_prefix(kind)
        manifests: list[ArtifactManifest] = []
        continuation: str | None = None
        while True:
            kwargs: dict[str, Any] = {
                "Bucket": self.bucket,
                "Prefix": prefix,
            }
            if continuation is not None:
                kwargs["ContinuationToken"] = continuation
            try:
                response = self._client.list_objects_v2(**kwargs)
            except Exception as exc:
                raise ArtifactError(
                    f"could not list artifact kind {kind!r}: {exc}"
                ) from exc
            for item in response.get("Contents", []):
                key = item.get("Key")
                if not isinstance(key, str) or not key.startswith(prefix):
                    continue
                suffix = key[len(prefix):]
                parts = suffix.split("/", 1)
                if len(parts) != 2 or parts[1] != MANIFEST_FILENAME:
                    continue
                version = parts[0]
                if is_valid_version(version):
                    manifests.append(self.get_manifest(kind, version))
            if not response.get("IsTruncated"):
                break
            continuation = response.get("NextContinuationToken")
            if not isinstance(continuation, str):
                break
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
        kind = _require_kind(kind)
        version = _require_version(version)
        try:
            path = validate_artifact_path(path)
        except ValueError as exc:
            raise ArtifactValidationError(str(exc)) from exc
        manifest = self.get_manifest(kind, version)
        entry = next(
            (item for item in manifest.files if item.path == path),
            None,
        )
        if entry is None:
            raise ArtifactNotFoundError(
                f"file {path!r} is not listed in artifact {kind!r} {version!r}"
            )
        data = self._get_bytes(
            self._object_key(kind, version, path),
            missing_label=f"payload file {path!r} is missing from artifact {kind!r} {version!r}",
        )
        if verify:
            self._verify_entry(entry, data)
        return data

    def verify(self, kind: str, version: str) -> ArtifactManifest:
        kind = _require_kind(kind)
        version = _require_version(version)
        manifest = self.get_manifest(kind, version)
        expected = {MANIFEST_FILENAME, *(entry.path for entry in manifest.files)}
        actual: set[str] = set()
        prefix = f"{self._kind_prefix(kind)}{version}/"
        continuation: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": prefix}
            if continuation is not None:
                kwargs["ContinuationToken"] = continuation
            response = self._client.list_objects_v2(**kwargs)
            for item in response.get("Contents", []):
                key = item.get("Key")
                if isinstance(key, str) and key.startswith(prefix):
                    actual.add(key[len(prefix):])
            if not response.get("IsTruncated"):
                break
            continuation = response.get("NextContinuationToken")
            if not isinstance(continuation, str):
                break
        unexpected = sorted(actual - expected)
        if unexpected:
            raise ArtifactIntegrityError(
                f"artifact {kind!r} {version!r} contains unlisted files: "
                + ", ".join(unexpected[:5])
            )
        for entry in manifest.files:
            data = self._get_bytes(
                self._object_key(kind, version, entry.path),
                missing_label=(
                    f"payload file {entry.path!r} is missing from artifact "
                    f"{kind!r} {version!r}"
                ),
            )
            self._verify_entry(entry, data)
        return manifest

    def delete(self, kind: str, version: str) -> bool:
        """Delete all objects for one artifact version, returning whether any existed."""
        kind = _require_kind(kind)
        version = _require_version(version)
        prefix = f"{self._kind_prefix(kind)}{version}/"
        keys: list[str] = []
        continuation: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": prefix}
            if continuation is not None:
                kwargs["ContinuationToken"] = continuation
            try:
                response = self._client.list_objects_v2(**kwargs)
            except Exception as exc:
                raise ArtifactError(
                    f"could not list objects for artifact {kind!r} {version!r}: {exc}"
                ) from exc
            for item in response.get("Contents", []):
                key = item.get("Key")
                if isinstance(key, str) and key.startswith(prefix):
                    keys.append(key)
            if not response.get("IsTruncated"):
                break
            continuation = response.get("NextContinuationToken")
            if not isinstance(continuation, str):
                break
        if not keys:
            return False
        try:
            for start in range(0, len(keys), 1000):
                batch = keys[start:start + 1000]
                response = self._client.delete_objects(
                    Bucket=self.bucket,
                    Delete={"Objects": [{"Key": key} for key in batch], "Quiet": True},
                )
                errors = response.get("Errors") if isinstance(response, dict) else None
                if isinstance(errors, list) and errors:
                    raise ArtifactError(
                        f"could not delete artifact {kind!r} {version!r}: {errors[0]}"
                    )
        except ArtifactError:
            raise
        except Exception as exc:
            raise ArtifactError(
                f"could not delete artifact {kind!r} {version!r}: {exc}"
            ) from exc
        return True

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


ObjectStorageArtifactStore = S3ArtifactStore
