from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError
from pydantic import ValidationError

from letty.artifacts import (
    MANIFEST_FILENAME,
    MANIFEST_SCHEMA_VERSION,
    ArtifactAlreadyExistsError,
    ArtifactExpiredError,
    ArtifactFile,
    ArtifactIntegrityError,
    ArtifactManifest,
    ArtifactNotFoundError,
    ArtifactStore,
    ArtifactValidationError,
    FileSystemArtifactStore,
    S3ArtifactStore,
    dump_manifest,
    load_manifest_text,
    sha256_hex,
)

CREATED = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
EXPIRES = CREATED + timedelta(days=180)


@pytest.fixture
def store(tmp_path: Path) -> FileSystemArtifactStore:
    return FileSystemArtifactStore(tmp_path / "artifacts")


def _publish(
    store: FileSystemArtifactStore,
    *,
    kind: str = "film_catalogue",
    version: str = "v1",
    files: dict[str, bytes] | None = None,
    **overrides: Any,
) -> ArtifactManifest:
    params: dict[str, Any] = {
        "kind": kind,
        "version": version,
        "files": files if files is not None else {"films.json": b'{"films":[]}'},
        "metadata": {"source": "tmdb", "film_count": 0},
        "created_at": CREATED,
        "expires_at": EXPIRES,
    }
    params.update(overrides)
    return store.publish(**params)


def _staging_entries(store: FileSystemArtifactStore) -> list[Path]:
    staging = store.root / ".staging"
    return list(staging.iterdir()) if staging.exists() else []


def test_publish_roundtrip_layout_and_checksums(store: FileSystemArtifactStore) -> None:
    assert isinstance(store, ArtifactStore)
    files = {
        "matrix/rows.bin": b"\x00\x01\x02",
        "films.json": b'{"films":[{"tmdb_id":1}]}',
    }
    manifest = _publish(
        store,
        version="2026.01.01",
        files=files,
        metadata={"source": "tmdb", "film_count": 1},
        media_types={"films.json": "application/json"},
        expires_at=EXPIRES,
    )

    assert manifest.schema_version == MANIFEST_SCHEMA_VERSION
    assert manifest.kind == "film_catalogue"
    assert manifest.version == "2026.01.01"
    assert manifest.created_at == CREATED
    assert manifest.expires_at == EXPIRES
    assert manifest.metadata == {"source": "tmdb", "film_count": 1}
    # Files are always recorded in deterministic path order.
    assert [entry.path for entry in manifest.files] == ["films.json", "matrix/rows.bin"]
    assert manifest.files[0].sha256 == sha256_hex(files["films.json"])
    assert manifest.files[0].size_bytes == len(files["films.json"])
    assert manifest.files[0].media_type == "application/json"
    assert manifest.files[1].media_type == "application/octet-stream"

    artifact_dir = store.root / "film_catalogue" / "2026.01.01"
    assert artifact_dir.is_dir()
    manifest_file = artifact_dir / MANIFEST_FILENAME
    assert manifest_file.read_text(encoding="utf-8") == dump_manifest(manifest)
    assert (artifact_dir / "matrix" / "rows.bin").read_bytes() == files["matrix/rows.bin"]
    assert _staging_entries(store) == []

    reopened = FileSystemArtifactStore(store.root)
    assert reopened.get_manifest("film_catalogue", "2026.01.01") == manifest
    assert reopened.read_bytes("film_catalogue", "2026.01.01", "films.json") == files["films.json"]
    assert reopened.read_bytes("film_catalogue", "2026.01.01", "matrix/rows.bin") == b"\x00\x01\x02"
    assert reopened.verify("film_catalogue", "2026.01.01") == manifest


def test_manifest_json_is_canonical_and_parseable(store: FileSystemArtifactStore) -> None:
    manifest = _publish(store, metadata={"z": 1, "a": ["x", 2]})
    raw = (store.root / "film_catalogue" / "v1" / MANIFEST_FILENAME).read_text(encoding="utf-8")
    payload = json.loads(raw)
    assert raw.endswith("\n")
    assert payload["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert payload["files"][0]["path"] == "films.json"
    assert load_manifest_text(raw) == manifest
    assert dump_manifest(manifest) == raw


def test_publishing_existing_version_is_rejected_and_preserves_content(
    store: FileSystemArtifactStore,
) -> None:
    first = _publish(store, files={"data.bin": b"original"})
    with pytest.raises(ArtifactAlreadyExistsError):
        _publish(store, files={"data.bin": b"replacement"})
    assert store.get_manifest("film_catalogue", "v1") == first
    assert store.read_bytes("film_catalogue", "v1", "data.bin") == b"original"
    assert _staging_entries(store) == []


def test_list_manifests_orders_newest_first_and_ignores_missing_or_hidden(
    store: FileSystemArtifactStore,
) -> None:
    assert store.list_manifests("film_catalogue") == []
    _publish(store, version="v1", created_at=CREATED, expires_at=EXPIRES)
    _publish(
        store,
        version="v3",
        created_at=CREATED + timedelta(days=2),
        expires_at=EXPIRES + timedelta(days=2),
    )
    _publish(
        store,
        version="v2",
        created_at=CREATED + timedelta(days=1),
        expires_at=EXPIRES + timedelta(days=1),
    )
    (store.root / "film_catalogue" / ".tmp").mkdir()
    (store.root / "film_catalogue" / "notes.txt").write_text("ignore me", encoding="utf-8")

    listed = store.list_manifests("film_catalogue")
    assert [manifest.version for manifest in listed] == ["v3", "v2", "v1"]
    assert all(manifest.kind == "film_catalogue" for manifest in listed)


def test_resolve_picks_newest_unexpired_version(store: FileSystemArtifactStore) -> None:
    base = datetime(2026, 1, 1, tzinfo=UTC)
    _publish(store, version="v1", created_at=base, expires_at=base + timedelta(days=10))
    _publish(
        store,
        version="v2",
        created_at=base + timedelta(days=1),
        expires_at=base + timedelta(days=31),
    )
    _publish(
        store,
        version="v3",
        created_at=base + timedelta(days=2),
        expires_at=base + timedelta(days=20),
    )

    assert store.resolve("film_catalogue", now=base + timedelta(days=5)).version == "v3"
    # v3 has expired; v2 is now the newest active version.
    assert store.resolve("film_catalogue", now=base + timedelta(days=25)).version == "v2"
    # v2 expires at base+31; the boundary itself counts as expired.
    assert store.resolve("film_catalogue", now=base + timedelta(days=30)).version == "v2"
    with pytest.raises(ArtifactExpiredError):
        store.resolve("film_catalogue", now=base + timedelta(days=31))
    with pytest.raises(ArtifactExpiredError):
        store.resolve("film_catalogue", now=base + timedelta(days=90))
    assert (
        store.resolve("film_catalogue", now=base + timedelta(days=90), allow_expired=True).version
        == "v3"
    )


def test_resolve_expiry_boundary_and_no_expiry(store: FileSystemArtifactStore) -> None:
    base = datetime(2026, 1, 1, tzinfo=UTC)
    manifest = _publish(store, version="expiring", created_at=base, expires_at=base + timedelta(hours=1))
    assert store.resolve("film_catalogue", now=base + timedelta(minutes=59, seconds=59)).version == "expiring"
    with pytest.raises(ArtifactExpiredError):
        store.resolve("film_catalogue", now=base + timedelta(hours=1))
    assert manifest.is_expired(base + timedelta(hours=1)) is True
    assert manifest.is_expired(base + timedelta(minutes=59)) is False

    permanent = _publish(store, version="permanent", created_at=base + timedelta(days=1), expires_at=None)
    assert permanent.is_expired(base + timedelta(days=10_000)) is False
    assert store.resolve("film_catalogue", now=base + timedelta(days=10_000)).version == "permanent"


def test_resolve_without_versions_raises_not_found(store: FileSystemArtifactStore) -> None:
    with pytest.raises(ArtifactNotFoundError):
        store.resolve("film_catalogue")
    store.publish(
        kind="other_kind",
        version="v1",
        files={"a.bin": b"a"},
        created_at=CREATED,
    )
    with pytest.raises(ArtifactNotFoundError):
        store.resolve("film_catalogue")
    with pytest.raises(ArtifactNotFoundError):
        store.resolve("missing_kind")


def test_expired_artifact_can_still_be_inspected_by_version(store: FileSystemArtifactStore) -> None:
    manifest = _publish(store, created_at=CREATED, expires_at=CREATED + timedelta(days=1))
    assert manifest.is_expired(CREATED + timedelta(days=2)) is True
    assert store.get_manifest("film_catalogue", "v1") == manifest
    assert store.read_bytes("film_catalogue", "v1", "films.json") == b'{"films":[]}'
    assert store.verify("film_catalogue", "v1") == manifest


def test_verify_and_read_detect_payload_tampering(store: FileSystemArtifactStore) -> None:
    _publish(store, files={"data.bin": b"hello", "nested/meta.json": b"{}"})
    payload_path = store.root / "film_catalogue" / "v1" / "data.bin"
    payload_path.write_bytes(b"HELLO")  # same length, different checksum

    with pytest.raises(ArtifactIntegrityError, match="checksum mismatch"):
        store.read_bytes("film_catalogue", "v1", "data.bin")
    # verify=False exposes raw bytes for diagnostics only.
    assert store.read_bytes("film_catalogue", "v1", "data.bin", verify=False) == b"HELLO"
    with pytest.raises(ArtifactIntegrityError, match="checksum mismatch"):
        store.verify("film_catalogue", "v1")


def test_verify_detects_missing_and_unlisted_files(store: FileSystemArtifactStore) -> None:
    _publish(store, files={"data.bin": b"hello", "other.bin": b"world"})
    artifact_dir = store.root / "film_catalogue" / "v1"

    extra = artifact_dir / "smuggled.txt"
    extra.write_text("not in manifest", encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="unlisted files"):
        store.verify("film_catalogue", "v1")
    extra.unlink()

    (artifact_dir / "other.bin").unlink()
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        store.verify("film_catalogue", "v1")
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        store.read_bytes("film_catalogue", "v1", "other.bin")


def test_corrupt_or_mismatched_manifest_is_integrity_error(store: FileSystemArtifactStore) -> None:
    _publish(store)
    artifact_dir = store.root / "film_catalogue" / "v1"
    manifest_path = artifact_dir / MANIFEST_FILENAME

    original = manifest_path.read_text(encoding="utf-8")
    manifest_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="invalid manifest"):
        store.get_manifest("film_catalogue", "v1")
    with pytest.raises(ArtifactIntegrityError):
        store.list_manifests("film_catalogue")

    schema_broken = json.loads(original)
    del schema_broken["files"]
    manifest_path.write_text(json.dumps(schema_broken), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="invalid manifest"):
        store.get_manifest("film_catalogue", "v1")

    # A structurally valid but edited manifest is caught by full verification.
    checksum_edited = json.loads(original)
    checksum_edited["files"][0]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(checksum_edited), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="checksum mismatch"):
        store.verify("film_catalogue", "v1")

    renamed = json.loads(original)
    renamed["version"] = "v2"
    manifest_path.write_text(json.dumps(renamed), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="does not match storage location"):
        store.get_manifest("film_catalogue", "v1")


def test_missing_manifest_and_unknown_versions(store: FileSystemArtifactStore) -> None:
    with pytest.raises(ArtifactNotFoundError):
        store.get_manifest("film_catalogue", "v1")
    _publish(store)
    with pytest.raises(ArtifactNotFoundError):
        store.get_manifest("film_catalogue", "v2")
    (store.root / "film_catalogue" / "v1" / MANIFEST_FILENAME).unlink()
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        store.get_manifest("film_catalogue", "v1")


def test_read_unknown_file_is_not_found(store: FileSystemArtifactStore) -> None:
    _publish(store)
    with pytest.raises(ArtifactNotFoundError, match="not listed"):
        store.read_bytes("film_catalogue", "v1", "other.bin")


@pytest.mark.parametrize(
    "bad_kind",
    ["", "Film", "film-catalogue", "film catalogue", "1film", "../film", "film/v1", "a" * 65],
)
def test_invalid_kind_is_rejected(store: FileSystemArtifactStore, bad_kind: str) -> None:
    with pytest.raises(ArtifactValidationError):
        _publish(store, kind=bad_kind)
    with pytest.raises(ArtifactValidationError):
        store.list_manifests(bad_kind)
    with pytest.raises(ArtifactValidationError):
        store.get_manifest(bad_kind, "v1")


@pytest.mark.parametrize(
    "bad_version",
    ["", ".", "..", "../v1", "v1/..", "a/b", "a\\b", ".hidden", "v 1", "-v1", "v1..x", "v" * 129],
)
def test_invalid_version_is_rejected(store: FileSystemArtifactStore, bad_version: str) -> None:
    with pytest.raises(ArtifactValidationError):
        _publish(store, version=bad_version)
    with pytest.raises(ArtifactValidationError):
        store.get_manifest("film_catalogue", bad_version)
    with pytest.raises(ArtifactValidationError):
        store.read_bytes("film_catalogue", bad_version, "films.json")


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "/etc/passwd",
        "../secret",
        "a/../b",
        "a//b",
        "a/",
        "a\\b",
        " manifest.json",
        "payload ",
        MANIFEST_FILENAME,
    ],
)
def test_invalid_payload_paths_are_rejected(store: FileSystemArtifactStore, bad_path: str) -> None:
    with pytest.raises(ArtifactValidationError):
        store.publish(
            kind="film_catalogue",
            version="v1",
            files={bad_path: b"x"},
            created_at=CREATED,
        )
    assert not (store.root / "film_catalogue" / "v1").exists()


def test_nested_manifest_json_payload_is_allowed(store: FileSystemArtifactStore) -> None:
    manifest = _publish(store, files={"sub/manifest.json": b"{}"})
    assert manifest.files[0].path == "sub/manifest.json"
    assert store.read_bytes("film_catalogue", "v1", "sub/manifest.json") == b"{}"


def test_publish_validation_errors_leave_no_artifacts_or_staging(
    store: FileSystemArtifactStore,
) -> None:
    bad_calls: list[dict[str, Any]] = [
        {"files": {}},
        {"files": {"a.bin": "not-bytes"}},
        {"files": {"a.bin": b"x"}, "media_types": {"missing.bin": "text/plain"}},
        {"files": {"a.bin": b"x"}, "media_types": {"a.bin": "  "}},
        {"files": {"a.bin": b"x"}, "metadata": {"bad": object()}},
        {"files": {"a.bin": b"x"}, "metadata": {"bad": float("nan")}},
        {"files": {"a.bin": b"x"}, "created_at": datetime(2026, 1, 1)},
        {"files": {"a.bin": b"x"}, "expires_at": datetime(2026, 1, 2)},
        {"files": {"a.bin": b"x"}, "expires_at": CREATED},
        {"files": {"a.bin": b"x"}, "expires_at": CREATED - timedelta(seconds=1)},
    ]
    for bad in bad_calls:
        with pytest.raises(ArtifactValidationError):
            _publish(store, **bad)
    assert not (store.root / "film_catalogue").exists()
    assert _staging_entries(store) == []
    assert store.list_manifests("film_catalogue") == []


def test_resolve_requires_timezone_aware_now(store: FileSystemArtifactStore) -> None:
    _publish(store)
    with pytest.raises(ArtifactValidationError):
        store.resolve("film_catalogue", now=datetime(2026, 1, 2))


def test_manifest_schema_validation() -> None:
    base: dict[str, Any] = {
        "kind": "film_catalogue",
        "version": "v1",
        "created_at": CREATED.isoformat(),
        "expires_at": EXPIRES.isoformat(),
        "files": [{"path": "data.bin", "sha256": "a" * 64, "size_bytes": 1}],
        "metadata": {},
    }
    manifest = ArtifactManifest.model_validate(base)
    assert manifest.created_at == CREATED
    assert manifest.expires_at == EXPIRES

    def invalid(**changes: Any) -> None:
        payload = {**base, **changes}
        with pytest.raises(ValidationError):
            ArtifactManifest.model_validate(payload)

    invalid(schema_version="artifact-manifest-v2")
    invalid(kind="Film Catalogue")
    invalid(version="../v1")
    invalid(created_at="2026-01-01T12:00:00")  # naive
    invalid(expires_at=CREATED.isoformat())
    invalid(files=[])
    invalid(files=[{"path": "data.bin", "sha256": "A" * 64, "size_bytes": 1}])
    invalid(files=[{"path": "data.bin", "sha256": "a" * 64, "size_bytes": -1}])
    invalid(files=[{"path": "../data.bin", "sha256": "a" * 64, "size_bytes": 1}])
    invalid(
        files=[
            {"path": "data.bin", "sha256": "a" * 64, "size_bytes": 1},
            {"path": "data.bin", "sha256": "b" * 64, "size_bytes": 2},
        ]
    )
    invalid(unexpected="field")


def test_manifest_file_model_validation() -> None:
    with pytest.raises(ValidationError):
        ArtifactFile(path="data.bin", sha256="short", size_bytes=1)
    with pytest.raises(ValidationError):
        ArtifactFile(path="data.bin", sha256="a" * 64, size_bytes=1, media_type=" ")
    with pytest.raises(ValidationError):
        ArtifactFile(path="data.bin", sha256="a" * 64, size_bytes=1, media_type=" text/plain")


class FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    @staticmethod
    def _not_found() -> ClientError:
        return ClientError(
            {"Error": {"Code": "NoSuchKey", "Message": "missing"}},
            "HeadObject",
        )

    def head_object(self, **kwargs: Any) -> dict[str, Any]:
        key = kwargs["Key"]
        if key not in self.objects:
            raise self._not_found()
        return {"ContentLength": len(self.objects[key])}

    def put_object(self, **kwargs: Any) -> dict[str, Any]:
        key = kwargs["Key"]
        if kwargs.get("IfNoneMatch") == "*" and key in self.objects:
            raise ClientError(
                {"Error": {"Code": "PreconditionFailed", "Message": "exists"}},
                "PutObject",
            )
        body = kwargs["Body"]
        self.objects[key] = bytes(body)
        return {}

    def get_object(self, **kwargs: Any) -> dict[str, Any]:
        key = kwargs["Key"]
        if key not in self.objects:
            raise self._not_found()
        return {"Body": BytesIO(self.objects[key])}

    def delete_object(self, **kwargs: Any) -> dict[str, Any]:
        self.objects.pop(kwargs["Key"], None)
        return {}

    def delete_objects(self, **kwargs: Any) -> dict[str, Any]:
        for item in kwargs["Delete"]["Objects"]:
            self.objects.pop(item["Key"], None)
        return {}

    def list_objects_v2(self, **kwargs: Any) -> dict[str, Any]:
        prefix = kwargs["Prefix"]
        keys = sorted(key for key in self.objects if key.startswith(prefix))
        start = 0
        token = kwargs.get("ContinuationToken")
        if token is not None:
            start = int(token)
        page = keys[start:start + 100]
        next_start = start + 100
        return {
            "Contents": [{"Key": key} for key in page],
            "IsTruncated": next_start < len(keys),
            "NextContinuationToken": str(next_start) if next_start < len(keys) else None,
        }


def test_s3_artifact_store_roundtrip_resolve_verify_and_immutability() -> None:
    client = FakeS3Client()
    store = S3ArtifactStore("letty-artifacts", prefix="offline", client=client)
    manifest = store.publish(
        kind="film_catalogue",
        version="v1",
        files={"films.json": b'[{"tmdb_id":1}]'},
        metadata={"film_count": 1},
        media_types={"films.json": "application/json"},
        created_at=CREATED,
        expires_at=EXPIRES,
    )

    assert isinstance(store, ArtifactStore)
    assert store.get_manifest("film_catalogue", "v1") == manifest
    assert store.read_bytes("film_catalogue", "v1", "films.json") == b'[{"tmdb_id":1}]'
    assert store.verify("film_catalogue", "v1") == manifest
    assert store.resolve("film_catalogue", now=CREATED + timedelta(days=1)) == manifest
    with pytest.raises(ArtifactAlreadyExistsError):
        store.publish(
            kind="film_catalogue",
            version="v1",
            files={"films.json": b"changed"},
            created_at=CREATED,
            expires_at=EXPIRES,
        )


def test_s3_artifact_store_detects_tampering_and_expiry() -> None:
    client = FakeS3Client()
    store = S3ArtifactStore("letty-artifacts", client=client)
    store.publish(
        kind="film_catalogue",
        version="v1",
        files={"films.json": b'[{"tmdb_id":1}]'},
        created_at=CREATED,
        expires_at=EXPIRES,
    )
    client.objects["artifacts/film_catalogue/v1/films.json"] = b"tampered"
    with pytest.raises(ArtifactIntegrityError):
        store.verify("film_catalogue", "v1")
    with pytest.raises(ArtifactExpiredError):
        store.resolve("film_catalogue", now=EXPIRES)


def test_load_manifest_rejects_invalid_json_values() -> None:
    with pytest.raises(ValueError):
        load_manifest_text("[]")
    with pytest.raises(ValueError):
        load_manifest_text("not json")
    with pytest.raises(ValueError, match="must not contain NaN"):
        load_manifest_text('{"metadata": {"score": NaN}}')
    with pytest.raises(ValueError, match="must not contain Infinity"):
        load_manifest_text('{"metadata": {"score": Infinity}}')


def test_filesystem_store_delete_removes_version_and_reports_missing(
    store: FileSystemArtifactStore,
) -> None:
    _publish(store, version="v1")
    assert store.delete("film_catalogue", "v1") is True
    assert store.delete("film_catalogue", "v1") is False
    with pytest.raises(ArtifactNotFoundError):
        store.get_manifest("film_catalogue", "v1")
    with pytest.raises(ArtifactValidationError):
        store.delete("../bad", "v1")


def test_s3_store_delete_removes_all_version_objects() -> None:
    client = FakeS3Client()
    store = S3ArtifactStore("letty-artifacts", prefix="offline", client=client)
    store.publish(
        kind="film_catalogue",
        version="v1",
        files={"films.json": b"{}", "edges.json": b"[]"},
        created_at=CREATED,
        expires_at=EXPIRES,
    )
    assert store.delete("film_catalogue", "v1") is True
    assert client.objects == {}
    assert store.delete("film_catalogue", "v1") is False
