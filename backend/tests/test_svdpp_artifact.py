from __future__ import annotations

import io
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from letty.artifacts import (
    ArtifactAlreadyExistsError,
    ArtifactExpiredError,
    ArtifactIntegrityError,
    FileSystemArtifactStore,
)
from letty.cf import (
    CF_ARTIFACT_KIND,
    CF_SCHEMA_VERSION,
    DEFAULT_FACTORS,
    FACTORS_FILENAME,
    ITEMS_FILENAME,
    ITEMS_SCHEMA_VERSION,
    MovieLensDataError,
    MovieLensDataset,
    SvdppConfig,
    SvdppTrainingError,
    build_svdpp_item_factors_artifact,
    default_svdpp_version,
    load_movielens_dataset,
    load_movielens_files,
    load_svdpp_item_factors,
    publish_svdpp_item_factors,
    train_svdpp,
)

CREATED = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
LOAD_NOW = CREATED + timedelta(days=1)
FAST_CONFIG = SvdppConfig(
    factors=8,
    epochs=20,
    learning_rate=0.01,
    regularization=0.02,
    bias_regularization=0.02,
    seed=7,
)


def _write_files(
    root: Path,
    *,
    ratings: str,
    links: str,
    ratings_name: str = "ratings.csv",
    links_name: str = "links.csv",
) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    ratings_path = root / ratings_name
    links_path = root / links_name
    ratings_path.write_text(ratings, encoding="utf-8")
    links_path.write_text(links, encoding="utf-8")
    return ratings_path, links_path


def _synthetic_dataset_dir(root: Path) -> Path:
    rng = np.random.default_rng(0)
    n_users = 8
    n_items = 12
    true_user = rng.normal(0.0, 0.8, n_users)
    true_item = rng.normal(0.0, 0.5, n_items)
    rating_lines = ["userId,movieId,rating,timestamp"]
    for user in range(1, n_users + 1):
        for movie in range(1, n_items + 1):
            raw = 3.2 + true_user[user - 1] + true_item[movie - 1] + rng.normal(0.0, 0.25)
            rating = float(np.clip(round(raw * 2.0) / 2.0, 0.5, 5.0))
            rating_lines.append(f"{user},{movie},{rating},{1_600_000_000 + user}")
        # This movie is linked without a TMDB ID and must be ignored by training.
        rating_lines.append(f"{user},99,5.0,1600000000")
    link_lines = ["movieId,imdbId,tmdbId"]
    for movie in range(1, n_items + 1):
        link_lines.append(f"{movie},tt{movie:07d},{1000 + movie}")
    link_lines.append("99,tt0000099,")
    (root / "ratings.csv").write_text("\n".join(rating_lines) + "\n", encoding="utf-8")
    (root / "links.csv").write_text("\n".join(link_lines) + "\n", encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _synthetic_dataset_dir(tmp_path_factory.mktemp("movielens"))


@pytest.fixture(scope="module")
def dataset(dataset_dir: Path) -> MovieLensDataset:
    return load_movielens_dataset(dataset_dir)


@pytest.fixture
def store(tmp_path: Path) -> FileSystemArtifactStore:
    return FileSystemArtifactStore(tmp_path / "artifacts")


def _baseline_rmse(ratings: np.ndarray) -> float:
    return float(np.sqrt(np.mean((ratings - float(np.mean(ratings))) ** 2)))


def test_load_movielens_directory_parses_ratings_and_links(
    dataset: MovieLensDataset, dataset_dir: Path, tmp_path: Path
) -> None:
    assert dataset.user_ids.shape == (8 * 13,)
    assert dataset.movie_ids.shape == (8 * 13,)
    assert dataset.ratings.shape == (8 * 13,)
    assert dataset.user_ids.dtype == np.int64
    assert dataset.movie_ids.dtype == np.int64
    assert dataset.ratings.dtype == np.float64

    assert dataset.user_ids[0] == 1
    assert dataset.movie_ids[0] == 1
    assert dataset.ratings[0] == pytest.approx(3.0, abs=0.5)
    assert set(dataset.links) == set(range(1, 13))
    assert dataset.links[1] == 1001
    assert dataset.links[12] == 1012
    assert 99 not in dataset.links
    # Unmapped movies stay in the parsed ratings; training filters them later.
    assert np.any(dataset.movie_ids == 99)

    by_files = load_movielens_files(dataset_dir / "ratings.csv", dataset_dir / "links.csv")
    assert np.array_equal(by_files.user_ids, dataset.user_ids)
    assert np.array_equal(by_files.movie_ids, dataset.movie_ids)
    assert np.array_equal(by_files.ratings, dataset.ratings)
    assert by_files.links == dataset.links

    # A UTF-8 BOM, missing trailing tmdbId values, and an optional timestamp are accepted.
    bom_dir = tmp_path / "bom"
    bom_dir.mkdir()
    (bom_dir / "ratings.csv").write_text(
        "\ufeffuserId,movieId,rating\n2,5,4.5\n", encoding="utf-8"
    )
    (bom_dir / "links.csv").write_text(
        "movieId,imdbId,tmdbId\n5,tt1,500\n6,tt2,\n7,tt3,nan\n", encoding="utf-8"
    )
    loaded = load_movielens_dataset(bom_dir)
    assert loaded.user_ids.tolist() == [2]
    assert loaded.movie_ids.tolist() == [5]
    assert loaded.ratings.tolist() == [4.5]
    assert dict(loaded.links) == {5: 500}


@pytest.mark.parametrize(
    ("ratings", "links", "message"),
    [
        ("", "movieId,tmdbId\n1,10\n", "no header"),
        ("userId,movieId\n1,2\n", "movieId,tmdbId\n1,10\n", "missing required columns"),
        (
            "userId,movieId,rating,extra\n1,2,4.5,x\n",
            "movieId,tmdbId\n2,20\n",
            "unexpected columns",
        ),
        (
            "userId,movieId,rating\n0,2,4.5\n",
            "movieId,tmdbId\n2,20\n",
            "positive integer",
        ),
        (
            "userId,movieId,rating\n1,2,abc\n",
            "movieId,tmdbId\n2,20\n",
            "rating must be a number",
        ),
        (
            "userId,movieId,rating\n1,2,5.5\n",
            "movieId,tmdbId\n2,20\n",
            "between 0.5 and 5.0",
        ),
        (
            "userId,movieId,rating\n1,2,nan\n",
            "movieId,tmdbId\n2,20\n",
            "between 0.5 and 5.0",
        ),
        (
            "userId,movieId,rating\n1,2,4.0\n1,2,5.0\n",
            "movieId,tmdbId\n2,20\n",
            "duplicate",
        ),
        (
            "userId,movieId,rating\n1,2,4.0\n",
            "movieId,tmdbId\n2,20\n2,21\n",
            "duplicate movieId",
        ),
        (
            "userId,movieId,rating\n1,2,4.0\n",
            "movieId,tmdbId\n2,-1\n",
            "positive integer",
        ),
        (
            "userId,movieId,rating\n1,2,4.0\n",
            "movieId,tmdbId,extra\n2,20,x\n",
            "unexpected columns",
        ),
        (
            "userId,movieId,rating\n1,2,4.0,extra\n",
            "movieId,tmdbId\n2,20\n",
            "too many columns",
        ),
    ],
)
def test_loader_rejects_malformed_csv(
    tmp_path: Path, ratings: str, links: str, message: str
) -> None:
    root = tmp_path / "bad"
    root.mkdir()
    (root / "ratings.csv").write_text(ratings, encoding="utf-8")
    (root / "links.csv").write_text(links, encoding="utf-8")
    with pytest.raises(MovieLensDataError, match=message):
        load_movielens_dataset(root)


def test_loader_requires_existing_directory_and_files(tmp_path: Path) -> None:
    with pytest.raises(MovieLensDataError, match="directory not found"):
        load_movielens_dataset(tmp_path / "missing")

    only_ratings = tmp_path / "only-ratings"
    only_ratings.mkdir()
    (only_ratings / "ratings.csv").write_text(
        "userId,movieId,rating\n1,1,4.0\n", encoding="utf-8"
    )
    with pytest.raises(MovieLensDataError, match="links.csv"):
        load_movielens_dataset(only_ratings)

    only_links = tmp_path / "only-links"
    only_links.mkdir()
    (only_links / "links.csv").write_text("movieId,tmdbId\n1,10\n", encoding="utf-8")
    with pytest.raises(MovieLensDataError, match="ratings.csv"):
        load_movielens_dataset(only_links)

    empty_ratings = tmp_path / "empty-ratings"
    empty_ratings.mkdir()
    (empty_ratings / "ratings.csv").write_text(
        "userId,movieId,rating\n", encoding="utf-8"
    )
    (empty_ratings / "links.csv").write_text("movieId,tmdbId\n1,10\n", encoding="utf-8")
    with pytest.raises(MovieLensDataError, match="contains no ratings"):
        load_movielens_dataset(empty_ratings)

    ratings_path, links_path = _write_files(
        tmp_path / "files",
        ratings="userId,movieId,rating\n1,1,4.0\n",
        links="movieId,tmdbId\n1,10\n",
    )
    loaded = load_movielens_files(ratings_path, links_path)
    assert loaded.user_ids.tolist() == [1]


def test_train_svdpp_links_items_drops_unmapped_and_merges_collisions(
    tmp_path: Path,
) -> None:
    root = tmp_path / "linked"
    root.mkdir()
    (root / "ratings.csv").write_text(
        "\n".join(
            [
                "userId,movieId,rating,timestamp",
                "1,1,4.0,1",
                "1,3,2.0,2",
                "1,2,5.0,3",
                "1,4,1.0,4",
                "2,1,5.0,5",
                "2,2,1.0,6",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "links.csv").write_text(
        "\n".join(
            [
                "movieId,imdbId,tmdbId",
                "1,tt1,501",
                "2,tt2,502",
                "3,tt3,501",
                "4,tt4,",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    dataset = load_movielens_dataset(root)
    config = SvdppConfig(factors=4, epochs=5, learning_rate=0.01, seed=3)
    snapshot = train_svdpp(dataset, config=config)
    assert snapshot.tmdb_ids.tolist() == [501, 502]
    assert snapshot.user_count == 2
    # user1/tmdb501 averages 4.0 and 2.0 to 3.0; unlinked movie 4 is dropped.
    assert snapshot.rating_count == 4
    assert snapshot.global_mean == pytest.approx((3.0 + 5.0 + 5.0 + 1.0) / 4.0)
    assert snapshot.item_bias.shape == (2,)
    assert snapshot.item_factors.shape == (2, 4)
    assert snapshot.implicit_factors.shape == (2, 4)
    assert np.isfinite(snapshot.item_factors).all()
    assert np.isfinite(snapshot.item_bias).all()
    assert np.isfinite(snapshot.training_rmse)


def test_train_svdpp_is_deterministic_and_learns_training_signal(
    dataset: MovieLensDataset,
) -> None:
    mapped_mask = dataset.movie_ids != 99
    baseline = _baseline_rmse(dataset.ratings[mapped_mask])
    first = train_svdpp(dataset, config=FAST_CONFIG)
    second = train_svdpp(dataset, config=FAST_CONFIG)

    assert DEFAULT_FACTORS == 64
    assert SvdppConfig().factors == 64
    assert first.tmdb_ids.tolist() == list(range(1001, 1013))
    assert first.rating_count == 96
    assert first.user_count == 8
    assert first.item_factors.shape == (12, FAST_CONFIG.factors)
    assert first.implicit_factors.shape == (12, FAST_CONFIG.factors)
    assert first.training_rmse < baseline
    assert np.array_equal(first.item_factors, second.item_factors)
    assert np.array_equal(first.item_bias, second.item_bias)
    assert np.array_equal(first.implicit_factors, second.implicit_factors)
    assert first.training_rmse == second.training_rmse

    other = train_svdpp(dataset, config=replace(FAST_CONFIG, seed=8))
    assert not np.array_equal(other.item_factors, first.item_factors)


def test_train_svdpp_rejects_invalid_or_unlinked_data(tmp_path: Path) -> None:
    empty = MovieLensDataset(
        user_ids=np.asarray([], dtype=np.int64),
        movie_ids=np.asarray([], dtype=np.int64),
        ratings=np.asarray([], dtype=np.float64),
        links={},
    )
    with pytest.raises(MovieLensDataError, match="empty"):
        train_svdpp(empty)

    base = MovieLensDataset(
        user_ids=np.asarray([1, 2], dtype=np.int64),
        movie_ids=np.asarray([1, 2], dtype=np.int64),
        ratings=np.asarray([4.0, 2.0], dtype=np.float64),
        links={1: 10, 2: 20},
    )
    with pytest.raises(MovieLensDataError, match="no TMDB links"):
        train_svdpp(replace(base, links={}))
    with pytest.raises(MovieLensDataError, match="no MovieLens ratings link"):
        train_svdpp(replace(base, links={99: 10}))
    with pytest.raises(MovieLensDataError, match="same length"):
        train_svdpp(replace(base, ratings=np.asarray([4.0], dtype=np.float64)))
    with pytest.raises(MovieLensDataError, match="positive integers"):
        train_svdpp(replace(base, user_ids=np.asarray([1, 0], dtype=np.int64)))
    with pytest.raises(MovieLensDataError, match="between 0.5 and 5.0"):
        train_svdpp(replace(base, ratings=np.asarray([4.0, 6.0], dtype=np.float64)))
    with pytest.raises(MovieLensDataError, match="finite"):
        train_svdpp(replace(base, ratings=np.asarray([4.0, np.nan], dtype=np.float64)))


def test_train_svdpp_detects_divergence(dataset: MovieLensDataset) -> None:
    explosive = SvdppConfig(
        factors=8,
        epochs=5,
        learning_rate=1e12,
        regularization=0.0,
        bias_regularization=0.0,
        seed=1,
    )
    with pytest.raises(SvdppTrainingError, match="diverged"):
        train_svdpp(dataset, config=explosive)


def test_build_publish_and_load_svdpp_artifact(
    store: FileSystemArtifactStore, dataset: MovieLensDataset
) -> None:
    expected = train_svdpp(dataset, config=FAST_CONFIG)
    manifest = build_svdpp_item_factors_artifact(
        store,
        dataset,
        config=FAST_CONFIG,
        version="movielens-test-1",
        created_at=CREATED,
    )

    assert manifest.kind == CF_ARTIFACT_KIND
    assert manifest.version == "movielens-test-1"
    assert manifest.created_at == CREATED
    assert manifest.expires_at is None
    assert manifest.metadata["schema_version"] == CF_SCHEMA_VERSION
    assert manifest.metadata["source"] == "movielens"
    assert manifest.metadata["item_count"] == 12
    assert manifest.metadata["factor_count"] == FAST_CONFIG.factors
    assert manifest.metadata["rating_count"] == 96
    assert manifest.metadata["user_count"] == 8
    assert manifest.metadata["global_mean"] == pytest.approx(expected.global_mean)
    assert manifest.metadata["training_rmse"] == pytest.approx(expected.training_rmse)
    assert manifest.metadata["epochs"] == FAST_CONFIG.epochs
    assert manifest.metadata["learning_rate"] == FAST_CONFIG.learning_rate
    assert manifest.metadata["regularization"] == FAST_CONFIG.regularization
    assert manifest.metadata["bias_regularization"] == FAST_CONFIG.bias_regularization
    assert manifest.metadata["seed"] == FAST_CONFIG.seed
    assert {entry.path for entry in manifest.files} == {ITEMS_FILENAME, FACTORS_FILENAME}

    loaded = load_svdpp_item_factors(
        store, version="movielens-test-1", now=LOAD_NOW
    )
    assert loaded.manifest == manifest
    assert loaded.tmdb_ids.tolist() == list(range(1001, 1013))
    assert loaded.global_mean == expected.global_mean
    assert np.array_equal(loaded.item_bias, expected.item_bias)
    assert np.array_equal(loaded.item_factors, expected.item_factors)
    assert np.array_equal(loaded.implicit_factors, expected.implicit_factors)
    assert loaded.config == FAST_CONFIG
    assert loaded.rating_count == 96
    assert loaded.user_count == 8
    assert loaded.training_rmse == expected.training_rmse
    assert loaded.item_count == 12
    assert loaded.factor_count == FAST_CONFIG.factors
    assert loaded.item_index(1001) == 0
    assert loaded.item_index(1012) == 11
    assert loaded.item_index(9999) is None
    assert loaded.item_index(True) is None
    assert loaded.item_index("1001") is None  # type: ignore[arg-type]


def test_default_version_resolves_newest_and_publish_is_immutable(
    store: FileSystemArtifactStore, dataset: MovieLensDataset
) -> None:
    earlier = CREATED
    later = CREATED + timedelta(hours=1)
    config = replace(FAST_CONFIG, epochs=2)
    first = build_svdpp_item_factors_artifact(
        store, dataset, config=config, created_at=earlier
    )
    second = build_svdpp_item_factors_artifact(
        store, dataset, config=config, created_at=later
    )
    assert first.version == default_svdpp_version(earlier) == "movielens-20260101T120000Z"
    assert second.version == "movielens-20260101T130000Z"

    resolved = load_svdpp_item_factors(store, now=LOAD_NOW)
    assert resolved.manifest.version == second.version
    explicit = load_svdpp_item_factors(store, version=first.version, now=LOAD_NOW)
    assert explicit.manifest.version == first.version

    with pytest.raises(ArtifactAlreadyExistsError):
        build_svdpp_item_factors_artifact(
            store, dataset, config=config, version=first.version, created_at=earlier
        )


def _artifact_files(
    store: FileSystemArtifactStore, manifest: Any
) -> dict[str, bytes]:
    return {
        entry.path: store.read_bytes(CF_ARTIFACT_KIND, manifest.version, entry.path)
        for entry in manifest.files
    }


def _publish_variant(
    store: FileSystemArtifactStore,
    manifest: Any,
    *,
    version: str,
    files: dict[str, bytes] | None = None,
    metadata: dict[str, Any] | None = None,
    expires_at: datetime | None = None,
) -> None:
    if files is None:
        files = _artifact_files(store, manifest)
    store.publish(
        kind=CF_ARTIFACT_KIND,
        version=version,
        files=files,
        metadata=dict(manifest.metadata) if metadata is None else metadata,
        created_at=CREATED,
        expires_at=expires_at,
    )


def test_loader_rejects_inconsistent_manifest_metadata(
    store: FileSystemArtifactStore, dataset: MovieLensDataset
) -> None:
    manifest = build_svdpp_item_factors_artifact(
        store, dataset, config=FAST_CONFIG, version="valid", created_at=CREATED
    )
    bad_metadata: list[dict[str, Any]] = [
        {**manifest.metadata, "schema_version": "wrong"},
        {**manifest.metadata, "source": "other"},
        {**manifest.metadata, "item_count": 999},
        {**manifest.metadata, "factor_count": FAST_CONFIG.factors + 1},
        {**manifest.metadata, "rating_count": 0},
        {**manifest.metadata, "user_count": 0},
        {**manifest.metadata, "global_mean": 9.0},
        {**manifest.metadata, "training_rmse": -1.0},
        {**manifest.metadata, "epochs": 0},
        {**manifest.metadata, "learning_rate": 0.0},
        {**manifest.metadata, "regularization": -0.1},
        {**manifest.metadata, "seed": -1},
        {**manifest.metadata, "global_mean": "NaN"},
    ]
    for index, metadata in enumerate(bad_metadata):
        version = f"bad-meta-{index}"
        _publish_variant(store, manifest, version=version, metadata=metadata)
        with pytest.raises(ArtifactIntegrityError):
            load_svdpp_item_factors(store, version=version, now=LOAD_NOW)


def test_loader_rejects_invalid_payload_files_and_extra_manifest_files(
    store: FileSystemArtifactStore, dataset: MovieLensDataset
) -> None:
    manifest = build_svdpp_item_factors_artifact(
        store, dataset, config=FAST_CONFIG, version="valid", created_at=CREATED
    )
    valid_files = {
        entry.path: store.read_bytes(CF_ARTIFACT_KIND, manifest.version, entry.path)
        for entry in manifest.files
    }
    factors = np.load(io.BytesIO(valid_files[FACTORS_FILENAME]), allow_pickle=False)
    valid_factor_arrays = {key: np.array(factors[key]) for key in factors.files}
    factors.close()

    malformed_items: list[bytes] = [
        b"not-json",
        b'{"schema_version":"wrong","tmdb_ids":[1]}\n',
        (
            '{"schema_version":"'
            + ITEMS_SCHEMA_VERSION
            + '","tmdb_ids":[]}\n'
        ).encode(),
        (
            '{"schema_version":"'
            + ITEMS_SCHEMA_VERSION
            + '","tmdb_ids":[2,1]}\n'
        ).encode(),
        (
            '{"schema_version":"'
            + ITEMS_SCHEMA_VERSION
            + '","tmdb_ids":[1,1]}\n'
        ).encode(),
        (
            '{"schema_version":"'
            + ITEMS_SCHEMA_VERSION
            + '","tmdb_ids":[true]}\n'
        ).encode(),
        (
            '{"schema_version":"'
            + ITEMS_SCHEMA_VERSION
            + '","tmdb_ids":[1],"extra":2}\n'
        ).encode(),
    ]
    for index, data in enumerate(malformed_items):
        version = f"bad-items-{index}"
        _publish_variant(
            store,
            manifest,
            version=version,
            files={**valid_files, ITEMS_FILENAME: data},
        )
        with pytest.raises(ArtifactIntegrityError):
            load_svdpp_item_factors(store, version=version, now=LOAD_NOW)

    def _npz(arrays: dict[str, Any]) -> bytes:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        return buffer.getvalue()

    malformed_factors: list[bytes] = [
        b"not-a-zip",
        _npz({"item_bias": valid_factor_arrays["item_bias"]}),
        _npz({**valid_factor_arrays, "extra": np.zeros(1)}),
        _npz(
            {
                **valid_factor_arrays,
                "item_bias": valid_factor_arrays["item_bias"][:-1],
            }
        ),
        _npz(
            {
                **valid_factor_arrays,
                "item_factors": valid_factor_arrays["item_factors"][:, :-1],
            }
        ),
        _npz(
            {
                **valid_factor_arrays,
                "item_factors": np.full_like(
                    valid_factor_arrays["item_factors"], np.nan
                ),
            }
        ),
        _npz(
            {
                **valid_factor_arrays,
                "implicit_factors": valid_factor_arrays["implicit_factors"].astype(
                    np.int64
                ),
            }
        ),
    ]
    for index, data in enumerate(malformed_factors):
        version = f"bad-factors-{index}"
        _publish_variant(
            store,
            manifest,
            version=version,
            files={**valid_files, FACTORS_FILENAME: data},
        )
        with pytest.raises(ArtifactIntegrityError):
            load_svdpp_item_factors(store, version=version, now=LOAD_NOW)

    _publish_variant(
        store,
        manifest,
        version="extra-file",
        files={**valid_files, "extra.json": b"{}"},
    )
    with pytest.raises(ArtifactIntegrityError, match="must contain exactly"):
        load_svdpp_item_factors(store, version="extra-file", now=LOAD_NOW)

    _publish_variant(
        store,
        manifest,
        version="missing-file",
        files={ITEMS_FILENAME: valid_files[ITEMS_FILENAME]},
    )
    with pytest.raises(ArtifactIntegrityError, match="must contain exactly"):
        load_svdpp_item_factors(store, version="missing-file", now=LOAD_NOW)


def test_loader_detects_tampered_payload_and_expired_artifact(
    store: FileSystemArtifactStore, dataset: MovieLensDataset
) -> None:
    manifest = build_svdpp_item_factors_artifact(
        store, dataset, config=FAST_CONFIG, version="tamper", created_at=CREATED
    )
    files = _artifact_files(store, manifest)
    factors_path = store.root / CF_ARTIFACT_KIND / manifest.version / FACTORS_FILENAME
    factors_path.write_bytes(b"tampered")
    with pytest.raises(ArtifactIntegrityError, match="size mismatch|checksum mismatch"):
        load_svdpp_item_factors(store, version="tamper", now=LOAD_NOW)
    factors_path.write_bytes(files[FACTORS_FILENAME])

    expiring_store = FileSystemArtifactStore(store.root / "expiring")
    base = build_svdpp_item_factors_artifact(
        expiring_store,
        dataset,
        config=replace(FAST_CONFIG, epochs=1),
        version="base",
        created_at=CREATED,
    )
    _publish_variant(
        expiring_store,
        base,
        version="expires-soon",
        expires_at=CREATED + timedelta(days=1),
    )
    with pytest.raises(ArtifactExpiredError):
        load_svdpp_item_factors(
            expiring_store,
            version="expires-soon",
            now=CREATED + timedelta(days=2),
        )
    # resolve skips the expired newest version and falls back to the unexpired base.
    assert (
        load_svdpp_item_factors(expiring_store, now=CREATED + timedelta(days=2))
        .manifest.version
        == "base"
    )

    all_expired = FileSystemArtifactStore(store.root / "all-expired")
    all_expired.publish(
        kind=CF_ARTIFACT_KIND,
        version="only-expired",
        files=files,
        metadata=dict(manifest.metadata),
        created_at=CREATED,
        expires_at=CREATED + timedelta(days=1),
    )
    with pytest.raises(ArtifactExpiredError):
        load_svdpp_item_factors(all_expired, now=LOAD_NOW)
    with pytest.raises(ArtifactExpiredError):
        load_svdpp_item_factors(
            all_expired, version="only-expired", now=LOAD_NOW
        )


def test_publish_rejects_invalid_snapshots(
    store: FileSystemArtifactStore, dataset: MovieLensDataset
) -> None:
    snapshot = train_svdpp(dataset, config=replace(FAST_CONFIG, epochs=1))
    invalid = [
        replace(snapshot, tmdb_ids=np.asarray([], dtype=np.int64)),
        replace(snapshot, tmdb_ids=np.asarray([2, 1], dtype=np.int64)),
        replace(snapshot, tmdb_ids=np.asarray([1, 1], dtype=np.int64)),
        replace(snapshot, tmdb_ids=np.asarray([0, 1], dtype=np.int64)),
        replace(snapshot, item_bias=snapshot.item_bias[:-1]),
        replace(snapshot, item_factors=snapshot.item_factors[:, :-1]),
        replace(
            snapshot,
            item_factors=np.full_like(snapshot.item_factors, np.inf),
        ),
        replace(snapshot, global_mean=6.0),
        replace(snapshot, global_mean=float("nan")),
        replace(snapshot, rating_count=0),
        replace(snapshot, user_count=True),
        replace(snapshot, training_rmse=-0.1),
    ]
    for index, bad in enumerate(invalid):
        with pytest.raises(ValueError):
            publish_svdpp_item_factors(
                store, bad, version=f"invalid-{index}", created_at=CREATED
            )
    assert store.list_manifests(CF_ARTIFACT_KIND) == []
    with pytest.raises(ValueError, match="factors"):
        SvdppConfig(factors=0)
    with pytest.raises(ValueError, match="learning_rate"):
        SvdppConfig(learning_rate=0.0)
