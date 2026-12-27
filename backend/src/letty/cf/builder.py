"""Train the MovieLens SVD++ item factors and publish/load the versioned artifact."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray

from letty.artifacts.errors import ArtifactExpiredError, ArtifactIntegrityError
from letty.artifacts.manifest import ArtifactManifest
from letty.artifacts.store import ArtifactStore
from letty.cf.models import (
    CF_ARTIFACT_KIND,
    CF_SCHEMA_VERSION,
    FACTORS_FILENAME,
    ITEMS_FILENAME,
    LoadedSvdppItemFactors,
    MovieLensDataError,
    MovieLensDataset,
    SvdppConfig,
    SvdppSnapshot,
    SvdppTrainingError,
    decode_factors,
    decode_items,
    default_svdpp_version,
    encode_factors,
    encode_items,
    parse_json_bytes,
)

_MIN_RATING = 0.5
_MAX_RATING = 5.0
_FACTOR_INIT_SCALE = 0.1


@dataclass(frozen=True)
class _PreparedRatings:
    user_index: NDArray[np.int64]
    item_index: NDArray[np.int64]
    ratings: NDArray[np.float64]
    tmdb_ids: NDArray[np.int64]
    user_count: int
    user_items: tuple[NDArray[np.int64], ...]
    user_ratings: tuple[NDArray[np.float64], ...]


def _require_aware_utc(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


def _validate_dataset(dataset: MovieLensDataset) -> tuple[
    NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]
]:
    user_ids = np.asarray(dataset.user_ids)
    movie_ids = np.asarray(dataset.movie_ids)
    ratings = np.asarray(dataset.ratings)
    if user_ids.ndim != 1 or movie_ids.ndim != 1 or ratings.ndim != 1:
        raise MovieLensDataError("ratings columns must be one-dimensional")
    if not (user_ids.shape == movie_ids.shape == ratings.shape):
        raise MovieLensDataError("ratings columns must have the same length")
    if user_ids.size == 0:
        raise MovieLensDataError("ratings dataset is empty")
    if user_ids.dtype.kind not in {"i", "u"} or movie_ids.dtype.kind not in {"i", "u"}:
        raise MovieLensDataError("user and movie IDs must be integers")
    if ratings.dtype.kind not in {"f", "i", "u"}:
        raise MovieLensDataError("ratings must be numeric")
    user_array = user_ids.astype(np.int64, copy=False)
    movie_array = movie_ids.astype(np.int64, copy=False)
    rating_array = ratings.astype(np.float64, copy=False)
    if np.any(user_array <= 0) or np.any(movie_array <= 0):
        raise MovieLensDataError("user and movie IDs must be positive integers")
    if not np.isfinite(rating_array).all():
        raise MovieLensDataError("ratings must be finite")
    if np.any((rating_array < _MIN_RATING) | (rating_array > _MAX_RATING)):
        raise MovieLensDataError(
            f"ratings must be between {_MIN_RATING} and {_MAX_RATING}"
        )
    return user_array, movie_array, rating_array


def _prepare_training_data(dataset: MovieLensDataset) -> _PreparedRatings:
    user_ids, movie_ids, ratings = _validate_dataset(dataset)
    links = dataset.links
    if not links:
        raise MovieLensDataError("links.csv contains no TMDB links")
    mapped_tmdb = np.fromiter(
        (links.get(int(movie_id), 0) for movie_id in movie_ids),
        dtype=np.int64,
        count=movie_ids.size,
    )
    mask = mapped_tmdb > 0
    if not bool(mask.any()):
        raise MovieLensDataError("no MovieLens ratings link to a TMDB ID")

    mapped_users = user_ids[mask]
    mapped_ratings = ratings[mask]
    linked_tmdb = mapped_tmdb[mask]

    unique_users, user_index = np.unique(mapped_users, return_inverse=True)
    tmdb_ids = np.unique(linked_tmdb)
    item_index = np.searchsorted(tmdb_ids, linked_tmdb).astype(np.int64)
    user_index = user_index.astype(np.int64)
    user_count = int(unique_users.size)
    item_count = int(tmdb_ids.size)
    if user_count * item_count > np.iinfo(np.int64).max + 1:
        raise MovieLensDataError("dataset is too large to index in 64-bit integers")

    # Multiple MovieLens movie IDs can map to one TMDB ID; collapse duplicate user-item
    # pairs by averaging their ratings. Keys sort by user and then item for grouping.
    keys = user_index * np.int64(item_count) + item_index
    unique_keys, inverse, counts = np.unique(
        keys, return_inverse=True, return_counts=True
    )
    rating_sums = np.bincount(inverse, weights=mapped_ratings, minlength=unique_keys.size)
    merged_ratings = rating_sums / counts
    merged_user_index = (unique_keys // item_count).astype(np.int64)
    merged_item_index = (unique_keys % item_count).astype(np.int64)

    starts = np.searchsorted(
        merged_user_index, np.arange(user_count + 1), side="left"
    )
    user_items = tuple(
        merged_item_index[int(starts[u]) : int(starts[u + 1])] for u in range(user_count)
    )
    user_ratings = tuple(
        merged_ratings[int(starts[u]) : int(starts[u + 1])] for u in range(user_count)
    )
    for items, values in zip(user_items, user_ratings, strict=True):
        if items.size == 0 or items.size != values.size:
            raise MovieLensDataError("failed to group ratings by user")
    return _PreparedRatings(
        user_index=merged_user_index,
        item_index=merged_item_index,
        ratings=merged_ratings,
        tmdb_ids=tmdb_ids,
        user_count=user_count,
        user_items=user_items,
        user_ratings=user_ratings,
    )


def train_svdpp(
    dataset: MovieLensDataset, *, config: SvdppConfig | None = None
) -> SvdppSnapshot:
    """Train biased SVD++ with implicit feedback and return item-side factors.

    The implicit set for each user is all TMDB-linked items they rated. The model learns
    global mean, user/item biases, explicit item factors ``q_i``, and implicit item factors
    ``y_j``. Only item-side parameters are needed for later ridge fold-in, so user
    parameters are discarded after training.
    """
    resolved = config if config is not None else SvdppConfig()
    prepared = _prepare_training_data(dataset)
    n_users = prepared.user_count
    n_items = int(prepared.tmdb_ids.size)
    n_ratings = int(prepared.ratings.size)
    global_mean = float(np.mean(prepared.ratings))
    if not math.isfinite(global_mean):
        raise SvdppTrainingError("global mean is not finite")

    factors = resolved.factors
    lr = float(resolved.learning_rate)
    reg = float(resolved.regularization)
    bias_reg = float(resolved.bias_regularization)
    rng = np.random.default_rng(resolved.seed)
    user_factors = rng.normal(0.0, _FACTOR_INIT_SCALE, size=(n_users, factors))
    item_factors = rng.normal(0.0, _FACTOR_INIT_SCALE, size=(n_items, factors))
    implicit_factors = rng.normal(0.0, _FACTOR_INIT_SCALE, size=(n_items, factors))
    user_biases = np.zeros(n_users, dtype=np.float64)
    item_biases = np.zeros(n_items, dtype=np.float64)
    user_inv_sqrt = tuple(
        1.0 / math.sqrt(items.size) for items in prepared.user_items
    )

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _epoch in range(resolved.epochs):
            permutation = rng.permutation(n_ratings)
            for raw_position in permutation:
                position = int(raw_position)
                user = int(prepared.user_index[position])
                item = int(prepared.item_index[position])
                rating = float(prepared.ratings[position])

                items = prepared.user_items[user]
                inv_sqrt = user_inv_sqrt[user]
                implicit_sum = implicit_factors[items].sum(axis=0) * inv_sqrt
                user_vector = user_factors[user]
                item_vector = item_factors[item]
                combined = user_vector + implicit_sum
                prediction = (
                    global_mean
                    + user_biases[user]
                    + item_biases[item]
                    + float(np.dot(item_vector, combined))
                )
                error = rating - prediction

                user_biases[user] += lr * (error - bias_reg * user_biases[user])
                item_biases[item] += lr * (error - bias_reg * item_biases[item])
                user_factors[user] += lr * (error * item_vector - reg * user_vector)
                # Update implicit factors with the pre-update item vector.
                implicit_factors[items] += lr * (
                    error * item_vector * inv_sqrt - reg * implicit_factors[items]
                )
                item_factors[item] += lr * (error * combined - reg * item_vector)

        squared_error = 0.0
        for user in range(n_users):
            items = prepared.user_items[user]
            implicit_sum = implicit_factors[items].sum(axis=0) * user_inv_sqrt[user]
            combined = user_factors[user] + implicit_sum
            predictions = (
                global_mean
                + user_biases[user]
                + item_biases[items]
                + item_factors[items] @ combined
            )
            residuals = prepared.user_ratings[user] - predictions
            squared_error += float(np.dot(residuals, residuals))
        training_rmse = math.sqrt(squared_error / n_ratings)

    if not (
        np.isfinite(user_factors).all()
        and np.isfinite(item_factors).all()
        and np.isfinite(implicit_factors).all()
        and np.isfinite(user_biases).all()
        and np.isfinite(item_biases).all()
        and math.isfinite(training_rmse)
    ):
        raise SvdppTrainingError(
            "SVD++ training diverged; lower learning_rate or increase regularization"
        )

    return SvdppSnapshot(
        tmdb_ids=prepared.tmdb_ids.copy(),
        global_mean=global_mean,
        item_bias=item_biases.copy(),
        item_factors=item_factors.copy(),
        implicit_factors=implicit_factors.copy(),
        config=resolved,
        rating_count=n_ratings,
        user_count=n_users,
        training_rmse=training_rmse,
    )


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and math.isfinite(float(value))
    )


def _snapshot_array(
    value: object, *, name: str, shape: tuple[int, ...]
) -> NDArray[np.float64]:
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if array.dtype.kind not in {"f", "i", "u"}:
        raise ValueError(f"{name} must be numeric")
    floats = np.asarray(array, dtype=np.float64)
    if not np.isfinite(floats).all():
        raise ValueError(f"{name} contains non-finite values")
    return floats


def _validate_snapshot(snapshot: SvdppSnapshot) -> None:
    tmdb_ids = np.asarray(snapshot.tmdb_ids)
    if tmdb_ids.ndim != 1 or tmdb_ids.size == 0:
        raise ValueError("snapshot must contain at least one TMDB item")
    if tmdb_ids.dtype.kind not in {"i", "u"}:
        raise ValueError("tmdb_ids must be integers")
    if np.any(tmdb_ids <= 0):
        raise ValueError("tmdb_ids must be positive")
    if tmdb_ids.size > 1 and not np.all(np.diff(tmdb_ids) > 0):
        raise ValueError("tmdb_ids must be sorted with unique entries")

    factors = snapshot.config.factors
    item_count = int(tmdb_ids.size)
    _snapshot_array(
        snapshot.item_bias, name="item_bias", shape=(item_count,)
    )
    item_factors = _snapshot_array(
        snapshot.item_factors, name="item_factors", shape=(item_count, factors)
    )
    implicit_factors = _snapshot_array(
        snapshot.implicit_factors, name="implicit_factors", shape=(item_count, factors)
    )
    if item_factors.size == 0 or implicit_factors.size == 0:
        raise ValueError("factor arrays must not be empty")
    if not _is_finite_number(snapshot.global_mean) or not (
        _MIN_RATING <= float(snapshot.global_mean) <= _MAX_RATING
    ):
        raise ValueError("global_mean must be finite and within the MovieLens rating scale")
    if not _is_plain_int(snapshot.rating_count) or snapshot.rating_count < 1:
        raise ValueError("rating_count must be an integer >= 1")
    if not _is_plain_int(snapshot.user_count) or snapshot.user_count < 1:
        raise ValueError("user_count must be an integer >= 1")
    if not _is_finite_number(snapshot.training_rmse) or float(snapshot.training_rmse) < 0:
        raise ValueError("training_rmse must be finite and >= 0")


def _metadata(snapshot: SvdppSnapshot) -> dict[str, Any]:
    config = snapshot.config
    return {
        "schema_version": CF_SCHEMA_VERSION,
        "source": "movielens",
        "item_count": int(np.asarray(snapshot.tmdb_ids).size),
        "factor_count": config.factors,
        "rating_count": snapshot.rating_count,
        "user_count": snapshot.user_count,
        "global_mean": float(snapshot.global_mean),
        "training_rmse": float(snapshot.training_rmse),
        "epochs": config.epochs,
        "learning_rate": float(config.learning_rate),
        "regularization": float(config.regularization),
        "bias_regularization": float(config.bias_regularization),
        "seed": config.seed,
    }


def publish_svdpp_item_factors(
    store: ArtifactStore,
    snapshot: SvdppSnapshot,
    *,
    version: str | None = None,
    created_at: datetime | None = None,
) -> ArtifactManifest:
    """Publish a trained SVD++ item-factor snapshot as an immutable artifact version."""
    _validate_snapshot(snapshot)
    created = (
        datetime.now(UTC)
        if created_at is None
        else _require_aware_utc(created_at, field_name="created_at")
    )
    resolved_version = (
        version if version is not None else default_svdpp_version(created)
    )
    files = {
        ITEMS_FILENAME: encode_items(np.asarray(snapshot.tmdb_ids, dtype=np.int64)),
        FACTORS_FILENAME: encode_factors(
            np.asarray(snapshot.item_bias, dtype=np.float64),
            np.asarray(snapshot.item_factors, dtype=np.float64),
            np.asarray(snapshot.implicit_factors, dtype=np.float64),
        ),
    }
    return store.publish(
        kind=CF_ARTIFACT_KIND,
        version=resolved_version,
        files=files,
        metadata=_metadata(snapshot),
        media_types={
            ITEMS_FILENAME: "application/json",
            FACTORS_FILENAME: "application/octet-stream",
        },
        created_at=created,
        expires_at=None,
    )


def build_svdpp_item_factors_artifact(
    store: ArtifactStore,
    dataset: MovieLensDataset,
    *,
    config: SvdppConfig | None = None,
    version: str | None = None,
    created_at: datetime | None = None,
) -> ArtifactManifest:
    """Train MovieLens SVD++ and publish the linked item-factor artifact."""
    snapshot = train_svdpp(dataset, config=config)
    return publish_svdpp_item_factors(
        store,
        snapshot,
        version=version,
        created_at=created_at,
    )


def _metadata_int(metadata: dict[str, Any], key: str, *, minimum: int = 0) -> int:
    value = metadata.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ArtifactIntegrityError(
            f"SVD++ manifest has an invalid {key}"
        )
    return value


def _metadata_float(metadata: dict[str, Any], key: str) -> float:
    value = metadata.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ArtifactIntegrityError(f"SVD++ manifest has an invalid {key}")
    result = float(value)
    if not math.isfinite(result):
        raise ArtifactIntegrityError(f"SVD++ manifest has an invalid {key}")
    return result


def load_svdpp_item_factors(
    store: ArtifactStore,
    *,
    version: str | None = None,
    now: datetime | None = None,
) -> LoadedSvdppItemFactors:
    """Load and validate the newest (or a specific) MovieLens SVD++ artifact."""
    current = (
        datetime.now(UTC)
        if now is None
        else _require_aware_utc(now, field_name="now")
    )
    if version is None:
        manifest = store.resolve(CF_ARTIFACT_KIND, now=current)
    else:
        manifest = store.get_manifest(CF_ARTIFACT_KIND, version)
        if manifest.is_expired(current):
            raise ArtifactExpiredError(
                f"artifact {CF_ARTIFACT_KIND!r} version {version!r} is expired"
            )

    metadata = manifest.metadata
    if metadata.get("schema_version") != CF_SCHEMA_VERSION:
        raise ArtifactIntegrityError("SVD++ manifest has an unexpected schema_version")
    if metadata.get("source") != "movielens":
        raise ArtifactIntegrityError("SVD++ manifest must have source 'movielens'")
    item_count = _metadata_int(metadata, "item_count", minimum=1)
    factor_count = _metadata_int(metadata, "factor_count", minimum=1)
    rating_count = _metadata_int(metadata, "rating_count", minimum=1)
    user_count = _metadata_int(metadata, "user_count", minimum=1)
    epochs = _metadata_int(metadata, "epochs", minimum=1)
    seed = _metadata_int(metadata, "seed", minimum=0)
    learning_rate = _metadata_float(metadata, "learning_rate")
    regularization = _metadata_float(metadata, "regularization")
    bias_regularization = _metadata_float(metadata, "bias_regularization")
    global_mean = _metadata_float(metadata, "global_mean")
    training_rmse = _metadata_float(metadata, "training_rmse")
    if not _MIN_RATING <= global_mean <= _MAX_RATING:
        raise ArtifactIntegrityError("SVD++ manifest global_mean is outside the rating scale")
    if training_rmse < 0.0:
        raise ArtifactIntegrityError("SVD++ manifest training_rmse must be >= 0")
    try:
        config = SvdppConfig(
            factors=factor_count,
            epochs=epochs,
            learning_rate=learning_rate,
            regularization=regularization,
            bias_regularization=bias_regularization,
            seed=seed,
        )
    except ValueError as exc:
        raise ArtifactIntegrityError(
            f"SVD++ manifest training configuration is invalid: {exc}"
        ) from exc

    expected_files = {ITEMS_FILENAME, FACTORS_FILENAME}
    actual_files = {entry.path for entry in manifest.files}
    if actual_files != expected_files:
        raise ArtifactIntegrityError(
            "SVD++ artifact must contain exactly: " + ", ".join(sorted(expected_files))
        )

    items_payload = parse_json_bytes(
        store.read_bytes(CF_ARTIFACT_KIND, manifest.version, ITEMS_FILENAME),
        label=ITEMS_FILENAME,
    )
    tmdb_ids = decode_items(items_payload)
    if int(tmdb_ids.size) != item_count:
        raise ArtifactIntegrityError(
            "SVD++ manifest item_count does not match items payload"
        )
    item_bias, item_factors, implicit_factors = decode_factors(
        store.read_bytes(CF_ARTIFACT_KIND, manifest.version, FACTORS_FILENAME)
    )
    if item_bias.shape != (item_count,):
        raise ArtifactIntegrityError("SVD++ item_bias shape does not match item_count")
    if item_factors.shape != (item_count, factor_count):
        raise ArtifactIntegrityError(
            "SVD++ item_factors shape does not match item/factor counts"
        )
    if implicit_factors.shape != (item_count, factor_count):
        raise ArtifactIntegrityError(
            "SVD++ implicit_factors shape does not match item/factor counts"
        )

    return LoadedSvdppItemFactors(
        manifest=manifest,
        tmdb_ids=tmdb_ids,
        global_mean=global_mean,
        item_bias=item_bias,
        item_factors=item_factors,
        implicit_factors=implicit_factors,
        config=config,
        rating_count=rating_count,
        user_count=user_count,
        training_rmse=training_rmse,
    )
