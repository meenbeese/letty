"""MovieLens SVD++ configuration, payload codecs, and artifact schemas."""

from __future__ import annotations

import io
import json
import math
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray

from letty.artifacts.errors import ArtifactIntegrityError
from letty.artifacts.manifest import ArtifactManifest

CF_ARTIFACT_KIND = "movielens_svdpp_item_factors"
CF_SCHEMA_VERSION = "movielens-svdpp-v1"
ITEMS_SCHEMA_VERSION = "movielens-svdpp-items-v1"
ITEMS_FILENAME = "items.json"
FACTORS_FILENAME = "factors.npz"

DEFAULT_FACTORS = 64
DEFAULT_EPOCHS = 20
DEFAULT_LEARNING_RATE = 0.007
DEFAULT_REGULARIZATION = 0.02
DEFAULT_BIAS_REGULARIZATION = 0.02
DEFAULT_SEED = 42

_MAX_SEED = 2**32 - 1
_ITEMS_KEYS = frozenset({"schema_version", "tmdb_ids"})
_FACTOR_KEYS = frozenset({"item_bias", "item_factors", "implicit_factors"})


class MovieLensDataError(ValueError):
    """Raised when MovieLens CSV input or TMDB linkage is invalid."""


class SvdppTrainingError(RuntimeError):
    """Raised when SVD++ training fails or diverges."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and math.isfinite(float(value))
    )


@dataclass(frozen=True)
class SvdppConfig:
    """Training hyperparameters for the 64-factor biased SVD++ model."""

    factors: int = DEFAULT_FACTORS
    epochs: int = DEFAULT_EPOCHS
    learning_rate: float = DEFAULT_LEARNING_RATE
    regularization: float = DEFAULT_REGULARIZATION
    bias_regularization: float = DEFAULT_BIAS_REGULARIZATION
    seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        if not _is_int(self.factors) or self.factors < 1:
            raise ValueError("factors must be an integer >= 1")
        if not _is_int(self.epochs) or self.epochs < 1:
            raise ValueError("epochs must be an integer >= 1")
        if not _is_finite_number(self.learning_rate) or float(self.learning_rate) <= 0.0:
            raise ValueError("learning_rate must be a finite number > 0")
        if not _is_finite_number(self.regularization) or float(self.regularization) < 0.0:
            raise ValueError("regularization must be a finite number >= 0")
        if (
            not _is_finite_number(self.bias_regularization)
            or float(self.bias_regularization) < 0.0
        ):
            raise ValueError("bias_regularization must be a finite number >= 0")
        if not _is_int(self.seed) or not 0 <= self.seed <= _MAX_SEED:
            raise ValueError(f"seed must be an integer between 0 and {_MAX_SEED}")


@dataclass(frozen=True)
class MovieLensDataset:
    """Parsed MovieLens ratings and the MovieLens movie -> TMDB ID link table."""

    user_ids: NDArray[np.int64]
    movie_ids: NDArray[np.int64]
    ratings: NDArray[np.float64]
    links: Mapping[int, int]


@dataclass(frozen=True)
class SvdppSnapshot:
    """In-memory item-side output of SVD++ training, ready to publish."""

    tmdb_ids: NDArray[np.int64]
    global_mean: float
    item_bias: NDArray[np.float64]
    item_factors: NDArray[np.float64]
    implicit_factors: NDArray[np.float64]
    config: SvdppConfig
    rating_count: int
    user_count: int
    training_rmse: float


@dataclass(frozen=True)
class LoadedSvdppItemFactors:
    """Validated MovieLens SVD++ item-factor artifact loaded from a store."""

    manifest: ArtifactManifest
    tmdb_ids: NDArray[np.int64]
    global_mean: float
    item_bias: NDArray[np.float64]
    item_factors: NDArray[np.float64]
    implicit_factors: NDArray[np.float64]
    config: SvdppConfig
    rating_count: int
    user_count: int
    training_rmse: float

    @property
    def item_count(self) -> int:
        return int(self.tmdb_ids.size)

    @property
    def factor_count(self) -> int:
        return int(self.item_factors.shape[1])

    def item_index(self, tmdb_id: int) -> int | None:
        """Return the factor row index for a TMDB ID, or None when absent."""
        if isinstance(tmdb_id, bool) or not isinstance(tmdb_id, int):
            return None
        position = int(np.searchsorted(self.tmdb_ids, tmdb_id))
        if position < self.tmdb_ids.size and int(self.tmdb_ids[position]) == tmdb_id:
            return position
        return None


def default_svdpp_version(created_at: datetime) -> str:
    """Timestamp-based immutable version for a new MovieLens SVD++ build."""
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError("created_at must be timezone-aware")
    stamp = created_at.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"movielens-{stamp}"


def canonical_json_bytes(payload: Any) -> bytes:
    text = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return (text + "\n").encode("utf-8")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"JSON must not contain {value}")


def parse_json_bytes(data: bytes, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(data.decode("utf-8"), parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ArtifactIntegrityError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ArtifactIntegrityError(f"{label} must be a JSON object")
    return payload


def encode_items(tmdb_ids: NDArray[np.int64]) -> bytes:
    return canonical_json_bytes(
        {
            "schema_version": ITEMS_SCHEMA_VERSION,
            "tmdb_ids": [int(tmdb_id) for tmdb_id in tmdb_ids],
        }
    )


def decode_items(payload: dict[str, Any]) -> NDArray[np.int64]:
    if payload.get("schema_version") != ITEMS_SCHEMA_VERSION:
        raise ArtifactIntegrityError("items payload has an unexpected schema_version")
    if set(payload) != _ITEMS_KEYS:
        raise ArtifactIntegrityError("items payload has unexpected fields")
    raw_ids = payload.get("tmdb_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        raise ArtifactIntegrityError("items payload must contain a non-empty tmdb_ids list")
    ids: list[int] = []
    previous = 0
    for index, raw_id in enumerate(raw_ids):
        if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id <= 0:
            raise ArtifactIntegrityError(f"items payload entry {index} has an invalid tmdb_id")
        if raw_id <= previous:
            raise ArtifactIntegrityError("items payload tmdb_ids must be sorted and unique")
        previous = raw_id
        ids.append(raw_id)
    return np.asarray(ids, dtype=np.int64)


def encode_factors(
    item_bias: NDArray[np.float64],
    item_factors: NDArray[np.float64],
    implicit_factors: NDArray[np.float64],
) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        item_bias=np.asarray(item_bias, dtype=np.float64),
        item_factors=np.asarray(item_factors, dtype=np.float64),
        implicit_factors=np.asarray(implicit_factors, dtype=np.float64),
    )
    return buffer.getvalue()


def _decode_factor_array(
    archive: Any, name: str, *, ndim: int
) -> NDArray[np.float64]:
    raw = archive[name]
    array = np.asarray(raw)
    if array.ndim != ndim:
        raise ArtifactIntegrityError(
            f"factor payload {name!r} must be {ndim}-dimensional"
        )
    if array.dtype.kind != "f":
        raise ArtifactIntegrityError(
            f"factor payload {name!r} must have a floating-point dtype"
        )
    values = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(values).all():
        raise ArtifactIntegrityError(f"factor payload {name!r} contains non-finite values")
    return values


def decode_factors(
    data: bytes,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            keys = set(archive.files)
            if keys != _FACTOR_KEYS:
                expected = ", ".join(sorted(_FACTOR_KEYS))
                raise ArtifactIntegrityError(
                    f"factor payload must contain exactly: {expected}"
                )
            item_bias = _decode_factor_array(archive, "item_bias", ndim=1)
            item_factors = _decode_factor_array(archive, "item_factors", ndim=2)
            implicit_factors = _decode_factor_array(archive, "implicit_factors", ndim=2)
    except ArtifactIntegrityError:
        raise
    except (
        OSError,
        ValueError,
        KeyError,
        EOFError,
        TypeError,
        zipfile.BadZipFile,
    ) as exc:
        raise ArtifactIntegrityError(f"factor payload is invalid: {exc}") from exc

    item_count = item_bias.shape[0]
    if item_factors.shape[0] != item_count or implicit_factors.shape[0] != item_count:
        raise ArtifactIntegrityError("factor payload arrays must have the same item count")
    if item_factors.shape[1] != implicit_factors.shape[1] or item_factors.shape[1] == 0:
        raise ArtifactIntegrityError(
            "factor payload item and implicit factors must have the same positive width"
        )
    return item_bias, item_factors, implicit_factors
