from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.isotonic import IsotonicRegression

from letty.artifacts.errors import ArtifactExpiredError, ArtifactIntegrityError
from letty.artifacts.manifest import ArtifactManifest
from letty.artifacts.store import ArtifactStore

RELIABILITY_CURVE_ARTIFACT_KIND = "reliability_curve"
RELIABILITY_CURVE_SCHEMA_VERSION = "reliability-curve-v1"
RELIABILITY_CURVE_FILENAME = "reliability_curve.json"
MAX_RELIABILITY_CURVE_DAYS = 180


def _require_aware_utc(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


def default_reliability_curve_version(created: datetime) -> str:
    return f"reliability-{created.strftime('%Y%m%dT%H%M%SZ')}"


def _as_1d_float(values: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


@dataclass(frozen=True)
class ReliabilityCurve:
    """Piecewise-linear global map from a raw model score in [0, 1] to P(y=1).

    Derived offline from MovieLens users and versioned as an artifact. The calibration layer
    shrinks each user's isotonic curve toward this prior, which protects short histories from
    extreme probabilities.
    """

    x: tuple[float, ...]
    y: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.x) != len(self.y):
            raise ValueError("x and y must have the same length")
        if not self.x:
            raise ValueError("a reliability curve needs at least one point")
        if any(not (0.0 <= value <= 1.0) for value in (*self.x, *self.y)):
            raise ValueError("reliability curve coordinates must be in [0, 1]")
        if any(b <= a for a, b in zip(self.x, self.x[1:], strict=False)):
            raise ValueError("reliability curve x coordinates must be strictly increasing")
        if any(b < a for a, b in zip(self.y, self.y[1:], strict=False)):
            raise ValueError("reliability curve must be non-decreasing")

    @classmethod
    def from_pairs(cls, pairs: Sequence[tuple[float, float]]) -> ReliabilityCurve:
        pairs = list(pairs)
        if not pairs:
            raise ValueError("at least one (x, y) pair is required")
        return cls(
            x=tuple(float(p[0]) for p in pairs),
            y=tuple(float(p[1]) for p in pairs),
        )

    @classmethod
    def identity(cls) -> ReliabilityCurve:
        """Neutral prior for tests only; production must load the MovieLens-derived curve."""
        return cls(x=(0.0, 1.0), y=(0.0, 1.0))

    def predict(self, scores: ArrayLike) -> NDArray[np.float64]:
        values = np.asarray(scores, dtype=np.float64)
        clipped = np.clip(values, 0.0, 1.0)
        interpolated = np.interp(clipped, np.asarray(self.x), np.asarray(self.y))
        return np.asarray(interpolated, dtype=np.float64)


@dataclass(frozen=True)
class LoadedReliabilityCurve:
    manifest: ArtifactManifest
    curve: ReliabilityCurve


def encode_reliability_curve(curve: ReliabilityCurve) -> bytes:
    payload = {
        "schema_version": RELIABILITY_CURVE_SCHEMA_VERSION,
        "x": list(curve.x),
        "y": list(curve.y),
    }
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        + b"\n"
    )


def _parse_curve_payload(data: bytes) -> ReliabilityCurve:
    try:
        payload = json.loads(
            data.decode("utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"invalid JSON constant {value}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ArtifactIntegrityError(
            f"{RELIABILITY_CURVE_FILENAME} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ArtifactIntegrityError(f"{RELIABILITY_CURVE_FILENAME} must contain an object")
    if set(payload) != {"schema_version", "x", "y"}:
        raise ArtifactIntegrityError(
            f"{RELIABILITY_CURVE_FILENAME} must contain exactly schema_version, x, and y"
        )
    if payload["schema_version"] != RELIABILITY_CURVE_SCHEMA_VERSION:
        raise ArtifactIntegrityError("reliability curve manifest has an unexpected schema_version")
    x = payload["x"]
    y = payload["y"]
    if (
        not isinstance(x, list)
        or not isinstance(y, list)
        or len(x) != len(y)
        or not x
    ):
        raise ArtifactIntegrityError("reliability curve payload must contain paired x/y arrays")
    if any(
        isinstance(value, bool) or not isinstance(value, int | float)
        for value in (*x, *y)
    ):
        raise ArtifactIntegrityError("reliability curve coordinates must be numbers")
    try:
        pairs = [(float(x_value), float(y_value)) for x_value, y_value in zip(x, y, strict=True)]
        curve = ReliabilityCurve.from_pairs(pairs)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ArtifactIntegrityError(
            f"{RELIABILITY_CURVE_FILENAME} contains an invalid reliability curve"
        ) from exc
    return curve


def publish_reliability_curve(
    store: ArtifactStore,
    curve: ReliabilityCurve,
    *,
    version: str | None = None,
    created_at: datetime | None = None,
    expires_at: datetime | None = None,
) -> ArtifactManifest:
    created = (
        datetime.now(UTC)
        if created_at is None
        else _require_aware_utc(created_at, field_name="created_at")
    )
    resolved_version = (
        version if version is not None else default_reliability_curve_version(created)
    )
    resolved_expiry = (
        expires_at
        if expires_at is not None
        else created + timedelta(days=MAX_RELIABILITY_CURVE_DAYS)
    )
    resolved_expiry = _require_aware_utc(resolved_expiry, field_name="expires_at")
    if resolved_expiry <= created:
        raise ValueError("expires_at must be later than created_at")
    metadata: dict[str, Any] = {
        "schema_version": RELIABILITY_CURVE_SCHEMA_VERSION,
        "source": "movielens",
        "point_count": len(curve.x),
    }
    return store.publish(
        kind=RELIABILITY_CURVE_ARTIFACT_KIND,
        version=resolved_version,
        files={RELIABILITY_CURVE_FILENAME: encode_reliability_curve(curve)},
        metadata=metadata,
        media_types={RELIABILITY_CURVE_FILENAME: "application/json"},
        created_at=created,
        expires_at=resolved_expiry,
    )


def build_reliability_curve_artifact(
    store: ArtifactStore,
    pairs: Sequence[tuple[float, float]],
    *,
    version: str | None = None,
    created_at: datetime | None = None,
    expires_at: datetime | None = None,
) -> ArtifactManifest:
    curve = ReliabilityCurve.from_pairs(pairs)
    return publish_reliability_curve(
        store,
        curve,
        version=version,
        created_at=created_at,
        expires_at=expires_at,
    )


def load_reliability_curve(
    store: ArtifactStore,
    *,
    version: str | None = None,
    now: datetime | None = None,
) -> LoadedReliabilityCurve:
    current = (
        datetime.now(UTC)
        if now is None
        else _require_aware_utc(now, field_name="now")
    )
    if version is None:
        manifest = store.resolve(RELIABILITY_CURVE_ARTIFACT_KIND, now=current)
    else:
        manifest = store.get_manifest(RELIABILITY_CURVE_ARTIFACT_KIND, version)
        if manifest.is_expired(current):
            raise ArtifactExpiredError(
                f"artifact {RELIABILITY_CURVE_ARTIFACT_KIND!r} version {version!r} is expired"
            )

    metadata = manifest.metadata
    if metadata.get("schema_version") != RELIABILITY_CURVE_SCHEMA_VERSION:
        raise ArtifactIntegrityError("reliability curve manifest has an unexpected schema_version")
    if metadata.get("source") != "movielens":
        raise ArtifactIntegrityError("reliability curve manifest must have source 'movielens'")
    point_count = metadata.get("point_count")
    if isinstance(point_count, bool) or not isinstance(point_count, int) or point_count < 1:
        raise ArtifactIntegrityError("reliability curve manifest has an invalid point_count")
    if manifest.expires_at is None:
        raise ArtifactIntegrityError("reliability curve artifact must have an expiry timestamp")
    if manifest.expires_at - manifest.created_at > timedelta(
        days=MAX_RELIABILITY_CURVE_DAYS
    ):
        raise ArtifactIntegrityError(
            "reliability curve artifact expiry exceeds the cache limit"
        )

    actual_files = {entry.path for entry in manifest.files}
    if actual_files != {RELIABILITY_CURVE_FILENAME}:
        raise ArtifactIntegrityError(
            "reliability curve artifact must contain exactly "
            f"{RELIABILITY_CURVE_FILENAME}"
        )
    curve = _parse_curve_payload(
        store.read_bytes(
            RELIABILITY_CURVE_ARTIFACT_KIND,
            manifest.version,
            RELIABILITY_CURVE_FILENAME,
        )
    )
    if len(curve.x) != point_count:
        raise ArtifactIntegrityError(
            "reliability curve manifest point_count does not match the payload"
        )
    return LoadedReliabilityCurve(manifest=manifest, curve=curve)


@dataclass(frozen=True)
class IsotonicCalibrator:
    """User isotonic regression shrunk toward the global reliability curve.

    ``user_p = iso(score)`` and ``prior_p = prior(score)`` are blended as

        p = w * user_p + (1 - w) * prior_p,   w = n / (n + prior_strength)

    so a user with 20 calibration points keeps only half their own curve at the default
    ``prior_strength=20``, while a user with 200 points keeps most of it.
    """

    iso: IsotonicRegression
    prior: ReliabilityCurve
    prior_strength: float
    n_scores: int
    user_weight: float

    @classmethod
    def fit(
        cls,
        scores: ArrayLike,
        y: ArrayLike,
        *,
        prior: ReliabilityCurve,
        prior_strength: float = 20.0,
    ) -> IsotonicCalibrator:
        score_array = _as_1d_float(scores, "scores")
        target = _as_1d_float(y, "y")
        if score_array.shape != target.shape:
            raise ValueError("scores and y must have the same length")
        if not np.all((target == 0.0) | (target == 1.0)):
            raise ValueError("y must be binary (0/1)")
        if np.min(score_array) < 0.0 or np.max(score_array) > 1.0:
            raise ValueError("scores must be probabilities in [0, 1]")
        if prior_strength < 0:
            raise ValueError("prior_strength must be >= 0")
        n_scores = int(score_array.size)
        weight = 1.0 if prior_strength == 0 else n_scores / (n_scores + prior_strength)
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(score_array, target)
        return cls(
            iso=iso,
            prior=prior,
            prior_strength=float(prior_strength),
            n_scores=n_scores,
            user_weight=float(weight),
        )

    def predict(self, scores: ArrayLike) -> NDArray[np.float64]:
        values = np.asarray(scores, dtype=np.float64)
        if values.ndim == 0:
            values = values.reshape(1)
        if values.ndim != 1:
            raise ValueError("scores must be a scalar or one-dimensional")
        if not np.all(np.isfinite(values)):
            raise ValueError("scores must be finite")
        clipped = np.clip(values, 0.0, 1.0)
        user_p = np.asarray(self.iso.predict(clipped), dtype=np.float64)
        prior_p = self.prior.predict(clipped)
        blended = self.user_weight * user_p + (1.0 - self.user_weight) * prior_p
        return np.clip(blended, 0.0, 1.0)

    def predict_one(self, score: float) -> float:
        return float(self.predict(np.asarray([score], dtype=np.float64))[0])
