from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.isotonic import IsotonicRegression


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
