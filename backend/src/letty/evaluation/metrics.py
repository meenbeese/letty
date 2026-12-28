"""Metric implementations for offline recommendation evaluation.

All ranking metrics use binary relevance (a held-out rating at or above the 3.5-star
threshold is relevant). Probability metrics expect calibrated binary probabilities.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np


def _validate_k(k: int, *, name: str) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"{name} must be an integer >= 1")


def _as_probability_arrays(
    probabilities: Sequence[float] | np.ndarray,
    outcomes: Sequence[int] | Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    probs = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(outcomes, dtype=np.float64)
    if probs.ndim != 1 or targets.ndim != 1:
        raise ValueError("probabilities and outcomes must be one-dimensional")
    if probs.shape != targets.shape:
        raise ValueError("probabilities and outcomes must have the same length")
    if probs.size == 0:
        raise ValueError("at least one prediction is required")
    if not np.all(np.isfinite(probs)):
        raise ValueError("probabilities must be finite")
    if np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("probabilities must be between 0 and 1")
    if not np.all((targets == 0.0) | (targets == 1.0)):
        raise ValueError("outcomes must be binary (0/1)")
    return probs, targets


def ndcg_at_k(
    ranked_ids: Sequence[int],
    relevant_ids: Iterable[int],
    *,
    k: int = 10,
) -> float:
    """Binary-relevance NDCG@k for one ranked list.

    Returns 0.0 when the user has no relevant items. ``ranked_ids`` is treated as the
    ordered top list; only its first ``k`` positions contribute.
    """
    _validate_k(k, name="k")
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    dcg = 0.0
    for position, item_id in enumerate(ranked_ids[:k], start=1):
        if item_id in relevant:
            dcg += 1.0 / math.log2(position + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(position + 1) for position in range(1, ideal_hits + 1))
    if idcg <= 0.0:
        return 0.0
    return float(dcg / idcg)


def recall_at_k(
    ranked_ids: Sequence[int],
    relevant_ids: Iterable[int],
    *,
    k: int = 20,
) -> float:
    """Fraction of relevant items recovered in the top k of one ranked list."""
    _validate_k(k, name="k")
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    hits = {item_id for item_id in ranked_ids[:k] if item_id in relevant}
    return float(len(hits) / len(relevant))


def brier_score(
    probabilities: Sequence[float] | np.ndarray,
    outcomes: Sequence[int] | Sequence[float] | np.ndarray,
) -> float:
    """Mean squared error between predicted probabilities and binary outcomes."""
    probs, targets = _as_probability_arrays(probabilities, outcomes)
    return float(np.mean((probs - targets) ** 2))


def expected_calibration_error(
    probabilities: Sequence[float] | np.ndarray,
    outcomes: Sequence[int] | Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Equal-width binned expected calibration error (ECE).

    Probabilities equal to 1.0 fall into the last bin. Empty bins are ignored.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be an integer >= 1")
    probs, targets = _as_probability_arrays(probabilities, outcomes)
    bin_indices = np.minimum((probs * n_bins).astype(np.int64), n_bins - 1)
    total = float(probs.size)
    ece = 0.0
    for bin_index in range(n_bins):
        mask = bin_indices == bin_index
        count = int(np.count_nonzero(mask))
        if count == 0:
            continue
        confidence = float(np.mean(probs[mask]))
        accuracy = float(np.mean(targets[mask]))
        ece += (count / total) * abs(accuracy - confidence)
    return float(ece)
