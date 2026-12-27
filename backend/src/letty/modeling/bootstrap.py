"""Bootstrap confidence intervals for recommendation probabilities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse

from letty.modeling.calibration import ReliabilityCurve
from letty.modeling.content import (
    DEFAULT_C_GRID,
    DEFAULT_SEED,
    eligibility_reason,
    train_calibrated_content_model,
)
from letty.modeling.hybrid import fit_hybrid_stacker

DEFAULT_BOOTSTRAP_RESAMPLES = 200


def bootstrap_recommendation_intervals(
    training_matrix: sparse.csr_matrix,
    target: ArrayLike,
    candidate_matrix: sparse.csr_matrix,
    *,
    reliability_curve: ReliabilityCurve,
    prior_strength: float = 20.0,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    seed: int = DEFAULT_SEED,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    cf_oof: ArrayLike | None = None,
    candidate_cf_scores: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return 2.5th/97.5th percentile intervals for candidate probabilities."""
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError("resamples must be an integer >= 1")
    target_array = np.asarray(target, dtype=np.int64)
    if target_array.ndim != 1:
        raise ValueError("target must be one-dimensional")
    if training_matrix.shape[0] != target_array.shape[0]:
        raise ValueError("training_matrix and target must have the same number of rows")

    rng = np.random.default_rng(seed)
    predictions: list[np.ndarray] = []
    n_rows = target_array.shape[0]
    cf_oof_array = (
        None
        if cf_oof is None
        else np.asarray(cf_oof, dtype=np.float64)
    )
    candidate_cf_array = (
        None
        if candidate_cf_scores is None
        else np.asarray(candidate_cf_scores, dtype=np.float64)
    )

    for resample in range(resamples):
        sample_idx = rng.choice(n_rows, size=n_rows, replace=True)
        sampled_target = target_array[sample_idx]
        if eligibility_reason(sampled_target) is not None:
            continue
        try:
            sampled_fit = train_calibrated_content_model(
                training_matrix[sample_idx],
                sampled_target,
                prior=reliability_curve,
                prior_strength=prior_strength,
                c_grid=c_grid,
                seed=seed + resample + 1,
            )
        except Exception:
            continue

        content_scores = np.asarray(
            sampled_fit.predict_proba(candidate_matrix),
            dtype=np.float64,
        )
        if (
            cf_oof_array is not None
            and cf_oof_array.shape == target_array.shape
            and np.isfinite(cf_oof_array).all()
            and candidate_cf_array is not None
            and candidate_cf_array.shape == (candidate_matrix.shape[0],)
        ):
            try:
                sampled_hybrid = fit_hybrid_stacker(
                    sampled_fit.content.oof.probabilities,
                    sampled_target,
                    cf_scores=cf_oof_array[sample_idx],
                    c_grid=c_grid,
                    seed=seed + resample + 1,
                )
                final_scores = content_scores.copy()
                for candidate_index, candidate_cf in enumerate(candidate_cf_array):
                    if np.isfinite(candidate_cf):
                        final_scores[candidate_index] = sampled_hybrid.predict(
                            np.asarray([content_scores[candidate_index]], dtype=np.float64),
                            np.asarray([candidate_cf], dtype=np.float64),
                        )[0]
            except Exception:
                final_scores = content_scores
        else:
            final_scores = content_scores

        if np.isfinite(final_scores).all():
            predictions.append(np.clip(final_scores, 0.0, 1.0))

    if not predictions:
        return (
            np.full(candidate_matrix.shape[0], np.nan, dtype=np.float64),
            np.full(candidate_matrix.shape[0], np.nan, dtype=np.float64),
        )
    samples = np.vstack(predictions)
    low = np.quantile(samples, 0.025, axis=0)
    high = np.quantile(samples, 0.975, axis=0)
    return (
        np.clip(np.asarray(low, dtype=np.float64), 0.0, 1.0),
        np.clip(np.asarray(high, dtype=np.float64), 0.0, 1.0),
    )
