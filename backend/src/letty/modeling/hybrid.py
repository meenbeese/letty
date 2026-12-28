"""Regularised hybrid stacking with shrinkage toward a global blend."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from letty.modeling.content import (
    DEFAULT_C_GRID,
    DEFAULT_FOLDS,
    DEFAULT_SEED,
    RegularizationSelection,
    select_regularization,
)

DEFAULT_HYBRID_SHRINKAGE = 20.0


def _as_design(
    content_scores: ArrayLike,
    cf_scores: ArrayLike | None,
) -> tuple[np.ndarray, bool]:
    content = np.asarray(content_scores, dtype=np.float64)
    if content.ndim != 1:
        raise ValueError("content_scores must be one-dimensional")
    if not np.all(np.isfinite(content)):
        raise ValueError("content_scores must contain only finite values")
    if np.min(content) < 0.0 or np.max(content) > 1.0:
        raise ValueError("content_scores must be probabilities in [0, 1]")
    if cf_scores is None:
        return content.reshape(-1, 1), False
    cf = np.asarray(cf_scores, dtype=np.float64)
    if cf.shape != content.shape:
        raise ValueError("content_scores and cf_scores must have the same shape")
    if not np.all(np.isfinite(cf)):
        raise ValueError("cf_scores must contain only finite values")
    if np.min(cf) < 0.0 or np.max(cf) > 1.0:
        raise ValueError("cf_scores must be probabilities in [0, 1]")
    return np.column_stack((content, cf)), True


def _fit_stacker(
    design: np.ndarray,
    y: NDArray[np.int64],
    *,
    c: float,
    seed: int,
) -> LogisticRegression:
    model = LogisticRegression(
        alpha=1.0 / c,
        l1_ratio=0.0,
        solver="lbfgs",
        max_iter=2000,
        tol=1e-7,
        random_state=seed,
    )
    return model.fit(design, y)


def _stacker_proba(model: LogisticRegression, design: np.ndarray) -> NDArray[np.float64]:
    logits = np.asarray(model.decision_function(design), dtype=np.float64)
    return np.asarray(expit(logits), dtype=np.float64)


@dataclass(frozen=True)
class HybridStackerFit:
    model: LogisticRegression | None
    selected_c: float | None
    oof_probabilities: NDArray[np.float64] | None
    outer_selected_cs: tuple[float, ...]
    n_ratings: int
    shrink_strength: float
    user_weight: float

    def predict(
        self,
        content_scores: ArrayLike,
        cf_scores: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        design, has_cf = _as_design(content_scores, cf_scores)
        content = np.asarray(content_scores, dtype=np.float64)
        if not has_cf:
            return np.clip(content, 0.0, 1.0)
        if self.model is None:
            return np.clip(content, 0.0, 1.0)
        stacker = _stacker_proba(self.model, design)
        content = np.asarray(content_scores, dtype=np.float64)
        if has_cf:
            cf = np.asarray(cf_scores, dtype=np.float64)
            global_blend = 0.5 * content + 0.5 * cf
        else:
            global_blend = content
        return np.clip(
            self.user_weight * stacker + (1.0 - self.user_weight) * global_blend,
            0.0,
            1.0,
        )


def fit_hybrid_stacker(
    content_scores: ArrayLike,
    y: ArrayLike,
    *,
    cf_scores: ArrayLike | None = None,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    outer_splits: int = DEFAULT_FOLDS,
    inner_splits: int = DEFAULT_FOLDS,
    seed: int = DEFAULT_SEED,
    shrink_strength: float = DEFAULT_HYBRID_SHRINKAGE,
) -> HybridStackerFit:
    """Nested-CV logistic stacker with shrinkage toward content or the 50/50 blend."""
    design, has_cf = _as_design(content_scores, cf_scores)
    target = np.asarray(y)
    if target.ndim != 1:
        raise ValueError("y must be one-dimensional")
    target_float = target.astype(np.float64)
    if not np.all((target_float == 0.0) | (target_float == 1.0)):
        raise ValueError("y must be binary (0/1)")
    target_int = target_float.astype(np.int64)
    if design.shape[0] != target_int.shape[0]:
        raise ValueError("scores and y must have the same number of rows")
    if not np.isfinite(shrink_strength) or shrink_strength < 0:
        raise ValueError("shrink_strength must be finite and >= 0")

    counts = np.bincount(target_int, minlength=2)
    if not has_cf:
        return HybridStackerFit(
            model=None,
            selected_c=None,
            oof_probabilities=None,
            outer_selected_cs=(),
            n_ratings=int(target_int.size),
            shrink_strength=float(shrink_strength),
            user_weight=1.0,
        )
    if outer_splits < 2 or outer_splits > int(counts.min()):
        raise ValueError("outer_splits cannot be supported by the target class counts")

    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    oof = np.full(target_int.shape[0], np.nan, dtype=np.float64)
    selected_cs: list[float] = []
    for fold_number, (train_idx, valid_idx) in enumerate(outer.split(design, target_int)):
        train_counts = np.bincount(target_int[train_idx], minlength=2)
        inner = min(inner_splits, int(train_counts.min()))
        selection = select_regularization(
            sparse.csr_matrix(design[train_idx]),
            target_int[train_idx],
            c_grid=c_grid,
            cv_splits=inner,
            seed=seed + fold_number + 1,
        )
        selected_cs.append(selection.c)
        model = _fit_stacker(design[train_idx], target_int[train_idx], c=selection.c, seed=seed)
        oof[valid_idx] = _stacker_proba(model, design[valid_idx])
    if not np.isfinite(oof).all():
        raise RuntimeError("hybrid nested CV did not produce a score for every rating")

    final_cv = min(inner_splits, int(counts.min()))
    final_selection: RegularizationSelection = select_regularization(
        sparse.csr_matrix(design),
        target_int,
        c_grid=c_grid,
        cv_splits=final_cv,
        seed=seed,
    )
    final_model = _fit_stacker(design, target_int, c=final_selection.c, seed=seed)
    user_weight = (
        1.0
        if shrink_strength == 0
        else target_int.size / (target_int.size + shrink_strength)
    )
    return HybridStackerFit(
        model=final_model,
        selected_c=final_selection.c,
        oof_probabilities=oof,
        outer_selected_cs=tuple(selected_cs),
        n_ratings=int(target_int.size),
        shrink_strength=float(shrink_strength),
        user_weight=float(user_weight),
    )
