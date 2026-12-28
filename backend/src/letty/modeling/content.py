from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from letty.modeling.calibration import IsotonicCalibrator, ReliabilityCurve

DEFAULT_C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
DEFAULT_FOLDS = 5
DEFAULT_SEED = 42
MIN_RATINGS = 20
MIN_PER_CLASS = 5  # five-fold outer CV needs at least one positive and negative per fold

IneligibilityReason = Literal[
    "too_few_ratings",
    "single_class",
    "too_few_per_class",
]


class IneligibleUserError(ValueError):
    """Raised when a user's ratings cannot support the required nested 5-fold procedure."""

    def __init__(self, reason: IneligibilityReason, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class InsufficientDataError(ValueError):
    """Raised when a CV split cannot be stratified."""


def as_binary_target(y: ArrayLike) -> NDArray[np.int64]:
    target = np.asarray(y)
    if target.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if target.dtype == bool:
        return target.astype(np.int64)
    target_float = target.astype(np.float64)
    if not np.all((target_float == 0.0) | (target_float == 1.0)):
        raise ValueError("y must be binary (0/1)")
    return target_float.astype(np.int64)


def _as_csr(X: ArrayLike | sparse.spmatrix) -> sparse.csr_matrix:
    matrix = (
        cast(sparse.spmatrix, X).tocsr()
        if sparse.issparse(X)
        else sparse.csr_matrix(X)
    )
    if matrix.dtype != np.float64:
        matrix = matrix.astype(np.float64)
    if matrix.ndim != 2:
        raise ValueError("X must be two-dimensional")
    if matrix.data.size and not np.all(np.isfinite(matrix.data)):
        raise ValueError("X must contain only finite values")
    return matrix


def eligibility_reason(
    y: ArrayLike,
    *,
    min_ratings: int = MIN_RATINGS,
    min_per_class: int = MIN_PER_CLASS,
) -> IneligibilityReason | None:
    """Return why a user cannot be scored, or None when eligible.

    On top of the spec's ≥20 ratings and both classes, five-fold nested CV needs at least
    ``min_per_class`` positives and negatives so every outer fold is stratified.
    """
    target = as_binary_target(y)
    if target.size < min_ratings:
        return "too_few_ratings"
    positives = int(target.sum())
    negatives = int(target.size - positives)
    if positives == 0 or negatives == 0:
        return "single_class"
    if min(positives, negatives) < min_per_class:
        return "too_few_per_class"
    return None


def _ensure_eligible(y: NDArray[np.int64], min_ratings: int, min_per_class: int) -> None:
    reason = eligibility_reason(y, min_ratings=min_ratings, min_per_class=min_per_class)
    if reason == "too_few_ratings":
        raise IneligibleUserError(
            reason, f"at least {min_ratings} usable ratings are required; found {y.size}"
        )
    if reason == "single_class":
        raise IneligibleUserError(
            reason, "ratings must include both ≥3.5★ and <3.5★ examples"
        )
    if reason == "too_few_per_class":
        positives = int(y.sum())
        raise IneligibleUserError(
            reason,
            f"at least {min_per_class} positive and {min_per_class} negative ratings are "
            f"required for 5-fold CV; found {positives} positive and {y.size - positives} negative",
        )


def _fit_logistic(
    X: sparse.csr_matrix, y: NDArray[np.int64], *, c: float, seed: int
) -> LogisticRegression:
    model = LogisticRegression(
        alpha=1.0 / c,  # sklearn >= 1.10 replaced inverse strength C with alpha=1/C
        l1_ratio=0.0,  # explicit L2
        solver="lbfgs",
        max_iter=2000,
        tol=1e-7,
        random_state=seed,
    )
    return model.fit(X, y)


def _positive_proba(model: LogisticRegression, X: sparse.csr_matrix) -> NDArray[np.float64]:
    # decision_function is log-odds for binary logistic regression.
    logits = np.asarray(model.decision_function(X), dtype=np.float64)
    return np.asarray(expit(logits), dtype=np.float64)


def _validate_c_grid(c_grid: Sequence[float]) -> tuple[float, ...]:
    grid = tuple(float(c) for c in c_grid)
    if not grid:
        raise ValueError("c_grid must not be empty")
    if any(not np.isfinite(c) or c <= 0 for c in grid):
        raise ValueError("every C value must be finite and > 0")
    return tuple(sorted(set(grid)))


@dataclass(frozen=True)
class RegularizationSelection:
    c: float
    cv_log_loss: float
    scores: tuple[tuple[float, float], ...]


def select_regularization(
    X: ArrayLike | sparse.spmatrix,
    y: ArrayLike,
    *,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    cv_splits: int = DEFAULT_FOLDS,
    seed: int = DEFAULT_SEED,
) -> RegularizationSelection:
    """Choose L2 strength C by stratified k-fold CV, minimising out-of-fold log loss.

    Simpler (smaller C, stronger L2) wins ties. The fold assignment is shared across all C
    values so comparisons are paired.
    """
    matrix = _as_csr(X)
    target = as_binary_target(y)
    if matrix.shape[0] != target.shape[0]:
        raise ValueError("X and y have different numbers of rows")
    grid = _validate_c_grid(c_grid)
    if cv_splits < 2:
        raise InsufficientDataError("cv_splits must be >= 2")
    counts = np.bincount(target, minlength=2)
    actual_splits = min(cv_splits, int(counts.min()))
    if actual_splits < 2:
        raise InsufficientDataError(
            "regularization selection needs at least 2 positives and 2 negatives "
            f"(found {counts[0]} negative, {counts[1]} positive)"
        )

    splitter = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(matrix, target))

    losses: list[float] = []
    for c in grid:
        fold_losses: list[float] = []
        for train_idx, valid_idx in folds:
            model = _fit_logistic(matrix[train_idx], target[train_idx], c=c, seed=seed)
            proba = _positive_proba(model, matrix[valid_idx])
            fold_losses.append(float(log_loss(target[valid_idx], proba, labels=[0, 1])))
        losses.append(float(np.mean(fold_losses)))

    best_index = 0
    for i in range(1, len(losses)):
        if losses[i] < losses[best_index] - 1e-12:
            best_index = i
    return RegularizationSelection(
        c=grid[best_index],
        cv_log_loss=losses[best_index],
        scores=tuple(zip(grid, losses, strict=True)),
    )


@dataclass(frozen=True)
class NestedOOF:
    """Outer-fold out-of-sample probabilities from nested CV."""

    probabilities: NDArray[np.float64]
    outer_selected_cs: tuple[float, ...]
    outer_splits: int
    seed: int


def nested_oof_probabilities(
    X: ArrayLike | sparse.spmatrix,
    y: ArrayLike,
    *,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    outer_splits: int = DEFAULT_FOLDS,
    inner_splits: int = DEFAULT_FOLDS,
    seed: int = DEFAULT_SEED,
    min_ratings: int = MIN_RATINGS,
    min_per_class: int = MIN_PER_CLASS,
) -> NestedOOF:
    """Generate unbiased outer-fold scores using nested CV.

    For every outer fold, C is selected only on that fold's training data via inner CV,
    then the base model is fit on the outer-training rows and scores the held-out fold.
    The fold being scored never participates in model selection or fitting.
    """
    matrix = _as_csr(X)
    target = as_binary_target(y)
    if matrix.shape[0] != target.shape[0]:
        raise ValueError("X and y have different numbers of rows")
    _ensure_eligible(target, min_ratings, min_per_class)
    if outer_splits < 2:
        raise InsufficientDataError("outer_splits must be >= 2")
    counts = np.bincount(target, minlength=2)
    if outer_splits > int(counts.min()):
        raise InsufficientDataError(
            f"outer_splits={outer_splits} exceeds the minority class count {int(counts.min())}"
        )

    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    probabilities = np.full(target.shape[0], np.nan, dtype=np.float64)
    selected_cs: list[float] = []

    for fold_number, (train_idx, valid_idx) in enumerate(outer.split(matrix, target)):
        y_train = target[train_idx]
        train_counts = np.bincount(y_train, minlength=2)
        inner = min(inner_splits, int(train_counts.min()))
        selection = select_regularization(
            matrix[train_idx],
            y_train,
            c_grid=c_grid,
            cv_splits=inner,
            seed=seed + fold_number + 1,
        )
        selected_cs.append(selection.c)
        model = _fit_logistic(matrix[train_idx], y_train, c=selection.c, seed=seed + fold_number)
        probabilities[valid_idx] = _positive_proba(model, matrix[valid_idx])

    if not np.all(np.isfinite(probabilities)):
        raise RuntimeError("nested CV did not produce a score for every rating")
    return NestedOOF(
        probabilities=probabilities,
        outer_selected_cs=tuple(selected_cs),
        outer_splits=outer_splits,
        seed=seed,
    )


@dataclass(frozen=True)
class ContentModelFit:
    model: LogisticRegression
    selected_c: float
    oof: NestedOOF
    n_ratings: int
    min_per_class: int

    def predict_proba(self, X: ArrayLike | sparse.spmatrix) -> NDArray[np.float64]:
        return _positive_proba(self.model, _as_csr(X))

    def predict_logit(self, X: ArrayLike | sparse.spmatrix) -> NDArray[np.float64]:
        return np.asarray(self.model.decision_function(_as_csr(X)), dtype=np.float64)


def fit_content_model(
    X: ArrayLike | sparse.spmatrix,
    y: ArrayLike,
    *,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    outer_splits: int = DEFAULT_FOLDS,
    inner_splits: int = DEFAULT_FOLDS,
    seed: int = DEFAULT_SEED,
    min_ratings: int = MIN_RATINGS,
    min_per_class: int = MIN_PER_CLASS,
) -> ContentModelFit:
    """Fit the per-user content model and its nested out-of-fold scores.

    Steps:
      1. Nested CV yields outer-fold probabilities for calibration.
      2. A final CV on all ratings selects C for the production refit.
      3. The model is refit on all usable ratings.
    """
    matrix = _as_csr(X)
    target = as_binary_target(y)
    if matrix.shape[0] != target.shape[0]:
        raise ValueError("X and y have different numbers of rows")
    _ensure_eligible(target, min_ratings, min_per_class)

    oof = nested_oof_probabilities(
        matrix,
        target,
        c_grid=c_grid,
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        seed=seed,
        min_ratings=min_ratings,
        min_per_class=min_per_class,
    )
    counts = np.bincount(target, minlength=2)
    final_cv = min(DEFAULT_FOLDS, int(counts.min()))
    final_selection = select_regularization(
        matrix, target, c_grid=c_grid, cv_splits=final_cv, seed=seed
    )
    model = _fit_logistic(matrix, target, c=final_selection.c, seed=seed)
    return ContentModelFit(
        model=model,
        selected_c=final_selection.c,
        oof=oof,
        n_ratings=int(target.size),
        min_per_class=min_per_class,
    )


@dataclass(frozen=True)
class CalibratedContentFit:
    content: ContentModelFit
    calibrator: IsotonicCalibrator

    def predict_proba(self, X: ArrayLike | sparse.spmatrix) -> NDArray[np.float64]:
        raw = self.content.predict_proba(X)
        return np.asarray(self.calibrator.predict(raw), dtype=np.float64)

    def predict_one(self, X: ArrayLike | sparse.spmatrix) -> float:
        return float(self.predict_proba(X)[0])


def train_calibrated_content_model(
    X: ArrayLike | sparse.spmatrix,
    y: ArrayLike,
    *,
    prior: ReliabilityCurve,
    prior_strength: float = 20.0,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    outer_splits: int = DEFAULT_FOLDS,
    inner_splits: int = DEFAULT_FOLDS,
    seed: int = DEFAULT_SEED,
    min_ratings: int = MIN_RATINGS,
    min_per_class: int = MIN_PER_CLASS,
) -> CalibratedContentFit:
    """Nested OOF content scores -> isotonic calibration -> refit on all ratings."""
    content = fit_content_model(
        X,
        y,
        c_grid=c_grid,
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        seed=seed,
        min_ratings=min_ratings,
        min_per_class=min_per_class,
    )
    calibrator = IsotonicCalibrator.fit(
        content.oof.probabilities,
        y,
        prior=prior,
        prior_strength=prior_strength,
    )
    return CalibratedContentFit(content=content, calibrator=calibrator)


@dataclass(frozen=True)
class FeatureContribution:
    feature: str
    contribution: float


def strongest_contributions(
    model: LogisticRegression,
    feature_names: Sequence[str],
    x_row: ArrayLike | sparse.spmatrix,
    *,
    top_k: int = 3,
    positive_only: bool = True,
) -> list[FeatureContribution]:
    """Largest coefficient × feature-value terms for one film, used as UI evidence."""
    matrix = _as_csr(x_row)
    if matrix.shape[0] != 1:
        raise ValueError("x_row must contain exactly one film")
    coefficients = np.asarray(model.coef_, dtype=np.float64).reshape(-1)
    if matrix.shape[1] != coefficients.size or len(feature_names) != coefficients.size:
        raise ValueError("feature dimensions do not match the fitted model")
    row = matrix.toarray().reshape(-1)
    contributions = row * coefficients
    items = [
        FeatureContribution(feature=feature_names[i], contribution=float(contributions[i]))
        for i in range(contributions.size)
        if contributions[i] != 0.0 and (not positive_only or contributions[i] > 0.0)
    ]
    items.sort(key=lambda item: (-item.contribution, item.feature))
    return items[: max(top_k, 0)]
