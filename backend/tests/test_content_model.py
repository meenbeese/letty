from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse
from sklearn.metrics import log_loss

from letty.modeling.calibration import ReliabilityCurve
from letty.modeling.content import (
    DEFAULT_C_GRID,
    IneligibleUserError,
    eligibility_reason,
    fit_content_model,
    nested_oof_probabilities,
    select_regularization,
    strongest_contributions,
    train_calibrated_content_model,
)


def _signal_data(seed: int = 7, n: int = 80) -> tuple[sparse.csr_matrix, np.ndarray]:
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    noise = rng.normal(size=n)
    y = (signal + 0.35 * noise > 0).astype(int)
    # Ensure a comfortably stratified target.
    if y.sum() < 10 or (1 - y).sum() < 10:
        raise AssertionError("test fixture lost class balance")
    columns = [
        signal,
        rng.normal(size=n),
        rng.normal(size=n),
        np.where(y == 1, 1.0, 0.0) + rng.normal(scale=0.3, size=n),
    ]
    return sparse.csr_matrix(np.column_stack(columns)), y


def test_eligibility_reasons() -> None:
    assert eligibility_reason(np.zeros(19, dtype=int)) == "too_few_ratings"
    assert eligibility_reason(np.ones(25, dtype=int)) == "single_class"
    few_positives = np.array([1, 1, 1, 1] + [0] * 16)
    assert eligibility_reason(few_positives) == "too_few_per_class"
    assert eligibility_reason(np.array([1] * 5 + [0] * 15)) is None
    assert eligibility_reason(np.array([1] * 10 + [0] * 10)) is None

    with pytest.raises(IneligibleUserError) as exc_info:
        fit_content_model(sparse.csr_matrix(np.eye(19)), [i % 2 for i in range(19)])
    assert exc_info.value.reason == "too_few_ratings"

    with pytest.raises(IneligibleUserError) as exc_info:
        fit_content_model(sparse.csr_matrix(np.eye(20)), np.ones(20, dtype=int))
    assert exc_info.value.reason == "single_class"


def test_select_regularization_returns_grid_member_with_all_scores() -> None:
    X, y = _signal_data()
    selection = select_regularization(X, y, c_grid=DEFAULT_C_GRID, cv_splits=5, seed=1)
    assert selection.c in DEFAULT_C_GRID
    assert [c for c, _ in selection.scores] == list(DEFAULT_C_GRID)
    assert selection.cv_log_loss == min(score for _, score in selection.scores)


def test_select_regularization_prefers_smaller_c_on_tie() -> None:
    rng = np.random.default_rng(0)
    X = sparse.csr_matrix(rng.normal(size=(40, 2)))
    y = np.array([0, 1] * 20)
    selection = select_regularization(X, y, c_grid=(10.0, 0.1, 1.0), cv_splits=2, seed=3)
    # With no signal, very strong regularization wins or ties and smaller C is preferred.
    assert selection.c == 0.1


def test_nested_cv_produces_unbiased_usable_oof_scores() -> None:
    X, y = _signal_data()
    oof = nested_oof_probabilities(X, y, c_grid=(0.1, 1.0, 10.0), seed=42)
    assert oof.probabilities.shape == y.shape
    assert np.all((oof.probabilities > 0.0) & (oof.probabilities < 1.0))
    assert len(oof.outer_selected_cs) == 5
    assert all(c in (0.1, 1.0, 10.0) for c in oof.outer_selected_cs)
    # The synthetic signal is learnable out of fold.
    assert np.corrcoef(oof.probabilities, y)[0, 1] > 0.55
    assert np.mean((oof.probabilities > 0.5) == y) > 0.75


def test_minimum_size_user_with_five_per_class_is_supported() -> None:
    rng = np.random.default_rng(11)
    n = 20
    signal = rng.normal(size=n)
    y = np.array([1] * 5 + [0] * 15)
    # Make the minority class clearly separable so 5-fold CV is stable.
    signal[:5] = np.abs(signal[:5]) + 2.0
    signal[5:] = -np.abs(signal[5:]) - 1.0
    X = sparse.csr_matrix(np.column_stack([signal, rng.normal(size=n)]))
    fit = fit_content_model(X, y, outer_splits=5, inner_splits=5, seed=3)
    assert fit.oof.probabilities.shape == (20,)
    assert fit.n_ratings == 20
    assert len(fit.oof.outer_selected_cs) == 5


def test_fully_separable_user_has_confident_out_of_fold_predictions() -> None:
    n = 40
    signal = np.array([-1.0] * 20 + [1.0] * 20)
    y = np.array([0] * 20 + [1] * 20)
    X = sparse.csr_matrix(np.column_stack([signal, np.zeros(n)]))

    oof = nested_oof_probabilities(
        X,
        y,
        c_grid=(0.01, 0.1, 1.0, 10.0),
        outer_splits=5,
        inner_splits=5,
        seed=17,
    )

    assert oof.probabilities.shape == y.shape
    assert np.all((oof.probabilities >= 0.0) & (oof.probabilities <= 1.0))
    assert np.mean((oof.probabilities >= 0.5) == y) == 1.0
    assert np.mean(oof.probabilities[:20]) < 0.1
    assert np.mean(oof.probabilities[20:]) > 0.9
    assert len(oof.outer_selected_cs) == 5


def test_pure_noise_user_has_no_out_of_fold_signal() -> None:
    rng = np.random.default_rng(12345)
    n = 100
    y = np.array([0, 1] * (n // 2), dtype=np.int64)
    rng.shuffle(y)
    X = sparse.csr_matrix(rng.normal(size=(n, 12)))

    oof = nested_oof_probabilities(
        X,
        y,
        c_grid=(0.01, 0.1, 1.0, 10.0),
        outer_splits=5,
        inner_splits=5,
        seed=23,
    )

    accuracy = float(np.mean((oof.probabilities >= 0.5) == y))
    correlation = float(np.corrcoef(oof.probabilities, y)[0, 1])
    assert oof.probabilities.shape == y.shape
    assert np.all((oof.probabilities >= 0.0) & (oof.probabilities <= 1.0))
    assert abs(accuracy - 0.5) < 0.2
    assert abs(correlation) < 0.25
    assert log_loss(y, oof.probabilities, labels=[0, 1]) < 0.75


def test_outer_fold_target_is_never_used_for_training() -> None:
    """Unique one-hot rows make leakage obvious: in-fold fitting would score near-perfectly."""
    n = 60
    X = sparse.eye(n, format="csr")
    y = np.array([0, 1] * (n // 2))
    oof = nested_oof_probabilities(
        X, y, c_grid=(0.01, 0.1, 1.0, 10.0), outer_splits=5, inner_splits=5, seed=5
    )
    # An unseen one-hot row carries no training information, so predictions stay near base rate.
    assert log_loss(y, oof.probabilities, labels=[0, 1]) > 0.55
    assert np.all(np.abs(oof.probabilities - 0.5) < 0.25)


def test_full_fit_refits_and_calibrates_toward_prior() -> None:
    X, y = _signal_data(n=120)
    prior = ReliabilityCurve.from_pairs([(0.0, 0.05), (0.5, 0.5), (1.0, 0.95)])
    fitted = train_calibrated_content_model(
        X, y, prior=prior, prior_strength=20.0, c_grid=(0.1, 1.0), seed=9
    )
    assert fitted.content.selected_c in (0.1, 1.0)
    raw_oof = fitted.content.oof.probabilities
    calibrated_oof = fitted.calibrator.predict(raw_oof)
    assert fitted.calibrator.n_scores == y.size
    assert fitted.calibrator.user_weight == pytest.approx(120 / 140)
    assert np.all((calibrated_oof >= 0.0) & (calibrated_oof <= 1.0))

    probs = fitted.predict_proba(X[:5])
    assert probs.shape == (5,)
    assert np.all((probs > 0.0) & (probs < 1.0))
    # Display capping (95%) is a serving concern, not a probability-layer clamp.
    # Predictions are non-decreasing as raw scores rise.
    sorted_raw = np.sort(np.linspace(0.0, 1.0, 11))
    cal = fitted.calibrator.predict(sorted_raw)
    assert np.all(np.diff(cal) >= -1e-12)


def test_stronger_prior_shrinks_user_calibration_more() -> None:
    X, y = _signal_data(n=100)
    prior = ReliabilityCurve.identity()
    weak = train_calibrated_content_model(X, y, prior=prior, prior_strength=0.0, seed=2)
    strong = train_calibrated_content_model(X, y, prior=prior, prior_strength=1000.0, seed=2)
    raw = weak.content.oof.probabilities
    weak_p = weak.calibrator.predict(raw[:10])
    strong_p = strong.calibrator.predict(raw[:10])
    raw_p = raw[:10]
    assert np.allclose(weak_p, weak.calibrator.iso.predict(raw_p))
    # Near-total shrinkage leaves predictions close to the prior curve (identity here).
    assert np.allclose(strong_p, raw_p, atol=0.03)


def test_calibrated_model_rejects_ineligible_user() -> None:
    X = sparse.csr_matrix(np.eye(20))
    with pytest.raises(IneligibleUserError):
        train_calibrated_content_model(
            X, np.array([1] * 2 + [0] * 18), prior=ReliabilityCurve.identity()
        )


def test_strongest_contributions_are_sorted_positive_coefficient_products() -> None:
    X, y = _signal_data(n=60)
    fit = fit_content_model(X, y, c_grid=(0.1, 1.0), seed=4)
    names = ["signal", "noise_a", "noise_b", "leak_free_extra"]
    contributions = strongest_contributions(fit.model, names, X[0], top_k=2)
    assert len(contributions) <= 2
    assert all(c.contribution > 0 for c in contributions)
    assert contributions == sorted(contributions, key=lambda c: (-c.contribution, c.feature))

    with pytest.raises(ValueError):
        strongest_contributions(fit.model, names, X[:2], top_k=2)
