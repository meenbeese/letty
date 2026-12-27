from __future__ import annotations

import numpy as np
import pytest

from letty.modeling.calibration import IsotonicCalibrator, ReliabilityCurve


def test_reliability_curve_interpolates_and_clips() -> None:
    prior = ReliabilityCurve.from_pairs([(0.0, 0.1), (0.5, 0.4), (1.0, 0.9)])
    result = prior.predict(np.array([-1.0, 0.0, 0.25, 0.5, 1.0, 2.0]))
    assert np.allclose(result, [0.1, 0.1, 0.25, 0.4, 0.9, 0.9])


def test_reliability_curve_validation() -> None:
    with pytest.raises(ValueError):
        ReliabilityCurve.from_pairs([])
    with pytest.raises(ValueError):
        ReliabilityCurve(x=(0.0, 0.5), y=(0.2,))
    with pytest.raises(ValueError):
        ReliabilityCurve(x=(0.5, 0.5), y=(0.2, 0.3))
    with pytest.raises(ValueError):
        ReliabilityCurve(x=(0.0, 1.0), y=(0.5, 0.4))
    with pytest.raises(ValueError):
        ReliabilityCurve(x=(-0.1, 1.0), y=(0.0, 1.0))
    with pytest.raises(ValueError):
        ReliabilityCurve(x=(0.0, 1.0), y=(0.0, 1.1))


def test_isotonic_calibration_without_shrinkage_recovers_monotone_blocks() -> None:
    scores = np.array([0.1, 0.2, 0.1, 0.2, 0.8, 0.9, 0.8, 0.9])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    calibrator = IsotonicCalibrator.fit(
        scores, y, prior=ReliabilityCurve.identity(), prior_strength=0.0
    )
    assert calibrator.user_weight == 1.0
    predictions = calibrator.predict([0.1, 0.2, 0.8, 0.9])
    assert np.allclose(predictions, [0.0, 0.0, 1.0, 1.0])
    # Monotonicity and clipping outside the observed score range.
    assert calibrator.predict_one(-2.0) == 0.0
    assert calibrator.predict_one(5.0) == 1.0


def test_shrinkage_blends_user_isotonic_with_prior_by_sample_size() -> None:
    prior = ReliabilityCurve.from_pairs([(0.0, 0.1), (1.0, 0.9)])
    scores = np.array([0.2] * 10 + [0.8] * 10)
    y = np.array([0] * 10 + [1] * 10)
    calibrator = IsotonicCalibrator.fit(scores, y, prior=prior, prior_strength=20.0)
    assert calibrator.n_scores == 20
    assert calibrator.user_weight == pytest.approx(20 / 40)
    assert calibrator.prior_strength == 20.0

    # At score 0.2: user iso = 0.0, prior = 0.1 * 0.8 + 0.1 = 0.26 -> 0.5*0 + 0.5*0.26.
    assert calibrator.predict_one(0.2) == pytest.approx(0.13)
    # At score 0.8: user iso = 1.0, prior = 0.1 * 0.8 + 0.9 = 0.74 -> 0.5 + 0.37.
    assert calibrator.predict_one(0.8) == pytest.approx(0.87)

    large = IsotonicCalibrator.fit(scores, y, prior=prior, prior_strength=0.0)
    assert large.user_weight == 1.0


def test_isotonic_is_monotone_and_bounded_for_noisy_data() -> None:
    rng = np.random.default_rng(3)
    scores = rng.uniform(size=100)
    y = (rng.uniform(size=100) < scores).astype(int)
    calibrator = IsotonicCalibrator.fit(
        scores, y, prior=ReliabilityCurve.identity(), prior_strength=10.0
    )
    grid = np.linspace(-0.5, 1.5, 101)
    predictions = calibrator.predict(grid)
    assert np.all((predictions >= 0.0) & (predictions <= 1.0))
    assert np.all(np.diff(predictions) >= -1e-12)


def test_calibrator_input_validation() -> None:
    prior = ReliabilityCurve.identity()
    with pytest.raises(ValueError):
        IsotonicCalibrator.fit([0.1, 0.2], [0, 1], prior=prior, prior_strength=-1)
    with pytest.raises(ValueError):
        IsotonicCalibrator.fit([0.1, 0.2], [0, 0.5], prior=prior)
    with pytest.raises(ValueError):
        IsotonicCalibrator.fit([0.1, 1.2], [0, 1], prior=prior)
    with pytest.raises(ValueError):
        IsotonicCalibrator.fit([0.1], [0, 1], prior=prior)
    calibrator = IsotonicCalibrator.fit([0.1, 0.9], [0, 1], prior=prior)
    with pytest.raises(ValueError):
        calibrator.predict([0.5, float("nan")])
    with pytest.raises(ValueError):
        calibrator.predict([[0.5, 0.6]])
