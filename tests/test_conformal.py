import numpy as np
import pytest

from driftsense.evaluate.conformal import ConformalCalibrator, false_alarm_rate


def test_threshold_is_the_right_order_statistic():
    cal = ConformalCalibrator().fit(np.arange(1, 100))  # 99 scores: 1..99
    # k = ceil(100 * 0.9) = 90 -> 90th smallest = 90
    assert cal.threshold(0.10) == 90
    assert cal.threshold(0.001) == np.inf  # needs more than 99 points


@pytest.mark.parametrize("alpha", [0.005, 0.01, 0.05, 0.1])
def test_false_alarm_rate_is_controlled_on_exchangeable_data(alpha):
    rng = np.random.default_rng(0)
    rates = []
    for _ in range(200):
        cal = ConformalCalibrator().fit(rng.normal(size=2000))
        rates.append(false_alarm_rate(rng.normal(size=5000), cal.threshold(alpha)))
    # guarantee holds on average, and the bound is tight (not wildly conservative)
    assert np.mean(rates) <= alpha + 0.002
    assert np.mean(rates) >= alpha - 0.004


def test_p_values():
    cal = ConformalCalibrator().fit(np.array([1.0, 2.0, 3.0, 4.0]))
    assert cal.p_values(np.array([0.0, 2.5, 10.0])).tolist() == [1.0, 3 / 5, 1 / 5]
    p = ConformalCalibrator().fit(np.random.default_rng(1).normal(size=500))
    assert np.all((p.p_values(np.linspace(-5, 5, 11)) > 0) & (p.p_values([0.0]) <= 1))


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        ConformalCalibrator().fit(np.array([]))
    with pytest.raises(ValueError):
        ConformalCalibrator().fit(np.array([1.0])).threshold(1.5)
