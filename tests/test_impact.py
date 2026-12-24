import numpy as np
import pytest

from driftsense.drift.impact import band, drift_impact, undo_new_texts, verdict_change
from driftsense.evaluate.run_impact import alert_change, excess, quality, score_shift

A = np.array([True, True, False, False])


def test_undo_restores_rewording_and_drops_new_messages():
    ids, gaps = undo_new_texts([1, 1000, 2000, 3], [0.0, 2.0, 1.0, 4.0], {1000: 2, 2000: None})
    assert ids == [1, 2, 3]
    assert gaps == [0.0, 2.0, 5.0]  # the dropped line's gap moves on
    assert undo_new_texts([2000, 1], [0.0, 3.0], {2000: None}) == ([1], [0.0])
    assert undo_new_texts([2000], [0.0], {2000: None}) == ([2000], [0.0])  # never empty


def test_verdict_change():
    assert verdict_change(A, A) == 0
    assert verdict_change(A, ~A) == 1
    assert verdict_change(np.ones(4, bool), A) == pytest.approx(1 / 3)
    assert verdict_change(np.zeros(4, bool), np.zeros(4, bool)) == 0


def test_verdict_change_is_the_f1_loss_of_a_perfect_detector():
    labels, flooded = A, np.array([True, True, True, False])
    f1 = 2 * 2 / (3 + 2)
    assert verdict_change(flooded, labels) == pytest.approx(1 - f1)


def test_drift_impact_report():
    out = drift_impact(np.ones(4, bool), A, ["new_message", "sequence"])
    assert out["score"] == 33.3 and out["band"] == "high"
    assert out["caused_by_new_texts"] == 2 and out["hidden_by_new_texts"] == 0
    assert out["not_covered"] == ["sequence"]
    assert [band(x) for x in (0, 3, 10, 30)] == ["none", "low", "medium", "high"]


def test_no_alerts_at_all_is_zero_not_an_error():
    none = np.zeros(4, bool)
    out = drift_impact(none, none)
    assert out["score"] == 0 and out["band"] == "none" and out["alerts"] == 0
    empty = drift_impact(np.zeros(0, bool), np.zeros(0, bool))
    assert empty["score"] == 0
    assert drift_impact(none, A)["score"] == 100  # only one side empty: every alert changed


def test_comparison_signals():
    assert alert_change(0.03, 0.02, 0.04) == 0
    assert alert_change(0.12, 0.02, 0.04) == pytest.approx(0.5)
    assert excess(np.array([1.0, 4.0]), np.array([2.0, 2.0])).tolist() == [0.0, 0.5]
    assert score_shift(np.arange(101.0), np.arange(101.0) + 50) == pytest.approx(1.0)
    assert quality(np.zeros(3), np.array([0.0, 0.2, 0.3]), True)["auroc"] == 0.5
