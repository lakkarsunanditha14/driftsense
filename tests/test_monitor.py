import numpy as np

from driftsense.drift.monitor import DriftMonitor, Window, mmd2, session_vectors


def _window(rng, shift=0.0, unknown=0, n=400, score_shift=0.0):
    vectors = rng.normal(size=(n, 8)).astype(np.float32)
    vectors[:, 0] += shift
    return Window(
        n_lines=10 * n,
        n_unknown=unknown,
        vectors=vectors,
        scores=rng.normal(size=n) + score_shift,
    )


def test_mmd_is_near_zero_for_same_distribution_and_grows_with_shift():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(300, 4)), rng.normal(size=(300, 4))
    c = rng.normal(size=(300, 4)) + 1.0
    assert abs(mmd2(a, b, 1.0)) < 0.02
    assert mmd2(a, c, 1.0) > 0.1


def test_session_vectors_average_line_embeddings():
    table = np.array([[0, 0], [0, 0], [1, 0], [0, 1]], dtype=np.float32)
    out = session_vectors([np.array([2, 3]), np.array([2])], table)
    assert out.tolist() == [[0.5, 0.5], [1.0, 0.0]]


def test_monitor_stays_quiet_on_clean_data_and_alarms_on_each_kind_of_drift():
    rng = np.random.default_rng(0)
    monitor = DriftMonitor().fit_reference(_window(rng, n=2000))
    monitor.fit_thresholds([_window(rng) for _ in range(10)])
    assert not monitor.check(_window(rng))["alarm"]
    assert monitor.check(_window(rng, unknown=400))["fired"] == ["unknown_rate"]
    assert "mmd" in monitor.check(_window(rng, shift=1.5))["fired"]
    assert "score_ks" in monitor.check(_window(rng, score_shift=1.0))["fired"]


def test_saved_monitor_gives_the_same_verdicts(tmp_path):
    rng = np.random.default_rng(1)
    monitor = DriftMonitor().fit_reference(_window(rng, n=2000))
    monitor.fit_thresholds([_window(rng) for _ in range(10)])
    monitor.save(tmp_path, window=50)
    loaded, window = DriftMonitor.load(tmp_path)
    assert window == 50 and loaded.thresholds == monitor.thresholds
    drifted = _window(rng, unknown=400)
    assert loaded.check(drifted)["fired"] == monitor.check(drifted)["fired"] == ["unknown_rate"]


def test_live_monitor_checks_once_per_window():
    from driftsense.drift.monitor import LiveDriftMonitor

    rng = np.random.default_rng(2)
    monitor = DriftMonitor().fit_reference(_window(rng, n=2000))
    monitor.fit_thresholds([_window(rng) for _ in range(10)])
    live = LiveDriftMonitor(monitor, window=100)
    clean = _window(rng, n=100)
    results = [live.add(10, 0, v, s) for v, s in zip(clean.vectors, clean.scores, strict=True)]
    assert results[:-1] == [None] * 99
    assert results[-1]["type"] == "drift" and results[-1]["check"] == 1
    assert results[-1]["alarm"] is False and results[-1]["sessions"] == 100
    new = [live.add(10, 3, v, s) for v, s in zip(clean.vectors, clean.scores, strict=True)]
    assert new[-1]["alarm"] is True and new[-1]["fired"] == ["unknown_rate"]
