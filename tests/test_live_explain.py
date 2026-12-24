"""The live drift explanation, on a service with a stand-in model."""

from types import SimpleNamespace

import numpy as np
import pytest

from driftsense.drift.fingerprint import Fingerprinter
from driftsense.serve import explain
from driftsense.serve.explain import DriftExplainer

KNOWN = {1: "open file", 2: "write file", 3: "close file"}
VECTORS = {i: np.eye(4)[i - 1] for i in KNOWN}
REWORDED, NEW = 1_000_000, 1_000_001
GOOD = [[1, 2, 3]] * 40


def make_service():
    printer = Fingerprinter(KNOWN, VECTORS, 0.6).fit(GOOD * 5, [GOOD, GOOD])
    texts = KNOWN | {REWORDED: "opened file", NEW: "scan done"}
    vectors = VECTORS | {REWORDED: np.array([1, 0.1, 0, 0]), NEW: np.eye(4)[3]}
    # the stand-in model alerts whenever it reads the new message
    score = lambda f: np.array([1.0 if NEW in s else -1.0 for s in f["template_ids"].to_list()])  # noqa: E731
    return SimpleNamespace(
        fingerprinter=printer,
        templates=texts,
        template_vector=vectors.__getitem__,
        threshold=0.0,
        scorer=SimpleNamespace(score=score),
    )


def feed(explainer, sessions):
    for s in sessions:
        explainer.add(s, [0.0] * len(s), 1.0 if NEW in s else -1.0)
    return explainer.report()


def test_harmless_rewording_is_named_and_scores_zero():
    out = feed(DriftExplainer(make_service()), [[REWORDED, 2, 3]] * 40)
    assert out["changes"]["types"] == ["reworded"]
    assert out["changes"]["reworded"][0]["was"] == "open file"
    assert out["impact"]["score"] == 0 and out["impact"]["band"] == "none"


def test_new_message_that_floods_alerts_scores_high():
    out = feed(DriftExplainer(make_service()), [[1, NEW, 2, 3]] * 20 + GOOD[:20])
    assert out["changes"]["types"] == ["new_message"]
    assert out["impact"]["alerts"] == out["impact"]["caused_by_new_texts"] == 20
    assert out["impact"]["band"] == "high" and out["impact"]["few_alerts"] is False


def test_clean_traffic_and_few_alerts():
    explainer = DriftExplainer(make_service())
    clean = feed(explainer, GOOD)
    assert clean["changes"]["types"] == [] and clean["impact"]["score"] == 0
    assert clean["impact"]["few_alerts"] is True  # no alert on either side: 0, but not rated
    few = feed(explainer, [[1, NEW, 2, 3]] * 4 + GOOD[:36])["impact"]
    assert few["few_alerts"] is True and few["sessions"] == 80


def test_impact_forgets_old_sessions(monkeypatch):
    monkeypatch.setattr(explain, "IMPACT_SESSIONS", 40)
    explainer = DriftExplainer(make_service())
    assert feed(explainer, [[1, NEW, 2, 3]] * 40)["impact"]["score"] == 100
    assert feed(explainer, GOOD)["impact"]["score"] == 0


def test_fingerprinter_survives_saving(tmp_path):
    printer = make_service().fingerprinter
    printer.save(tmp_path / "f.npz")
    again = Fingerprinter.load(tmp_path / "f.npz", KNOWN, VECTORS)
    window = [[2, 1, 3]] * 40
    assert again.fingerprint(window, {}, {}) == printer.fingerprint(window, {}, {})
    assert again.fingerprint(window, {}, {})["types"] == ["sequence"]
    assert again.known_as({9: "x"}, {9: np.eye(4)[3]}) == {9: None}
    assert again.sequence_limit == pytest.approx(printer.sequence_limit)
