from pathlib import Path

import pytest

from driftsense.serve.dashboard_data import build

RESULTS = Path("results")


@pytest.mark.skipif(not (RESULTS / "E2_driftbench").exists(), reason="needs saved results")
def test_export_matches_the_saved_results():
    data = build(RESULTS)
    e1 = {r["model"]: r for r in data["e1"]}
    assert e1["driftsense"]["seeds"] == 5
    assert e1["driftsense"]["f1"]["mean"] == pytest.approx(0.9731, abs=1e-4)
    synonym = {
        r["model"]: r["f1"]
        for r in data["e2"]["rows"]
        if r["operator"] == "synonym" and r["rate"] == 0.2
    }
    assert synonym["driftsense"] > 0.95 and synonym["lightgbm"] < 0.1
    v11 = {(r["operator"], r["rate"]): r for r in data["e2"]["rows"] if "f1_served" in r}
    worst = v11[("synonym", 0.2)]
    assert worst["seeds"] == 10 and worst["f1"] == pytest.approx(0.889, abs=1e-3)
    assert worst["f1_min"] < worst["f1"] < worst["f1_served"] <= worst["f1_max"]
    e8 = {r["variant"]: r for r in data["e8"]}
    assert e8["random_split"]["synonym"] is None and e8["full"]["seeds"] == 3
    assert {r["setting"] for r in data["e5"]} == {"full", "0%", "1%", "5%"}
