import json
from pathlib import Path

import yaml

from driftsense.evaluate.run_selection import pick_by_worst_case


def test_pick_by_worst_case_prefers_no_weak_spot():
    scores = {
        0: {"clean": 0.99, "synonym": 0.32, "unseen": 0.99},  # great on average, one collapse
        1: {"clean": 0.97, "synonym": 0.95, "unseen": 0.94},  # never bad
        2: {"clean": 0.98, "synonym": 0.98, "unseen": 0.60},
    }
    assert pick_by_worst_case(scores) == 1


def test_pick_by_worst_case_breaks_ties_by_mean():
    scores = {
        3: {"clean": 0.90, "unseen": 0.90},
        4: {"clean": 0.99, "unseen": 0.90},
    }
    assert pick_by_worst_case(scores) == 4


def test_served_checkpoint_is_the_leak_free_pick():
    def load(path):
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    selection = load("configs/e9c_selection_dev.yaml")
    assert selection["vocab"] == "dev"  # the test uses the disjoint "final" word lists
    test_seeds = {
        load(f"configs/{c}.yaml")["mutation_seed"] for c in ("e9_augment", "e9d_seeds5to9")
    }
    assert selection["mutation_seed"] not in test_seeds
    saved = json.loads(Path(selection["output"], "results.json").read_text(encoding="utf-8"))
    assert saved["vocab"] == "dev"
    entry = saved["driftsense_aug"]
    f1 = {int(seed): scores for seed, scores in entry["validation_f1"].items()}
    assert pick_by_worst_case(f1) == entry["seed"]
    assert load("configs/serve.yaml")["checkpoint"] == entry["checkpoint"]
