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
