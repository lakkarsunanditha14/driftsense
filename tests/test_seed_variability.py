import numpy as np
import polars as pl
import pytest

from driftsense.evaluate.run_message_check import insert_line
from driftsense.evaluate.run_seed_variability import average_scores, regret


def test_average_scores_is_bounded_mean_of_probabilities():
    out = average_scores(np.array([[0.0, 1000.0], [0.0, -1.0]], dtype=np.float32))
    assert out[0] == pytest.approx(0.5)
    assert out[1] == pytest.approx((1 + 1 / (1 + np.e)) / 2)  # the huge score counts as 1


def test_regret_compares_worst_cases_inside_the_group():
    test = {
        0: {"clean": 0.99, "unseen": 0.60},
        1: {"clean": 0.97, "unseen": 0.90},
        2: {"clean": 0.98, "unseen": 0.95},
    }
    assert regret(test, (0, 1), 0) == pytest.approx(0.30)
    assert regret(test, (0, 1), 1) == 0.0
    assert regret(test, (0, 1, 2), 1) == pytest.approx(0.05)


def test_insert_line_adds_one_line_and_keeps_the_rest():
    sessions = pl.DataFrame(
        {"template_ids": [[1, 2], [3]], "gaps_s": [[0.0, 5.0], [0.0]], "n_lines": [2, 1]}
    )
    out = insert_line(sessions, [1, 0], 2000)
    assert out["template_ids"].to_list() == [[1, 2000, 2], [2000, 3]]
    assert out["gaps_s"].to_list() == [[0.0, 0.0, 5.0], [0.0, 0.0]]
    assert out["n_lines"].to_list() == [3, 2]
