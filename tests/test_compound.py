import polars as pl
import pytest

from driftsense.drift.driftbench import UNKNOWN_ID
from driftsense.evaluate.run_compound import as_ids, first_true, predict_from_singles


def test_as_ids_hides_only_the_new_texts():
    frame = pl.DataFrame(
        {"template_ids": [[1, 2000, 3], [11000]]}, schema={"template_ids": pl.List(pl.Int32)}
    )
    out = as_ids(frame, [2000, 11000])["template_ids"].to_list()
    assert out == [[1, UNKNOWN_ID, 3], [UNKNOWN_ID]]


def test_predictions_from_single_operators():
    guess = predict_from_singles(1.0, [0.9, 0.5])
    assert guess["worst_single"] == 0.5
    assert guess["product"] == pytest.approx(0.45)


def test_first_true_starts_at_the_drift():
    assert first_true([True, False, False, True], 1) == 3
    assert first_true([True, False], 1) is None
