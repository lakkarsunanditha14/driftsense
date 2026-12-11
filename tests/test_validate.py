from datetime import datetime

import polars as pl
import pytest

from driftsense.data.sessions import build_sessions
from driftsense.data.validate import DataValidationError, validate_sessions


def _valid_sessions() -> pl.DataFrame:
    t = datetime(2008, 11, 9, 20, 0, 0)
    parsed = pl.DataFrame(
        {
            "line_id": [0, 1, 2, 3],
            "timestamp": [t.replace(minute=m) for m in (0, 1, 30, 31)],
            "block_ids": [["blk_1"], ["blk_1"], ["blk_-2"], ["blk_-2"]],
            "template_id": [1, 2, 1, -1],
        }
    )
    split = pl.DataFrame({"block_id": ["blk_1", "blk_-2"], "split": ["train", "test"]})
    labels = pl.DataFrame({"BlockId": ["blk_1", "blk_-2"], "Label": ["Normal", "Anomaly"]})
    return build_sessions(parsed.lazy(), split.lazy(), labels.lazy()).collect()


def test_valid_table_passes():
    sessions = _valid_sessions()
    assert validate_sessions(sessions).height == 2


def test_bad_label_fails():
    bad = _valid_sessions().with_columns(pl.lit(5, dtype=pl.Int8).alias("label"))
    with pytest.raises(DataValidationError, match="schema"):
        validate_sessions(bad)


def test_duplicate_block_fails():
    sessions = _valid_sessions()
    with pytest.raises(DataValidationError):
        validate_sessions(pl.concat([sessions, sessions.head(1)]))


def test_list_length_mismatch_fails():
    bad = _valid_sessions().with_columns(pl.col("n_lines") + 1)
    with pytest.raises(DataValidationError, match="len\\(template_ids\\)"):
        validate_sessions(bad)


def test_overlapping_splits_fail():
    # Put the later session into "train" and the earlier one into "test".
    bad = _valid_sessions().with_columns(
        pl.when(pl.col("split") == "train")
        .then(pl.lit("test"))
        .otherwise(pl.lit("train"))
        .alias("split")
    )
    with pytest.raises(DataValidationError, match="overlaps"):
        validate_sessions(bad)
