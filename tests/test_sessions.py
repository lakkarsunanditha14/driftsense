from datetime import datetime

import polars as pl

from driftsense.data.sessions import build_sessions, summarize


def _inputs():
    t = datetime(2008, 11, 9, 20, 35, 0)
    parsed = pl.DataFrame(
        {
            # line 3 mentions two blocks; lines arrive out of order on purpose
            "line_id": [0, 1, 2, 3, 4],
            "timestamp": [
                t.replace(second=10),
                t.replace(second=0),
                t.replace(second=5),
                t.replace(second=20),
                t.replace(second=30),
            ],
            "block_ids": [["blk_1"], ["blk_1"], ["blk_2"], ["blk_1", "blk_2"], []],
            "template_id": [7, 5, 9, -1, 3],
        }
    )
    split = pl.DataFrame({"block_id": ["blk_1", "blk_2"], "split": ["train", "test"]})
    labels = pl.DataFrame({"BlockId": ["blk_1", "blk_2"], "Label": ["Normal", "Anomaly"]})
    return parsed.lazy(), split.lazy(), labels.lazy()


def test_sessions_are_time_ordered_and_labelled():
    sessions = build_sessions(*_inputs()).collect()
    assert sessions["block_id"].to_list() == ["blk_1", "blk_2"]  # sorted by start time

    blk1 = sessions.row(0, named=True)
    assert blk1["template_ids"] == [5, 7, -1]  # line 1 (t=0), line 0 (t=10), line 3 (t=20)
    assert blk1["line_ids"] == [1, 0, 3]
    assert blk1["gaps_s"] == [0.0, 10.0, 10.0]
    assert blk1["n_lines"] == 3
    assert blk1["n_unknown"] == 1
    assert blk1["duration_s"] == 20
    assert blk1["label"] == 0
    assert blk1["split"] == "train"

    blk2 = sessions.row(1, named=True)
    assert blk2["template_ids"] == [9, -1]  # a line with two block IDs joins both sessions
    assert blk2["label"] == 1
    assert blk2["split"] == "test"


def test_lines_without_block_ids_are_dropped():
    sessions = build_sessions(*_inputs()).collect()
    assert 3 not in [t for ids in sessions["template_ids"] for t in ids]


def test_summary_counts():
    stats = summarize(build_sessions(*_inputs()).collect())
    assert stats["total_sessions"] == 2
    assert stats["total_anomalies"] == 1
    assert stats["missing_labels"] == 0
    assert stats["per_split"]["test"]["anomalies"] == 1
