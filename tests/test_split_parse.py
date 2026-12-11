import json
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from driftsense.data.ingest import ingest
from driftsense.data.parse import UNKNOWN_ID, parse
from driftsense.data.split import assign_splits, block_first_seen

FIXTURE = Path(__file__).parent / "fixtures" / "hdfs_sample.txt"


def _blocks(n: int) -> pl.DataFrame:
    start = datetime(2008, 11, 9, 20, 0, 0)
    return pl.DataFrame(
        {
            "block_id": [f"blk_{i}" for i in range(n)],
            "first_seen": [start + timedelta(seconds=i) for i in range(n)],
        }
    )


def test_split_is_chronological_with_expected_sizes():
    blocks, meta = assign_splits(_blocks(100))
    assert meta["counts"] == {"train": 60, "val": 10, "calib": 10, "test": 20}

    order = {"train": 0, "val": 1, "calib": 2, "test": 3}
    ranks = blocks.sort("first_seen")["split"].replace_strict(order).to_list()
    assert ranks == sorted(ranks)  # earlier blocks never land in a later split


def test_split_keeps_identical_timestamps_together():
    blocks = _blocks(10).with_columns(pl.lit(datetime(2008, 11, 9)).alias("first_seen"))
    result, _ = assign_splits(blocks)
    assert result["split"].n_unique() == 1


def test_split_rejects_bad_fractions():
    with pytest.raises(ValueError):
        assign_splits(_blocks(10), fractions=(0.5, 0.5, 0.5, 0.5))


def test_block_first_seen_uses_earliest_line(tmp_path):
    ingest(FIXTURE, tmp_path)
    blocks = block_first_seen(pl.scan_parquet(tmp_path / "*.parquet"))
    assert blocks.height == 1
    assert blocks["first_seen"][0] == datetime(2008, 11, 9, 20, 35, 18)


def test_parse_fits_on_train_period_only(tmp_path):
    lines_dir, out_dir = tmp_path / "lines", tmp_path / "out"
    ingest(FIXTURE, lines_dir)
    # Training period = the 2 lines at 20:35:18. Both are "Receiving block" / allocateBlock.
    split_json = tmp_path / "split.json"
    split_json.write_text(json.dumps({"train_end": "2008-11-09T20:35:19"}), encoding="utf-8")

    stats = parse(lines_dir, split_json, out_dir)
    parsed = pl.read_parquet(out_dir / "hdfs_lines_parsed.parquet").sort("line_id")

    assert parsed.height == 6
    ids = parsed["template_id"].to_list()
    assert ids[0] == ids[2] == ids[3] != UNKNOWN_ID  # later "Receiving block" lines match
    # PacketResponder lines appear only after train_end -> parser never saw them -> UNKNOWN
    assert ids[4] == ids[5] == UNKNOWN_ID
    assert stats["unknown_lines_total"] == 2

    templates = json.loads((out_dir / "hdfs_templates.json").read_text(encoding="utf-8"))
    assert any("Receiving block <BLK>" in t["template"] for t in templates.values())
