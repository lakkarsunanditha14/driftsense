from datetime import datetime
from pathlib import Path

import polars as pl

from driftsense.data.ingest import ingest, parse_line

FIXTURE = Path(__file__).parent / "fixtures" / "hdfs_sample.txt"


def test_parse_line_splits_header_and_finds_block_id():
    line = (
        "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block "
        "blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010"
    )
    record = parse_line(line)
    assert record is not None
    assert record["pid"] == 143
    assert record["level"] == "INFO"
    assert record["component"] == "dfs.DataNode$DataXceiver"
    assert record["content"].startswith("Receiving block")
    assert record["block_ids"] == ["blk_-1608999687919862906"]


def test_parse_line_rejects_malformed():
    assert parse_line("this line is malformed and has no header") is None


def test_ingest_writes_parquet_parts(tmp_path):
    stats = ingest(FIXTURE, tmp_path, chunk_size=4)

    assert stats.total_lines == 7
    assert stats.parsed_lines == 6
    assert stats.malformed_lines == 1
    assert stats.parts_written == 2  # 6 lines with chunk_size=4 -> parts of 4 and 2

    frame = pl.read_parquet(tmp_path / "*.parquet").sort("line_id")
    assert frame.height == 6
    assert frame["line_id"].to_list() == [0, 1, 2, 3, 4, 5]
    assert frame["timestamp"][0] == datetime(2008, 11, 9, 20, 35, 18)


def test_ingest_rerun_replaces_old_parts(tmp_path):
    ingest(FIXTURE, tmp_path, chunk_size=1)
    stats = ingest(FIXTURE, tmp_path, chunk_size=10)
    assert stats.parts_written == 1
    assert len(list(tmp_path.glob("part-*.parquet"))) == 1
