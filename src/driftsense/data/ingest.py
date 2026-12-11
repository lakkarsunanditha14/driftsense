"""Phase 3, Step P3.2: stream raw HDFS logs into structured Parquet files.

Raw line format (HDFS_v1):
    081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-160... src: ...
    <yymmdd> <HHMMSS> <pid> <level> <component>: <content>

The file is about 1.6 GB, so it is never loaded at once. Lines are read one by one,
collected into chunks, and each chunk is written as its own Parquet "part" file.
This keeps memory usage low on an 8 GB laptop.

Run:
    uv run python -m driftsense.data.ingest \
        --input data/raw/HDFS_v1/HDFS.log --output data/interim/hdfs_lines
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl

# One regex with named groups splits the fixed header from the free-text message.
HDFS_LINE = re.compile(
    r"^(?P<date>\d{6}) (?P<time>\d{6}) (?P<pid>\d+) (?P<level>\w+) "
    r"(?P<component>[^:]+): (?P<content>.*)$"
)
# HDFS block IDs look like blk_123 or blk_-123. They define our sessions later.
BLOCK_ID = re.compile(r"blk_-?\d+")

COLUMNS = ("line_id", "date", "time", "pid", "level", "component", "content", "block_ids")


@dataclass
class IngestStats:
    """Counts reported at the end of a run (also used by the tests)."""

    total_lines: int = 0
    parsed_lines: int = 0
    malformed_lines: int = 0
    parts_written: int = 0


def parse_line(line: str) -> dict | None:
    """Split one raw line into fields. Returns None if the line does not match."""
    match = HDFS_LINE.match(line.rstrip("\r\n"))
    if match is None:
        return None
    content = match["content"]
    # dict.fromkeys removes duplicates but keeps the order of appearance.
    block_ids = list(dict.fromkeys(BLOCK_ID.findall(content)))
    return {
        "date": match["date"],
        "time": match["time"],
        "pid": int(match["pid"]),
        "level": match["level"],
        "component": match["component"],
        "content": content,
        "block_ids": block_ids,
    }


def _chunk_to_frame(chunk: dict[str, list]) -> pl.DataFrame:
    """Build a typed DataFrame; timestamps are parsed in bulk (much faster than per line)."""
    frame = pl.DataFrame(
        chunk,
        schema={
            "line_id": pl.Int64,
            "date": pl.Utf8,
            "time": pl.Utf8,
            "pid": pl.Int32,
            "level": pl.Utf8,
            "component": pl.Utf8,
            "content": pl.Utf8,
            "block_ids": pl.List(pl.Utf8),
        },
    )
    return frame.with_columns(
        (pl.col("date") + pl.col("time"))
        .str.strptime(pl.Datetime("us"), "%y%m%d%H%M%S")
        .alias("timestamp")
    ).select("line_id", "timestamp", "pid", "level", "component", "content", "block_ids")


def ingest(input_path: Path, output_dir: Path, chunk_size: int = 500_000) -> IngestStats:
    """Read `input_path` line by line and write Parquet parts into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_part in output_dir.glob("part-*.parquet"):  # re-runs start clean
        old_part.unlink()

    stats = IngestStats()
    chunk: dict[str, list] = {name: [] for name in COLUMNS}

    def flush() -> None:
        if not chunk["line_id"]:
            return
        part = output_dir / f"part-{stats.parts_written:05d}.parquet"
        _chunk_to_frame(chunk).write_parquet(part)
        stats.parts_written += 1
        for values in chunk.values():
            values.clear()

    with input_path.open(encoding="utf-8", errors="replace") as handle:
        for line_id, line in enumerate(handle):
            stats.total_lines += 1
            record = parse_line(line)
            if record is None:
                stats.malformed_lines += 1
                continue
            stats.parsed_lines += 1
            chunk["line_id"].append(line_id)
            for key, value in record.items():
                chunk[key].append(value)
            if len(chunk["line_id"]) >= chunk_size:
                flush()
    flush()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest raw HDFS logs into Parquet.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=500_000)
    args = parser.parse_args()

    stats = ingest(args.input, args.output, args.chunk_size)
    print(
        f"Done. total={stats.total_lines:,} parsed={stats.parsed_lines:,} "
        f"malformed={stats.malformed_lines:,} parts={stats.parts_written}"
    )


if __name__ == "__main__":
    main()
