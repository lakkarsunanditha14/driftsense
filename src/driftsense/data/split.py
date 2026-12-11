"""Phase 3, Step P3.3a: chronological train / val / calib / test split.

Every HDFS block (session) gets the time of its FIRST log line. Time cut-points are
placed at the 60% / 70% / 80% quantiles of those first-seen times, so:

    train  : first_seen <  t_train_end            (about 60% of blocks)
    val    : t_train_end <= first_seen < t_val_end (about 10%)
    calib  : t_val_end   <= first_seen < t_calib_end (about 10%, conformal calibration)
    test   : first_seen >= t_calib_end            (about 20%)

Why by time and not at random: a random split lets the model "see the future", which
inflates results (Le & Zhang, ICSE'22). The split never looks at labels.

Run:
    uv run python -m driftsense.data.split --lines data/interim/hdfs_lines --out data/interim
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

SPLITS = ("train", "val", "calib", "test")
DEFAULT_FRACTIONS = (0.6, 0.1, 0.1, 0.2)


def block_first_seen(lines: pl.LazyFrame) -> pl.DataFrame:
    """One row per block ID with the timestamp of its first log line."""
    return (
        lines.select("timestamp", "block_ids")
        .explode("block_ids")
        .drop_nulls("block_ids")
        .group_by(pl.col("block_ids").alias("block_id"))
        .agg(pl.col("timestamp").min().alias("first_seen"))
        .sort("first_seen", "block_id")
        .collect()
    )


def assign_splits(
    blocks: pl.DataFrame, fractions: tuple[float, ...] = DEFAULT_FRACTIONS
) -> tuple[pl.DataFrame, dict]:
    """Add a `split` column using time cut-points; return (blocks, metadata)."""
    if abs(sum(fractions) - 1.0) > 1e-9 or len(fractions) != len(SPLITS):
        raise ValueError("fractions must be 4 numbers that sum to 1")

    first_seen = blocks["first_seen"]
    cumulative = [sum(fractions[: i + 1]) for i in range(len(SPLITS) - 1)]
    # Time cut-points at the quantiles. Blocks with identical timestamps always land
    # in the same split because the rule below compares times, not row positions.
    cuts = [first_seen.quantile(q, interpolation="higher") for q in cumulative]

    split_expr = (
        pl.when(pl.col("first_seen") < cuts[0])
        .then(pl.lit("train"))
        .when(pl.col("first_seen") < cuts[1])
        .then(pl.lit("val"))
        .when(pl.col("first_seen") < cuts[2])
        .then(pl.lit("calib"))
        .otherwise(pl.lit("test"))
    )
    result = blocks.with_columns(split_expr.alias("split"))

    counts = dict(result.group_by("split").len().iter_rows())
    meta = {
        "train_end": cuts[0].isoformat(),
        "val_end": cuts[1].isoformat(),
        "calib_end": cuts[2].isoformat(),
        "counts": {name: int(counts.get(name, 0)) for name in SPLITS},
        "total_blocks": result.height,
    }
    return result, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Chronological split of HDFS blocks.")
    parser.add_argument("--lines", type=Path, required=True, help="folder of ingest parts")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    args = parser.parse_args()

    lines = pl.scan_parquet(args.lines / "*.parquet")
    blocks, meta = assign_splits(block_first_seen(lines))

    args.out.mkdir(parents=True, exist_ok=True)
    blocks.write_parquet(args.out / "hdfs_block_split.parquet")
    (args.out / "hdfs_split.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
