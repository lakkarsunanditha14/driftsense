"""Phase 3, Step P3.4: build one session (row) per HDFS block, with its label.

A session = every log line that mentions one block ID, in time order. For each block:

    block_id       e.g. blk_-1608999687919862906
    split          train / val / calib / test   (from split.py)
    label          0 = Normal, 1 = Anomaly      (from Loghub's anomaly_label.csv)
    template_ids   ordered list of template IDs, e.g. [1, 2, 1, 1, 3, ...]  (-1 = UNKNOWN)
    gaps_s         seconds since the previous line in the session (first gap = 0)
    line_ids       original line numbers (used later to show raw lines in explanations)
    n_lines, n_unknown, start, end, duration_s

Run:
    uv run python -m driftsense.data.sessions --interim data/interim \
        --labels data/raw/HDFS_v1/preprocessed/anomaly_label.csv --out data/processed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from driftsense.data.validate import validate_sessions

LABEL_MAP = {"Normal": 0, "Anomaly": 1}


def build_sessions(parsed: pl.LazyFrame, block_split: pl.LazyFrame, labels: pl.LazyFrame):
    """Return a LazyFrame with one row per block (see module docstring)."""
    per_line = (
        parsed.explode("block_ids")
        .drop_nulls("block_ids")
        .rename({"block_ids": "block_id"})
        .sort("block_id", "timestamp", "line_id")
    )
    sessions = per_line.group_by("block_id", maintain_order=True).agg(
        pl.col("template_id").alias("template_ids"),
        pl.col("line_id").alias("line_ids"),
        pl.col("timestamp").diff().dt.total_seconds().fill_null(0).cast(pl.Float32).alias("gaps_s"),
        pl.len().alias("n_lines"),
        (pl.col("template_id") == -1).sum().alias("n_unknown"),
        pl.col("timestamp").min().alias("start"),
        pl.col("timestamp").max().alias("end"),
    )
    labels = labels.select(
        pl.col("BlockId").alias("block_id"),
        pl.col("Label").replace_strict(LABEL_MAP, return_dtype=pl.Int8).alias("label"),
    )
    return (
        sessions.join(block_split.select("block_id", "split"), on="block_id", how="left")
        .join(labels, on="block_id", how="left")
        .with_columns(
            (pl.col("end") - pl.col("start")).dt.total_seconds().alias("duration_s"),
        )
        .select(
            "block_id",
            "split",
            "label",
            "template_ids",
            "gaps_s",
            "line_ids",
            "n_lines",
            "n_unknown",
            "start",
            "end",
            "duration_s",
        )
        .sort("start", "block_id")
    )


def summarize(sessions: pl.DataFrame) -> dict:
    """Counts per split, anomaly rates and length statistics (used in the report)."""
    per_split = (
        sessions.group_by("split")
        .agg(
            pl.len().alias("sessions"),
            pl.col("label").sum().alias("anomalies"),
            pl.col("label").mean().round(4).alias("anomaly_rate"),
            pl.col("n_unknown").gt(0).sum().alias("sessions_with_unknown"),
        )
        .sort("split")
    )
    lengths = sessions["n_lines"]
    return {
        "total_sessions": sessions.height,
        "total_anomalies": int(sessions["label"].sum()),
        "missing_labels": int(sessions["label"].null_count()),
        "missing_split": int(sessions["split"].null_count()),
        "per_split": {
            row["split"]: {k: v for k, v in row.items() if k != "split"}
            for row in per_split.iter_rows(named=True)
        },
        "session_length": {
            "min": int(lengths.min()),
            "median": float(lengths.median()),
            "p95": float(lengths.quantile(0.95)),
            "p99": float(lengths.quantile(0.99)),
            "max": int(lengths.max()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build labelled HDFS sessions.")
    parser.add_argument("--interim", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sessions = build_sessions(
        pl.scan_parquet(args.interim / "hdfs_lines_parsed.parquet"),
        pl.scan_parquet(args.interim / "hdfs_block_split.parquet"),
        pl.scan_csv(args.labels),
    ).collect()
    validate_sessions(sessions)  # stop here if any data contract is broken

    args.out.mkdir(parents=True, exist_ok=True)
    sessions.write_parquet(args.out / "hdfs_sessions.parquet")
    stats = summarize(sessions)
    (args.out / "hdfs_sessions_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
