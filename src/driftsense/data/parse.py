"""Phase 3, Step P3.3b: turn log messages into template IDs (leakage-safe).

Pipeline:
1. MASK obvious variables with regexes (block IDs, IPs, paths, numbers). This makes
   messages that differ only in values identical, so Drain sees far fewer unique strings.
2. FIT our Drain parser ONLY on messages from the training period (time < train_end).
3. MATCH every unique masked message (all periods) read-only:
   matched -> template_id >= 1, never seen in training -> template_id = -1 (UNKNOWN).
4. Join template IDs back onto all 11M lines.

Outputs (in --out):
    hdfs_lines_parsed.parquet  line_id, timestamp, block_ids, template_id
    hdfs_message_map.parquet   masked message -> template_id (unknown messages keep their
                               text so later steps can still embed them semantically)
    hdfs_templates.json        template_id -> template text, line count
    hdfs_parse_stats.json      summary numbers for the report

Run:
    uv run python -m driftsense.data.parse --lines data/interim/hdfs_lines \
        --split data/interim/hdfs_split.json --out data/interim
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import polars as pl

from driftsense.data.drain import Drain

# Order matters: block IDs and IPs before generic paths and numbers.
MASKS: list[tuple[str, str]] = [
    (r"blk_-?\d+", "<BLK>"),
    (r"\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?", "<IP>"),
    (r"(?:/[\w.\-$]+){2,}/?", "<PATH>"),
    (r"\b\d+\b", "<NUM>"),
]
UNKNOWN_ID = -1


def mask_expr(column: str = "content", masks: list[tuple[str, str]] | None = None) -> pl.Expr:
    expr = pl.col(column)
    for pattern, token in MASKS if masks is None else masks:
        expr = expr.str.replace_all(pattern, token)
    return expr.alias("masked")


def parse(lines_dir: Path, split_json: Path, out_dir: Path, sim_th: float = 0.5) -> dict:
    meta = json.loads(split_json.read_text(encoding="utf-8"))
    train_end = datetime.fromisoformat(meta["train_end"])
    lines = pl.scan_parquet(lines_dir / "*.parquet").with_columns(mask_expr())

    # 2. Fit on training-period messages only (first-appearance order = time order).
    train_messages = (
        lines.filter(pl.col("timestamp") < train_end)
        .select("masked")
        .unique(maintain_order=True)
        .collect()["masked"]
    )
    drain = Drain(depth=4, sim_th=sim_th).fit(train_messages)

    # 3. Read-only matching of every unique message in the whole dataset.
    all_messages = lines.select("masked").unique().collect()["masked"].to_list()
    template_ids = []
    for message in all_messages:
        cluster = drain.match(message)
        template_ids.append(cluster.cluster_id if cluster else UNKNOWN_ID)
    message_map = pl.DataFrame(
        {"masked": all_messages, "template_id": template_ids},
        schema={"masked": pl.Utf8, "template_id": pl.Int32},
    )

    # 4. Join back onto every line and write to disk (streaming, low memory).
    out_dir.mkdir(parents=True, exist_ok=True)
    parsed_path = out_dir / "hdfs_lines_parsed.parquet"
    (
        lines.join(message_map.lazy(), on="masked", how="left")
        .select("line_id", "timestamp", "block_ids", "template_id")
        .sink_parquet(parsed_path)
    )
    message_map.write_parquet(out_dir / "hdfs_message_map.parquet")

    # Summary numbers.
    parsed = pl.scan_parquet(parsed_path)
    line_counts = dict(parsed.group_by("template_id").len().collect().iter_rows())
    unknown_by_period = (
        parsed.with_columns((pl.col("timestamp") < train_end).alias("in_train"))
        .group_by("in_train")
        .agg((pl.col("template_id") == UNKNOWN_ID).sum().alias("unknown"), pl.len())
        .collect()
    )
    templates = {
        str(c.cluster_id): {"template": c.template, "lines": int(line_counts.get(c.cluster_id, 0))}
        for c in drain.clusters
    }
    (out_dir / "hdfs_templates.json").write_text(json.dumps(templates, indent=2), encoding="utf-8")

    stats = {
        "train_end": meta["train_end"],
        "unique_train_messages": len(train_messages),
        "unique_messages_total": len(all_messages),
        "num_templates": len(drain.clusters),
        "unknown_lines_total": int(line_counts.get(UNKNOWN_ID, 0)),
        "unknown_lines_by_period": {
            ("train_period" if row["in_train"] else "after_train"): {
                "unknown": int(row["unknown"]),
                "lines": int(row["len"]),
            }
            for row in unknown_by_period.iter_rows(named=True)
        },
    }
    (out_dir / "hdfs_parse_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse HDFS logs into templates.")
    parser.add_argument("--lines", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sim-th", type=float, default=0.5)
    args = parser.parse_args()
    print(json.dumps(parse(args.lines, args.split, args.out, args.sim_th), indent=2))


if __name__ == "__main__":
    main()
