"""Second system (E1/E5): BlueGene/L supercomputer logs -> 60-second window sessions.

Raw line format (LogHub BGL, 4,747,963 lines):
    - 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11
      RAS KERNEL INFO instruction cache parity error corrected
    <tag> <epoch> <date> <node> <time> <node> <type> <component> <level> <content>
The first field is "-" for normal lines and an alert category (e.g. KERNDTLB) otherwise.

Same leakage-safe recipe as HDFS, with sessions = fixed, non-overlapping 60 s windows:
1. INGEST the raw file in chunks -> Parquet parts (line_id, timestamp, label, content).
2. SPLIT windows chronologically by start time: 60 / 10 / 10 / 20 %.
3. PARSE: mask variables, fit Drain on TRAIN-period messages only, match the rest
   read-only (never-seen messages -> -1 = UNKNOWN).
4. SESSIONS: one row per window, label = 1 if any line in it is an alert.
5. EMBED the templates with MiniLM (shared cache with HDFS).

Run (about 10 minutes):
    uv run python -m driftsense.data.bgl --raw data/raw/BGL/BGL.log
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from driftsense.data.drain import Drain
from driftsense.data.parse import UNKNOWN_ID, mask_expr
from driftsense.data.split import assign_splits
from driftsense.data.validate import WindowSessionSchema, validate_sessions
from driftsense.features.embeddings import TemplateEmbedder, embed_template_file

BGL_LINE = (
    r"^(?P<tag>\S+) \d+ \S+ \S+ "
    r"(?P<time>\d{4}-\d\d-\d\d-\d\d\.\d\d\.\d\d\.\d+) \S+ \S+ \S+ \S+ ?(?P<content>.*)$"
)
BGL_MASKS: list[tuple[str, str]] = [
    (r"\bR\d\d-M\d(?:-[A-Z][\w]*)*(?::J\d\d-U\d\d)?\b", "<NODE>"),  # rack/midplane/node
    (r"0x[0-9a-fA-F]+", "<HEX>"),
    (r"\b[0-9a-fA-F]{8,}\b", "<HEX>"),
    (r"\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?", "<IP>"),
    (r"(?:/[\w.\-$]+){2,}/?", "<PATH>"),
    (r"\b\d+\b", "<NUM>"),
]
WINDOW_S = 60


def parse_chunk(lines: list[str], first_line_id: int) -> pl.DataFrame:
    """Raw lines -> typed frame; lines that do not match the format are dropped."""
    raw = pl.DataFrame({"raw": lines}).with_row_index("line_id", offset=first_line_id)
    fields = pl.col("raw").str.strip_chars_end("\r\n").str.extract_groups(BGL_LINE)
    return (
        raw.with_columns(fields.alias("f"))
        .unnest("f")
        .drop_nulls("time")
        .select(
            pl.col("line_id").cast(pl.Int64),
            pl.col("time")
            .str.strptime(pl.Datetime("us"), "%Y-%m-%d-%H.%M.%S%.f")
            .alias("timestamp"),
            (pl.col("tag") != "-").cast(pl.Int8).alias("label"),
            pl.col("content"),
        )
    )


def ingest(raw_path: Path, out_dir: Path, chunk_size: int = 500_000) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("part-*.parquet"):
        old.unlink()
    total = kept = parts = 0
    chunk: list[str] = []

    def flush() -> None:
        nonlocal kept, parts
        if chunk:
            frame = parse_chunk(chunk, total - len(chunk))
            frame.write_parquet(out_dir / f"part-{parts:05d}.parquet")
            kept += frame.height
            parts += 1
            chunk.clear()

    with raw_path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            total += 1
            chunk.append(line)
            if len(chunk) >= chunk_size:
                flush()
    flush()
    return {"total_lines": total, "parsed_lines": kept, "malformed_lines": total - kept}


def window_expr() -> pl.Expr:
    return pl.col("timestamp").dt.truncate(f"{WINDOW_S}s").alias("window")


def split_windows(lines: pl.LazyFrame) -> tuple[pl.DataFrame, dict]:
    windows = (
        lines.select(window_expr())
        .unique()
        .sort("window")
        .with_columns(
            ("win_" + (pl.col("window").dt.epoch("s") // WINDOW_S).cast(pl.String)).alias(
                "block_id"
            ),
            pl.col("window").alias("first_seen"),
        )
        .collect()
    )
    return assign_splits(windows)


def parse_templates(lines: pl.LazyFrame, train_end: datetime, sim_th: float) -> tuple:
    lines = lines.with_columns(mask_expr(masks=BGL_MASKS))
    train_messages = (
        lines.filter(pl.col("timestamp") < train_end)
        .select("masked")
        .unique(maintain_order=True)
        .collect()["masked"]
    )
    drain = Drain(depth=4, sim_th=sim_th).fit(train_messages)
    messages = lines.select("masked").unique().collect()["masked"].to_list()
    ids = []
    for message in messages:
        cluster = drain.match(message)
        ids.append(cluster.cluster_id if cluster else UNKNOWN_ID)
    message_map = pl.DataFrame(
        {"masked": messages, "template_id": ids},
        schema={"masked": pl.Utf8, "template_id": pl.Int32},
    )
    return drain, message_map, len(train_messages)


def build_sessions(lines: pl.LazyFrame, message_map: pl.DataFrame, splits: pl.DataFrame):
    per_line = (
        lines.with_columns(mask_expr(masks=BGL_MASKS), window_expr())
        .join(message_map.lazy(), on="masked", how="left")
        .join(splits.lazy().select("window", "block_id", "split"), on="window", how="left")
        .sort("block_id", "timestamp", "line_id")
    )
    return (
        per_line.group_by("block_id", maintain_order=True)
        .agg(
            pl.col("split").first(),
            pl.col("label").max().cast(pl.Int8).alias("label"),
            pl.col("template_id").alias("template_ids"),
            pl.col("timestamp")
            .diff()
            .dt.total_microseconds()
            .truediv(1e6)
            .fill_null(0)
            .cast(pl.Float32)
            .alias("gaps_s"),
            pl.col("line_id").alias("line_ids"),
            pl.len().cast(pl.UInt32).alias("n_lines"),
            (pl.col("template_id") == UNKNOWN_ID).sum().cast(pl.UInt32).alias("n_unknown"),
            pl.col("label").sum().cast(pl.UInt32).alias("n_alert_lines"),
            pl.col("timestamp").min().alias("start"),
            pl.col("timestamp").max().alias("end"),
        )
        .with_columns((pl.col("end") - pl.col("start")).dt.total_seconds().alias("duration_s"))
        .sort("start")
        .collect()
    )


def summarize(sessions: pl.DataFrame) -> dict:
    per_split = (
        sessions.group_by("split")
        .agg(
            pl.len().alias("windows"),
            pl.col("label").sum().alias("anomalies"),
            pl.col("label").mean().round(4).alias("anomaly_rate"),
            pl.col("n_lines").sum().alias("lines"),
            (pl.col("n_unknown") > 0).sum().alias("windows_with_unknown"),
        )
        .sort("split")
    )
    n = sessions["n_lines"]
    anomalies = sessions.filter(pl.col("label") == 1)
    first_alert = anomalies.select(
        pl.col("template_ids").list.len().alias("len"),
    )
    return {
        "windows": sessions.height,
        "per_split": {
            r["split"]: {k: v for k, v in r.items() if k != "split"}
            for r in per_split.iter_rows(named=True)
        },
        "window_lines": {
            "median": float(n.median()),
            "p95": float(n.quantile(0.95)),
            "p99": float(n.quantile(0.99)),
            "max": int(n.max()),
            "share_over_128": round(float((n > 128).mean()), 4),
        },
        "anomalous_windows_over_128_lines": int((first_alert["len"] > 128).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BGL 60-second window sessions.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw/BGL/BGL.log"))
    parser.add_argument("--interim", type=Path, default=Path("data/interim"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache/minilm_cache.npz"))
    parser.add_argument("--sim-th", type=float, default=0.5)
    parser.add_argument("--skip-ingest", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    lines_dir = args.interim / "bgl_lines"

    if not args.skip_ingest:
        print("1/5 ingest:", ingest(args.raw, lines_dir))
    lines = pl.scan_parquet(lines_dir / "*.parquet")

    splits, meta = split_windows(lines)
    (args.interim / "bgl_split.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("2/5 split:", meta["counts"])

    train_end = datetime.fromisoformat(meta["train_end"])
    drain, message_map, n_train = parse_templates(lines, train_end, args.sim_th)
    print(f"3/5 parse: {len(drain.clusters)} templates from {n_train:,} unique train messages")

    sessions = build_sessions(lines, message_map, splits)
    validate_sessions(sessions, WindowSessionSchema)
    args.out.mkdir(parents=True, exist_ok=True)
    sessions.write_parquet(args.out / "bgl_sessions.parquet")
    line_counts = dict(
        sessions.select(pl.col("template_ids").explode()).group_by("template_ids").len().iter_rows()
    )
    templates = {
        str(c.cluster_id): {"template": c.template, "lines": int(line_counts.get(c.cluster_id, 0))}
        for c in drain.clusters
    }
    templates_path = args.interim / "bgl_templates.json"
    templates_path.write_text(json.dumps(templates, indent=2), encoding="utf-8")
    stats = summarize(sessions)
    stats["templates"] = len(drain.clusters)
    stats["unknown_lines"] = int(line_counts.get(UNKNOWN_ID, 0))
    (args.out / "bgl_sessions_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("4/5 sessions:", json.dumps(stats, indent=2))

    ids, vectors = embed_template_file(templates_path, TemplateEmbedder(args.cache))
    np.savez(args.out / "bgl_embeddings.npz", ids=ids, vectors=vectors)
    print(f"5/5 embeddings: {vectors.shape}  ({time.perf_counter() - start:.0f}s total)")


if __name__ == "__main__":
    main()
