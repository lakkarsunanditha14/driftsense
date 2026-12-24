"""Step 0 check: which brand-new messages still raise false alarms? (validation only)

One extra line with a new message is inserted into NORMAL validation sessions, at the same
random position for every message. For each DriftBench "unseen" message (dev and final word
lists) and each seed: the share of those sessions that raise an alert.

Run:
    uv run python -m driftsense.evaluate.run_message_check \
        --config configs/e9e_seed_variability.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from driftsense.drift.driftbench import UNSEEN_ID_BASE, VOCABS
from driftsense.evaluate.metrics import best_f1_threshold
from driftsense.evaluate.run_e2 import load_yaml
from driftsense.features.embeddings import TemplateEmbedder
from driftsense.models.driftsense import DriftSense


def insert_line(sessions: pl.DataFrame, positions, template_id: int) -> pl.DataFrame:
    """Every session with one extra line, logged in the same second as its neighbour."""
    ids = [list(s) for s in sessions["template_ids"].to_list()]
    gaps = [list(g) for g in sessions["gaps_s"].to_list()]
    for s, g, p in zip(ids, gaps, positions, strict=True):
        s.insert(p, template_id)
        g.insert(p, 0.0)
    return sessions.with_columns(
        pl.Series("template_ids", ids, dtype=pl.List(pl.Int32)),
        pl.Series("gaps_s", gaps, dtype=pl.List(pl.Float32)),
        pl.Series("n_lines", [len(s) for s in ids], dtype=pl.UInt32),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="False alarms per new message (validation).")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sessions", type=int, default=1000, help="normal sessions per message")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    torch.set_num_threads(args.threads)

    val = pl.read_parquet(cfg["sessions"]).filter(pl.col("split") == "val")
    val = val.sample(fraction=1.0, seed=1, shuffle=True)
    half = val.height // 2
    val_thr = val.head(half)
    normal = val.tail(val.height - half).filter(pl.col("label") == 0).head(args.sessions)
    messages = [(v, m) for v in ("final", "dev") for m in VOCABS[v].unseen_messages]
    vectors = TemplateEmbedder(Path(cfg["embedding_cache"])).embed([m for _, m in messages])
    ids = np.arange(UNSEEN_ID_BASE, UNSEEN_ID_BASE + len(messages))
    rng = np.random.default_rng(0)
    positions = [int(rng.integers(0, n + 1)) for n in normal["n_lines"].to_list()]
    frames = [insert_line(normal, positions, int(i)) for i in ids]

    rates = {}
    for seed in cfg["seeds"]:
        model = DriftSense.load(cfg["checkpoint"].format(seed=seed))
        threshold = best_f1_threshold(val_thr["label"].to_numpy(), model.score(val_thr))
        model.extend_templates(ids, vectors)
        rates[seed] = [float((model.score(f) >= threshold).mean()) for f in frames]

    rows = [
        {"vocab": v, "message": m, "per_seed": {s: rates[s][k] for s in rates}}
        for k, (v, m) in enumerate(messages)
    ]
    lines = [
        f"# False alarms after ONE new line ({normal.height} normal validation sessions)",
        "",
        "Share of sessions that raise an alert, v1.1 seeds "
        f"{min(rates)}-{max(rates)}. Word list `final` is used by the test, `dev` is not.",
        "",
        "| Word list | New message | " + " | ".join(f"s{s}" for s in rates) + " | mean |",
        "|---|---|" + "---|" * (len(rates) + 1),
    ]
    for r in rows:
        shares = list(r["per_seed"].values())
        text = r["message"].replace("<", "&lt;").replace(">", "&gt;")
        lines.append(
            f"| {r['vocab']} | {text} | "
            + " | ".join(f"{x:.2f}" for x in shares)
            + f" | {np.mean(shares):.2f} |"
        )
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "new_messages.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out / "new_messages.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
