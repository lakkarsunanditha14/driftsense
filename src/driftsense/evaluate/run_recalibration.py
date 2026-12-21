"""Experiment E9b (v1.1): does label-free recalibration remove threshold-only false alarms?

E9 showed that the augmented model ranks sessions almost perfectly under every drift
(PR-AUC >= 0.96) but, on some seeds, its clean-validation alert threshold sits too low
once logs are reworded. Here every saved model (v1.0 and v1.1, all seeds) faces every
DriftBench scenario, with the E4 protocol:

    test period in time order -> drift applied -> first `pool_share` = recent traffic
    (unlabelled) -> threshold from one of three methods -> F1 on the rest of the period

    A0        the clean-validation threshold (no recalibration)
    A1        conformal threshold at `alpha` from the recent scores (as in E4)
    A1-shift  validation threshold moved by the change in the median score (new in v1.1)

The monitor raises no alarm on clean data, so in practice recalibration only runs after a
drift alarm; the clean rows of A1 and A1-shift are shown for completeness only.

Run:
    uv run python -m driftsense.evaluate.run_recalibration --config configs/e9b_recalibration.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from driftsense.drift.adapt import conformal_threshold, shift_threshold
from driftsense.evaluate.metrics import best_f1_threshold, evaluate
from driftsense.evaluate.run_e2 import build_scenarios, load_yaml
from driftsense.features.embeddings import TemplateEmbedder
from driftsense.models.driftsense import DriftSense

METHODS = ("A0", "A1", "A1-shift")
OPERATORS = ("clean", "insert", "delete", "synonym", "split", "merge", "unseen", "order")


def run_model_seed(name, path, seed, val, scenarios, n_pool, cfg) -> list[dict]:
    model = DriftSense.load(path)
    val_scores = model.score(val)
    threshold = best_f1_threshold(val["label"].to_numpy(), val_scores)
    rows = []
    for (op, rate), sc in scenarios.items():
        scored = DriftSense.load(path)  # fresh lookup table for every scenario
        if sc["new_ids"]:
            scored.extend_templates(np.array(sc["new_ids"]), sc["vectors"])
        scores = scored.score(sc["text"])
        labels = sc["text"]["label"].to_numpy()
        pool, later, later_labels = scores[:n_pool], scores[n_pool:], labels[n_pool:]
        thresholds = {
            "A0": threshold,
            "A1": conformal_threshold(pool, cfg["alpha"]),
            "A1-shift": shift_threshold(pool, val_scores, threshold),
        }
        for method, tau in thresholds.items():
            e = evaluate(later_labels, later, tau)
            rows.append(
                {
                    "model": name,
                    "seed": seed,
                    "operator": op,
                    "rate": rate,
                    "method": method,
                    **{k: float(e[k]) for k in ("f1", "precision", "recall", "pr_auc")},
                }
            )
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    df = pl.DataFrame(rows)
    out = df.group_by("model", "operator", "rate", "method").agg(
        pl.len().alias("n_seeds"),
        *[pl.col(m).mean().alias(f"{m}_mean") for m in ("f1", "precision", "recall", "pr_auc")],
        pl.col("f1").std().alias("f1_std"),
    )
    return out.sort("model", "method", "operator", "rate").to_dicts()


def to_markdown(summary: list[dict], rate: float, models: list[str]) -> str:
    by = {(s["model"], s["method"], s["operator"], s["rate"]): s for s in summary}
    lines = [
        f"## Rate = {rate:.0%} of log lines (F1, mean over seeds; scored on the later "
        "80% of the test period)",
        "",
        "| Model | Threshold | " + " | ".join(OPERATORS) + " |",
        "|---|---|" + "---|" * len(OPERATORS),
    ]
    for model in models:
        for method in METHODS:
            cells = []
            for op in OPERATORS:
                s = by.get((model, method, op, 0.0 if op == "clean" else rate))
                cells.append("-" if s is None else f"{s['f1_mean']:.3f}")
            lines.append(f"| {model} | {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="E9b: label-free recalibration after drift.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="use only N sessions per split (smoke test)")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    torch.set_num_threads(cfg["threads"])
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)

    sessions = pl.read_parquet(cfg["sessions"])
    val = sessions.filter(pl.col("split") == "val")
    test = sessions.filter(pl.col("split") == "test").sort("start")  # time order matters
    if args.limit:
        val = val.sample(n=min(args.limit, val.height), seed=0)
        test = test.head(args.limit)
    templates = {
        int(k): v["template"]
        for k, v in json.loads(Path(cfg["templates"]).read_text(encoding="utf-8")).items()
    }
    start = time.perf_counter()
    scenarios = build_scenarios(
        test, templates, TemplateEmbedder(Path(cfg["embedding_cache"])), cfg
    )
    n_pool = int(test.height * cfg["pool_share"])
    print(
        f"Built {len(scenarios)} scenarios in {time.perf_counter() - start:.0f}s; "
        f"pool = first {n_pool} of {test.height} test sessions"
    )

    rows = []
    for name, pattern in cfg["models"].items():
        for seed in cfg["seeds"]:
            partial = out / f"partial_{name}_seed{seed}.json"
            if partial.exists() and not args.limit:
                print(f"{name} seed {seed}: already done")
                rows += json.loads(partial.read_text(encoding="utf-8"))
                continue
            start = time.perf_counter()
            seed_rows = run_model_seed(
                name, pattern.format(seed=seed), seed, val, scenarios, n_pool, cfg
            )
            print(f"{name} seed {seed}: done in {time.perf_counter() - start:.0f}s")
            if not args.limit:
                partial.write_text(json.dumps(seed_rows, indent=1), encoding="utf-8")
            rows += seed_rows

    summary = summarize(rows)
    (out / "results.json").write_text(json.dumps({"summary": summary}, indent=2), encoding="utf-8")
    models = list(cfg["models"])
    markdown = (
        "# E9b label-free recalibration after drift (HDFS test period)\n\n"
        f"Recent traffic = first {cfg['pool_share']:.0%} of the drifted test period, "
        f"unlabelled. A0 = clean-validation threshold; A1 = conformal, alpha = {cfg['alpha']}; "
        "A1-shift = validation threshold + change in median score.\n\n"
        + to_markdown(summary, 0.2, models)
        + "\n"
        + to_markdown(summary, 0.3, models)
    )
    (out / "results.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)


if __name__ == "__main__":
    main()
