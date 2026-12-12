"""Experiment E1 (deep baseline): train and evaluate the DeepLog-style LSTM over 5 seeds.

Same protocol as run_baselines: threshold on validation, metrics on test, bootstrap CI.

Run:
    uv run python -m driftsense.evaluate.run_deeplog --config configs/e1_deeplog.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
import yaml

from driftsense.evaluate.metrics import best_f1_threshold, evaluate
from driftsense.evaluate.run_baselines import log_to_mlflow, summarize, to_markdown
from driftsense.models.deeplog import DeepLog


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DeepLog baseline.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(max(1, torch.get_num_threads()))

    sessions = pl.read_parquet(cfg["sessions"])
    split = {name: sessions.filter(pl.col("split") == name) for name in ("train", "val", "test")}
    labels = {name: df["label"].to_numpy().astype(np.int8) for name, df in split.items()}

    runs = []
    for seed in cfg["seeds"]:
        start = time.perf_counter()
        model = DeepLog(**cfg["model"]).fit(split["train"], split["val"], seed=seed)
        train_seconds = round(time.perf_counter() - start, 2)
        val_scores, test_scores = model.score(split["val"]), model.score(split["test"])
        threshold = best_f1_threshold(labels["val"], val_scores)
        run = {
            "model": "deeplog",
            "seed": seed,
            "params": model.params(),
            "train_seconds": train_seconds,
            "val_loss_history": model.history_,
            "val": evaluate(labels["val"], val_scores, threshold),
            "test": evaluate(labels["test"], test_scores, threshold),
            "_test_scores": test_scores,
        }
        runs.append(run)
        t = run["test"]
        print(
            f"deeplog seed={seed}  test PR-AUC={t['pr_auc']:.4f}  F1={t['f1']:.4f}"
            f"  P={t['precision']:.4f}  R={t['recall']:.4f}"
            f"  ({train_seconds}s, {model.epochs_run_} epochs)"
        )

    summary = summarize(
        runs, {"test": SimpleNamespace(labels=labels["test"])}, cfg["bootstrap_resamples"]
    )
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    clean_runs = [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs]
    (out / "results.json").write_text(
        json.dumps({"summary": summary, "runs": clean_runs}, indent=2), encoding="utf-8"
    )
    markdown = to_markdown(summary, title="E1 DeepLog")
    (out / "results.md").write_text(markdown, encoding="utf-8")
    if cfg["mlflow"]["enabled"]:
        log_to_mlflow(runs, cfg["mlflow"])
    print(markdown)


if __name__ == "__main__":
    main()
