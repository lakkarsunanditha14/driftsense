"""Experiment E1 (ours): train and evaluate the DriftSense Transformer.

Same protocol as every other model: threshold on validation, metrics on test, bootstrap CI.
`train_fraction` < 1 trains on a random subsample of the training sessions (fast dev runs);
validation and test are always complete.

Run:
    uv run python -m driftsense.evaluate.run_driftsense --config configs/e1_driftsense.yaml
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
from driftsense.models.driftsense import DriftSense


def load_embeddings(path: str) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["ids"], data["vectors"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DriftSense Transformer.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(cfg["threads"])

    sessions = pl.read_parquet(cfg["sessions"])
    split = {name: sessions.filter(pl.col("split") == name) for name in ("train", "val", "test")}
    labels = {name: split[name]["label"].to_numpy().astype(np.int8) for name in ("val", "test")}
    embeddings = load_embeddings(cfg["embeddings"])
    name = "driftsense" if cfg["train_fraction"] >= 1 else f"driftsense_{cfg['train_fraction']}"

    runs = []
    for seed in cfg["seeds"]:
        train = split["train"]
        if cfg["train_fraction"] < 1:
            train = train.sample(fraction=cfg["train_fraction"], seed=seed)
        print(f"seed={seed}: training on {train.height:,} sessions")
        start = time.perf_counter()
        model = DriftSense(embeddings, **cfg["model"]).fit(train, split["val"], seed=seed)
        train_seconds = round(time.perf_counter() - start, 2)
        val_scores, test_scores = model.score(split["val"]), model.score(split["test"])
        threshold = best_f1_threshold(labels["val"], val_scores)
        run = {
            "model": name,
            "seed": seed,
            "params": {**model.params(), "train_sessions": train.height},
            "train_seconds": train_seconds,
            "val_pr_auc_history": model.history_,
            "val": evaluate(labels["val"], val_scores, threshold),
            "test": evaluate(labels["test"], test_scores, threshold),
            "_test_scores": test_scores,
        }
        runs.append(run)
        t = run["test"]
        print(
            f"{name} seed={seed}  test PR-AUC={t['pr_auc']:.4f}  F1={t['f1']:.4f}"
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
    markdown = to_markdown(summary, title="E1 DriftSense Transformer")
    (out / "results.md").write_text(markdown, encoding="utf-8")
    if cfg["mlflow"]["enabled"]:
        log_to_mlflow(runs, cfg["mlflow"])
    print(markdown)


if __name__ == "__main__":
    main()
