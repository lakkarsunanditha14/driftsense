"""Experiment E1 (baselines): train, evaluate and log PCA, Isolation Forest and LightGBM.

For each model and seed:
    fit on train  ->  score val + test  ->  choose threshold on val  ->  metrics on test
Then: mean +/- std across seeds, a bootstrap CI on the seed-0 test scores, MLflow logging,
and a JSON + Markdown results file.

Run:
    uv run python -m driftsense.evaluate.run_baselines --config configs/e1_baselines.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from driftsense.evaluate.metrics import best_f1_threshold, bootstrap_ci, evaluate
from driftsense.features.counts import CountVectorizer, session_stats
from driftsense.models.baselines import MODELS, SplitData

SPLITS = ("train", "val", "test")
REPORTED = ("pr_auc", "roc_auc", "f1", "precision", "recall", "false_alarm_rate")


def build_splits(sessions: pl.DataFrame) -> tuple[dict[str, SplitData], CountVectorizer]:
    frames = {name: sessions.filter(pl.col("split") == name) for name in SPLITS}
    vectorizer = CountVectorizer().fit(frames["train"])  # vocabulary + idf from TRAIN only
    data = {
        name: SplitData(
            counts=vectorizer.counts(frame),
            tfidf=vectorizer.tfidf(frame),
            stats=session_stats(frame),
            labels=frame["label"].to_numpy().astype(np.int8),
        )
        for name, frame in frames.items()
    }
    return data, vectorizer


def run_one(model_name: str, params: dict, data: dict[str, SplitData], seed: int) -> dict:
    params = dict(params)
    model_type = params.pop("type")
    start = time.perf_counter()
    model = MODELS[model_type](**params).fit(data["train"], data["val"], seed=seed)
    train_seconds = time.perf_counter() - start
    val_scores, test_scores = model.score(data["val"]), model.score(data["test"])
    threshold = best_f1_threshold(data["val"].labels, val_scores)
    return {
        "model": model_name,
        "seed": seed,
        "params": model.params(),
        "train_seconds": round(train_seconds, 2),
        "val": evaluate(data["val"].labels, val_scores, threshold),
        "test": evaluate(data["test"].labels, test_scores, threshold),
        "_test_scores": test_scores,
    }


def summarize(runs: list[dict], data: dict[str, SplitData], n_resamples: int) -> dict:
    summary = {}
    for model_name in dict.fromkeys(r["model"] for r in runs):
        model_runs = [r for r in runs if r["model"] == model_name]
        test = {k: [r["test"][k] for r in model_runs] for k in REPORTED}
        first = model_runs[0]
        summary[model_name] = {
            "n_seeds": len(model_runs),
            "test_mean": {k: float(np.mean(v)) for k, v in test.items()},
            "test_std": {k: float(np.std(v)) for k, v in test.items()},
            "bootstrap_seed0": bootstrap_ci(
                data["test"].labels,
                first["_test_scores"],
                first["test"]["threshold"],
                n_resamples=n_resamples,
            ),
            "params": first["params"],
        }
    return summary


def to_markdown(summary: dict, title: str = "E1 baselines") -> str:
    lines = [
        f"# {title} (HDFS, chronological split, test set)",
        "",
        "Threshold chosen on validation (best F1), applied unchanged to test. "
        "Mean +/- std over seeds; 95% CI from 1,000 bootstrap resamples (seed 0).",
        "",
        "| Model | Seeds | PR-AUC | PR-AUC 95% CI | F1 | F1 95% CI | Precision | Recall |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, s in summary.items():
        m, sd, ci = s["test_mean"], s["test_std"], s["bootstrap_seed0"]
        lines.append(
            f"| {name} | {s['n_seeds']} | {m['pr_auc']:.4f} +/- {sd['pr_auc']:.4f} | "
            f"[{ci['pr_auc_ci'][0]:.4f}, {ci['pr_auc_ci'][1]:.4f}] | "
            f"{m['f1']:.4f} +/- {sd['f1']:.4f} | [{ci['f1_ci'][0]:.4f}, {ci['f1_ci'][1]:.4f}] | "
            f"{m['precision']:.4f} | {m['recall']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def log_to_mlflow(runs: list[dict], cfg: dict) -> None:
    import mlflow

    mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment"])
    for r in runs:
        with mlflow.start_run(run_name=f"{r['model']}-seed{r['seed']}"):
            mlflow.log_params({"model": r["model"], "seed": r["seed"], **r["params"]})
            mlflow.log_metrics({f"test_{k}": r["test"][k] for k in REPORTED})
            mlflow.log_metrics({f"val_{k}": r["val"][k] for k in REPORTED})
            mlflow.log_metric("train_seconds", r["train_seconds"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E1 baseline experiments.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--models", nargs="*", help="subset of models to run")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    data, vectorizer = build_splits(pl.read_parquet(cfg["sessions"]))
    print(f"Features: {len(vectorizer.vocab)} template columns + 6 stats")

    runs = []
    for model_name, params in cfg["models"].items():
        if args.models and model_name not in args.models:
            continue
        deterministic = MODELS[params["type"]].deterministic
        seeds = cfg["seeds"][:1] if deterministic else cfg["seeds"]
        for seed in seeds:
            run = run_one(model_name, params, data, seed)
            runs.append(run)
            t = run["test"]
            print(
                f"{model_name:14s} seed={seed}  test PR-AUC={t['pr_auc']:.4f}  F1={t['f1']:.4f}"
                f"  P={t['precision']:.4f}  R={t['recall']:.4f}  ({run['train_seconds']}s)"
            )

    summary = summarize(runs, data, cfg["bootstrap_resamples"])
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    clean_runs = [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs]
    (out / "results.json").write_text(
        json.dumps({"summary": summary, "runs": clean_runs}, indent=2), encoding="utf-8"
    )
    (out / "results.md").write_text(to_markdown(summary), encoding="utf-8")
    if cfg["mlflow"]["enabled"]:
        log_to_mlflow(runs, cfg["mlflow"])
    print(to_markdown(summary))


if __name__ == "__main__":
    main()
