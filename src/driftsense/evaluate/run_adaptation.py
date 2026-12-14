"""Experiment E4 (adaptation): how much of the damage done by drift can A1-A3 repair?

For each drift scenario, the test period (in time order) is split into a POOL of recent
sessions (first 20%, available for adaptation) and an EVALUATION part (last 80%).
Every method is scored on the evaluation part only.

Recovery = (F1_method - F1_A0) / (F1_no_drift - F1_A0): 0 = no help, 1 = fully repaired.

Run:
    uv run python -m driftsense.evaluate.run_adaptation --config configs/e4_adaptation.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from driftsense.drift.adapt import finetune_head, label_sample, recalibrate
from driftsense.drift.driftbench import mutate, resolve
from driftsense.evaluate.metrics import best_f1_threshold, evaluate
from driftsense.features.embeddings import TemplateEmbedder
from driftsense.models.driftsense import DriftSense

COLUMNS = ("template_ids", "gaps_s", "n_lines", "label")


def drifted(test, templates, embedder, checkpoint, operator, rate, seed):
    """Test sessions as DriftSense sees them after the drift, plus a matching model."""
    model = DriftSense.load(checkpoint)
    if operator == "none":
        return test, model, ([], np.zeros((0, model.table.vectors.shape[1]), np.float32))
    mutated, new_texts, _ = mutate(test, templates, operator, rate, seed=seed)
    view = resolve(mutated, new_texts, templates, keep_unknown_text=True)
    new_ids = sorted(set(view["template_ids"].explode().to_list()) & set(new_texts))
    dim = model.table.vectors.shape[1]
    vectors = (
        embedder.embed([new_texts[i] for i in new_ids])
        if new_ids
        else np.zeros((0, dim), np.float32)  # e.g. merge: no new texts
    )
    if new_ids:
        model.extend_templates(np.array(new_ids), vectors)
    return view, model, (new_ids, vectors)


def measure(model, data, threshold, labels):
    scores = model.score(data)
    m = evaluate(labels, scores, threshold)
    return {k: m[k] for k in ("pr_auc", "f1", "precision", "recall", "false_alarm_rate")}


def result_row(scenario, method, labels_used, seconds, model, evaluation, threshold) -> dict:
    row = {
        "method": method,
        "labels_used": labels_used,
        "cpu_seconds": round(seconds, 2),
        **measure(model, evaluation, threshold, evaluation["label"].to_numpy()),
    }
    print(
        f"  {scenario:10s} {method:12s} labels={labels_used:<6} F1={row['f1']:.4f} "
        f"P={row['precision']:.3f} R={row['recall']:.3f} FAR={row['false_alarm_rate']:.4f}"
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="E4: adaptation after drift.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_cfg = yaml.safe_load(Path(cfg["model_config"]).read_text(encoding="utf-8"))
    torch.set_num_threads(model_cfg["threads"])

    templates = {
        int(k): v["template"]
        for k, v in json.loads(Path(cfg["templates"]).read_text(encoding="utf-8")).items()
    }
    embedder = TemplateEmbedder(Path(cfg["embedding_cache"]))
    sessions = pl.read_parquet(model_cfg["sessions"])
    train = sessions.filter(pl.col("split") == "train")
    val = sessions.filter(pl.col("split") == "val")
    test = sessions.filter(pl.col("split") == "test").sort("start")
    n_pool = int(test.height * cfg["pool_share"])

    base = DriftSense.load(cfg["checkpoint"])
    val_threshold = best_f1_threshold(val["label"].to_numpy(), base.score(val))
    clean_eval = test.slice(n_pool)
    no_drift = measure(base, clean_eval, val_threshold, clean_eval["label"].to_numpy())
    print(f"no drift (A0 on clean test): F1={no_drift['f1']:.4f}")

    all_results = {"no_drift_reference": no_drift, "scenarios": []}
    for sc in cfg["scenarios"]:
        name = f"{sc['operator']}@{sc['rate']}"
        view, model, (new_ids, new_vectors) = drifted(
            test, templates, embedder, cfg["checkpoint"], sc["operator"], sc["rate"], cfg["seed"]
        )
        pool, evaluation = view.slice(0, n_pool), view.slice(n_pool)
        y = evaluation["label"].to_numpy()
        rows = []

        rows.append(result_row(name, "A0", 0, 0.0, model, evaluation, val_threshold))

        start = time.perf_counter()
        tau = recalibrate(model, pool, cfg["alpha"])
        rows.append(result_row(name, "A1", 0, time.perf_counter() - start, model, evaluation, tau))

        for k in cfg["label_budgets"]:
            per_seed = []
            for s in cfg["a2_seeds"]:
                start = time.perf_counter()
                labelled = label_sample(pool, k, seed=s)
                adapted = finetune_head(model, labelled, seed=s)
                tau = recalibrate(adapted, pool, cfg["alpha"])
                seconds = time.perf_counter() - start
                per_seed.append(
                    (seconds, measure(adapted, evaluation, tau, y), int(labelled["label"].sum()))
                )
            mean = {key: float(np.mean([p[1][key] for p in per_seed])) for key in per_seed[0][1]}
            rows.append(
                {
                    "method": f"A2 (k={k})",
                    "labels_used": k,
                    "cpu_seconds": round(float(np.mean([p[0] for p in per_seed])), 2),
                    **mean,
                    "f1_std": float(np.std([p[1]["f1"] for p in per_seed])),
                    "anomalies_in_labels": [p[2] for p in per_seed],
                }
            )
            print(
                f"  {name:10s} {'A2 (k=' + str(k) + ')':12s} labels={k:<6} F1={mean['f1']:.4f} "
                f"P={mean['precision']:.3f} R={mean['recall']:.3f} "
                f"FAR={mean['false_alarm_rate']:.4f}"
            )

        if cfg["run_full_retrain"]:
            start = time.perf_counter()
            ids = np.concatenate([base.table.ids, np.array(new_ids, dtype=np.int64)])
            vectors = np.vstack([base.table.vectors[2:], new_vectors]).astype(np.float32)
            retrain = pl.concat(
                [train.select(COLUMNS), pool.select(COLUMNS)], how="vertical_relaxed"
            )
            full = DriftSense((ids, vectors), **model_cfg["model"], log=None)
            full.fit(retrain, val, seed=cfg["seed"])
            tau = best_f1_threshold(val["label"].to_numpy(), full.score(val))
            rows.append(
                result_row(
                    name, "A3", pool.height, time.perf_counter() - start, full, evaluation, tau
                )
            )

        a0 = rows[0]["f1"]
        for r in rows:
            lost = no_drift["f1"] - a0
            r["recovery"] = float((r["f1"] - a0) / lost) if lost > 1e-9 else None
        all_results["scenarios"].append({"scenario": name, "results": rows})

    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    lines = [
        "# E4 adaptation after drift (HDFS test period; pool = first "
        f"{cfg['pool_share']:.0%}, scored on the last {1 - cfg['pool_share']:.0%})",
        "",
        f"No-drift reference F1 = {no_drift['f1']:.4f}. Recovery = share of the lost F1 "
        f"won back (1.0 = fully repaired). A1/A2 thresholds: conformal, alpha = {cfg['alpha']}. "
        "A2 = mean of 3 label samples.",
        "",
        "| Scenario | Method | Labels | CPU s | F1 | Precision | Recall | False alarms "
        "| Recovery |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for scenario in all_results["scenarios"]:
        for r in scenario["results"]:
            rec = "-" if r["recovery"] is None else f"{r['recovery']:.2f}"
            lines.append(
                f"| {scenario['scenario']} | {r['method']} | {r['labels_used']} | "
                f"{r['cpu_seconds']} | {r['f1']:.4f} | {r['precision']:.4f} | "
                f"{r['recall']:.4f} | {r['false_alarm_rate']:.4f} | {rec} |"
            )
    markdown = "\n".join(lines) + "\n"
    (out / "results.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)


if __name__ == "__main__":
    main()
