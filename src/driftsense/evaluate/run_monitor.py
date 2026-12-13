"""P6.3 check: does the drift monitor catch injected drift, and stay quiet on clean data?

Validation sessions in time order are cut into:
    reference (first 40%)  -> what "normal traffic" looks like
    tuning    (next 30%)   -> clean windows that set each signal's alarm threshold
    evaluation (last 30%)  -> clean, and again with every DriftBench operator and rate
Then the monitor also watches the real (un-mutated) test period.

Run:
    uv run python -m driftsense.evaluate.run_monitor --config configs/p6_monitor.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from driftsense.drift.driftbench import OPERATORS, mutate, resolve
from driftsense.drift.monitor import SIGNALS, DriftMonitor, Window
from driftsense.features.embeddings import TemplateEmbedder
from driftsense.models.driftsense import DriftSense


def session_means(sessions: pl.DataFrame, model: DriftSense, chunk: int = 2000) -> np.ndarray:
    """Mean MiniLM vector per session, computed in chunks to keep memory small."""
    out = []
    for start in range(0, sessions.height, chunk):
        part = sessions.slice(start, chunk)
        rows = model.table.rows(part["template_ids"].explode().to_numpy())
        lengths = part["template_ids"].list.len().to_numpy().astype(np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        sums = np.add.reduceat(model.table.vectors[rows], offsets, axis=0)
        out.append(sums / lengths[:, None])
    return np.vstack(out).astype(np.float32)


def to_window(id_view: pl.DataFrame, text_view: pl.DataFrame, model: DriftSense) -> Window:
    return Window(
        n_lines=int(id_view["n_lines"].sum()),
        n_unknown=int(id_view["n_unknown"].sum()),
        vectors=session_means(text_view, model),
        scores=model.score(text_view),
    )


def chunks(df: pl.DataFrame, size: int) -> list[pl.DataFrame]:
    return [df.slice(i, size) for i in range(0, df.height - size + 1, size)]


def main() -> None:
    parser = argparse.ArgumentParser(description="P6.3: check the drift monitor.")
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
    sessions = pl.read_parquet(model_cfg["sessions"]).sort("start")
    val = sessions.filter(pl.col("split") == "val")
    test = sessions.filter(pl.col("split") == "test")
    n_ref = int(val.height * cfg["reference_share"])
    n_tune = int(val.height * cfg["tuning_share"])
    reference, tuning, evaluation = (
        val.slice(0, n_ref),
        val.slice(n_ref, n_tune),
        val.slice(n_ref + n_tune),
    )
    size = cfg["window"]

    model = DriftSense.load(cfg["checkpoint"])
    monitor = DriftMonitor(seed=cfg["seed"]).fit_reference(to_window(reference, reference, model))
    monitor.fit_thresholds([to_window(w, w, model) for w in chunks(tuning, size)])
    print("Alarm thresholds:", {k: round(v, 4) for k, v in monitor.thresholds.items()})

    def watch(id_view: pl.DataFrame, text_view: pl.DataFrame, m: DriftSense) -> dict:
        checks = [
            monitor.check(to_window(a, b, m))
            for a, b in zip(chunks(id_view, size), chunks(text_view, size), strict=True)
        ]
        return {
            "windows": len(checks),
            "alarm_rate": float(np.mean([c["alarm"] for c in checks])),
            "fired_share": {s: float(np.mean([s in c["fired"] for c in checks])) for s in SIGNALS},
            "mean_signals": {s: float(np.mean([c[s] for c in checks])) for s in SIGNALS},
        }

    results = {
        "thresholds": monitor.thresholds,
        "clean_validation": watch(evaluation, evaluation, model),
    }
    print(f"clean validation : alarm rate {results['clean_validation']['alarm_rate']:.2f}")

    results["injected"] = []
    for operator in OPERATORS:
        for rate in cfg["rates"]:
            mutated, new_texts, _ = mutate(evaluation, templates, operator, rate, seed=cfg["seed"])
            id_view = resolve(mutated, new_texts, templates, keep_unknown_text=False)
            text_view = resolve(mutated, new_texts, templates, keep_unknown_text=True)
            m = DriftSense.load(cfg["checkpoint"])  # fresh lookup table per scenario
            remaining = sorted(
                {t for t in new_texts if t in set(text_view["template_ids"].explode().to_list())}
            )
            if remaining:
                m.extend_templates(
                    np.array(remaining), embedder.embed([new_texts[t] for t in remaining])
                )
            r = {"operator": operator, "rate": rate, **watch(id_view, text_view, m)}
            results["injected"].append(r)
            fired = ", ".join(f"{s}={v:.2f}" for s, v in r["fired_share"].items())
            print(f"{operator:8s} rate={rate:<5} alarm rate {r['alarm_rate']:.2f}   ({fired})")

    results["real_test_period"] = watch(test, test, model)
    print(
        f"real test period : alarm rate {results['real_test_period']['alarm_rate']:.2f}  "
        f"{results['real_test_period']['fired_share']}"
    )

    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = [
        "# P6.3 drift monitor (HDFS validation windows of "
        f"{size} sessions; reference = first {cfg['reference_share']:.0%} of validation)",
        "",
        "Alarm rate = share of windows that raised a drift alarm (higher is better under drift, "
        "lower is better on clean data).",
        "",
        "| Scenario | Rate | Alarm rate | unknown_rate fired | mmd fired | score_ks fired |",
        "|---|---|---|---|---|---|",
    ]
    clean = results["clean_validation"]
    lines.append(
        "| clean validation | - | {:.2f} | {:.2f} | {:.2f} | {:.2f} |".format(
            clean["alarm_rate"], *clean["fired_share"].values()
        )
    )
    for r in results["injected"]:
        lines.append(
            "| {} | {} | {:.2f} | {:.2f} | {:.2f} | {:.2f} |".format(
                r["operator"], r["rate"], r["alarm_rate"], *r["fired_share"].values()
            )
        )
    real = results["real_test_period"]
    lines.append(
        "| real test period (no mutation) | - | {:.2f} | {:.2f} | {:.2f} | {:.2f} |".format(
            real["alarm_rate"], *real["fired_share"].values()
        )
    )
    markdown = "\n".join(lines) + "\n"
    (out / "results.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)


if __name__ == "__main__":
    main()
