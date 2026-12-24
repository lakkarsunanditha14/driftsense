"""Experiment E9c (v1.1): drift-aware model selection on validation data.

E9 showed that benign-line augmentation fixes the `unseen` and `merge` weaknesses on
average, but that some training seeds become fragile to rewording. Those seeds can be
spotted WITHOUT test data: apply DriftBench to the validation split (a different mutation
seed and, with `vocab: dev`, different word lists from the test) and look at each candidate's
worst result. Every config must name its word lists. The served model comes from
configs/e9c_selection_dev.yaml; the first E9c run used the test's lists (`final`), which leaks.

For every candidate checkpoint:
    validation, shuffled once, split in half
    threshold = best F1 on half A (clean)
    F1 on half B: clean and under each DriftBench operator at `rate`
    worst case = the lowest of those F1 values
The rule keeps, per model family, the candidate with the highest worst case (ties: the
higher mean). It never looks at test data. The test results of the chosen checkpoints are
then read from the E2 / E9 result files that already exist, next to the 5-seed means.

Run:
    uv run python -m driftsense.evaluate.run_selection --config configs/e9c_selection_dev.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from driftsense.drift.driftbench import mutate, resolve
from driftsense.evaluate.metrics import best_f1_threshold, evaluate
from driftsense.evaluate.run_e2 import load_yaml
from driftsense.features.embeddings import TemplateEmbedder
from driftsense.models.driftsense import DriftSense

OPERATORS = ("insert", "delete", "synonym", "split", "merge", "unseen", "order")


def pick_by_worst_case(scores: dict[int, dict[str, float]]) -> int:
    """The candidate (seed) whose lowest F1 is highest; ties go to the higher mean F1."""
    return max(
        scores,
        key=lambda seed: (min(scores[seed].values()), float(np.mean(list(scores[seed].values())))),
    )


def validation_scenarios(val_eval, templates, embedder, operators, rate, mutation_seed, vocab):
    scenarios = {"clean": (val_eval, [], None)}
    for op in operators:
        mutated, new_texts, _ = mutate(
            val_eval, templates, op, rate, seed=mutation_seed, vocab=vocab
        )
        text = resolve(mutated, new_texts, templates, keep_unknown_text=True)
        ids = sorted(set(text["template_ids"].explode().to_list()) & set(new_texts))
        vectors = embedder.embed([new_texts[i] for i in ids]) if ids else None
        scenarios[op] = (text, ids, vectors)
    return scenarios


def validation_f1(path, val_thr, val_eval, scenarios) -> dict[str, float]:
    threshold = best_f1_threshold(val_thr["label"].to_numpy(), DriftSense.load(path).score(val_thr))
    labels = val_eval["label"].to_numpy()
    out = {}
    for op, (frame, ids, vectors) in scenarios.items():
        model = DriftSense.load(path)  # fresh lookup table for every scenario
        if ids:
            model.extend_templates(np.array(ids), vectors)
        out[op] = float(evaluate(labels, model.score(frame), threshold)["f1"])
    return out


def measured_test_f1(result_dirs, model: str, seed: int, rate: float) -> dict[str, float]:
    """The already-measured test F1 of one checkpoint (E2 / E9 / E9d partial results).

    `result_dirs` is one folder or a list of folders; the first one that holds the seed wins.
    """
    dirs = [Path(d) for d in ([result_dirs] if isinstance(result_dirs, str) else result_dirs)]
    folder = next(d for d in dirs if (d / f"partial_seed{seed}.json").exists())
    rows = json.loads((folder / f"partial_seed{seed}.json").read_text(encoding="utf-8"))
    return {
        r["operator"]: r["f1"] for r in rows if r["model"] == model and r["rate"] in (0.0, rate)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E9c: drift-aware model selection.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="use only N validation sessions (smoke test)")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    torch.set_num_threads(cfg["threads"])
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)

    sessions = pl.read_parquet(cfg["sessions"])
    val = sessions.filter(pl.col("split") == "val")
    if args.limit:
        val = val.head(args.limit)
    val = val.sample(fraction=1.0, seed=cfg["shuffle_seed"], shuffle=True)
    val_thr, val_eval = val.head(val.height // 2), val.tail(val.height - val.height // 2)
    templates = {
        int(k): v["template"]
        for k, v in json.loads(Path(cfg["templates"]).read_text(encoding="utf-8")).items()
    }
    embedder = TemplateEmbedder(Path(cfg["embedding_cache"]))
    scenarios = validation_scenarios(
        val_eval,
        templates,
        embedder,
        OPERATORS,
        cfg["rate"],
        cfg["mutation_seed"],
        cfg["vocab"],
    )

    report = {
        "rule": "max over seeds of min F1 (clean + 7 operators) on validation",
        "vocab": cfg["vocab"],
    }
    lines = [
        "# E9c drift-aware model selection (validation only)",
        "",
        f"Validation split in half (shuffle seed {cfg['shuffle_seed']}): threshold on half A, "
        f"F1 on half B, clean and under DriftBench at {cfg['rate']:.0%} (mutation seed "
        f"{cfg['mutation_seed']}; the test uses seed 0; word lists: "
        f"{cfg['vocab']!r}, the test uses 'final'). Rule: keep the seed with the "
        "highest worst-case F1.",
        "",
    ]
    for family, spec in cfg["candidates"].items():
        start = time.perf_counter()
        scores = {
            seed: validation_f1(spec["checkpoint"].format(seed=seed), val_thr, val_eval, scenarios)
            for seed in cfg["seeds"]
        }
        chosen = pick_by_worst_case(scores)
        print(
            f"{family}: validation done in {time.perf_counter() - start:.0f}s, chosen seed {chosen}"
        )
        cols = ["clean", *OPERATORS]
        lines += [
            f"## {family}: validation F1",
            "",
            "| Seed | " + " | ".join(cols) + " | worst case |",
            "|---|" + "---|" * (len(cols) + 1),
        ]
        for seed, s in scores.items():
            mark = " (chosen)" if seed == chosen else ""
            lines.append(
                f"| {seed}{mark} | "
                + " | ".join(f"{s[c]:.3f}" for c in cols)
                + f" | {min(s.values()):.3f} |"
            )
        entry = {
            "checkpoint": spec["checkpoint"].format(seed=chosen),
            "seed": chosen,
            "validation_f1": scores,
        }
        if not args.limit:  # test numbers were measured once, in E2 / E9
            per_seed = {
                seed: measured_test_f1(spec["test_results"], spec["name"], seed, cfg["rate"])
                for seed in cfg["seeds"]
            }
            mean = {c: float(np.mean([per_seed[s][c] for s in per_seed])) for c in cols}
            entry["test_f1_chosen"] = per_seed[chosen]
            entry["test_f1_mean_all_seeds"] = mean
            lines += [
                "",
                f"Test F1 at {cfg['rate']:.0%} (from {spec['test_results']}):",
                "",
                "| | " + " | ".join(cols) + " | worst case |",
                "|---|" + "---|" * (len(cols) + 1),
                f"| chosen seed {chosen} | "
                + " | ".join(f"{per_seed[chosen][c]:.3f}" for c in cols)
                + f" | {min(per_seed[chosen].values()):.3f} |",
                "| mean of all seeds | "
                + " | ".join(f"{mean[c]:.3f}" for c in cols)
                + f" | {min(mean.values()):.3f} |",
            ]
        lines.append("")
        report[family] = entry

    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
