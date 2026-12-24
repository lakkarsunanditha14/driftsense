"""Experiment E9e (Step 0): how reliable is it to train several seeds and keep one?

Four ways to end up with a detector after training `group_size` seeds, compared on every
possible group of that size:
    random    keep any one seed (the expected result without a selection rule)
    dev       keep the seed with the best worst-case validation F1, DEV word lists
    final     the same rule with the word lists the test also uses (the original E9c rule)
    average   use all seeds: mean of their sigmoid scores, one threshold from clean validation
Reported: test F1 on clean data and in the worst of the 8 cases (clean + 7 operators), the
regret of each pick (best seed's worst case minus the picked seed's), and the rank
correlation between validation and test. Nothing here is tuned; test labels only score.

Scoring is cached per scenario, so the slow part can be split over processes:
    uv run python -m driftsense.evaluate.run_seed_variability --config CFG --score val clean insert
    uv run python -m driftsense.evaluate.run_seed_variability --config CFG
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.special import expit
from scipy.stats import spearmanr

from driftsense.drift.driftbench import mutate, resolve
from driftsense.evaluate.metrics import best_f1_threshold, threshold_metrics
from driftsense.evaluate.run_e2 import load_yaml
from driftsense.evaluate.run_selection import OPERATORS, measured_test_f1, pick_by_worst_case
from driftsense.features.embeddings import TemplateEmbedder
from driftsense.models.driftsense import DriftSense

CASES = ("clean", *OPERATORS)


def average_scores(scores: np.ndarray) -> np.ndarray:
    """Mean of the seeds' probabilities (rows = seeds); bounded, so no seed can dominate."""
    return expit(scores.astype(np.float64)).mean(axis=0)


def regret(test: dict[int, dict[str, float]], group, picked: int) -> float:
    """Worst-case test F1 given up by keeping `picked` instead of the best seed of the group."""
    worst = {s: min(test[s].values()) for s in group}
    return max(worst.values()) - worst[picked]


def score_scenarios(cfg: dict, names: list[str]) -> None:
    cache = Path(cfg["score_cache"])
    cache.mkdir(parents=True, exist_ok=True)
    sessions = pl.read_parquet(cfg["sessions"])
    templates = {
        int(k): v["template"]
        for k, v in json.loads(Path(cfg["templates"]).read_text(encoding="utf-8")).items()
    }
    for name in names:
        split = sessions.filter(pl.col("split") == ("val" if name == "val" else "test"))
        frame, ids, vectors = split, [], None
        if name in OPERATORS:
            mutated, texts, _ = mutate(split, templates, name, cfg["rate"], cfg["mutation_seed"])
            frame = resolve(mutated, texts, templates, keep_unknown_text=True)
            ids = sorted(set(frame["template_ids"].explode().to_list()) & set(texts))
            if ids:
                embedder = TemplateEmbedder(Path(cfg["embedding_cache"]))
                vectors = embedder.embed([texts[i] for i in ids])
        scores = []
        for seed in cfg["seeds"]:
            model = DriftSense.load(cfg["checkpoint"].format(seed=seed))
            if ids:
                model.extend_templates(np.array(ids), vectors)
            scores.append(model.score(frame))
        np.savez(cache / f"{name}.npz", scores=np.stack(scores), labels=split["label"].to_numpy())
        print(f"scored {name}", flush=True)


def summary(rows: list[dict[str, float]]) -> dict[str, float]:
    worst = np.array([min(r.values()) for r in rows])
    return {
        "clean_mean": float(np.mean([r["clean"] for r in rows])),
        "worst_mean": float(worst.mean()),
        "worst_p5": float(np.percentile(worst, 5)),
        "worst_min": float(worst.min()),
        "worst_std": float(worst.std()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E9e: seed variability and seed averaging.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--score", nargs="+", choices=("val", *CASES), help="only score these")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    torch.set_num_threads(args.threads)
    if args.score:
        score_scenarios(cfg, args.score)
        return

    seeds = cfg["seeds"]
    data = {n: np.load(Path(cfg["score_cache"]) / f"{n}.npz") for n in ("val", *CASES)}
    scores = {n: d["scores"] for n, d in data.items()}
    labels = {n: d["labels"] for n, d in data.items()}

    def detector_f1(rows: list[int], combine) -> dict[str, float]:
        threshold = best_f1_threshold(labels["val"], combine(scores["val"][rows]))
        return {
            c: threshold_metrics(labels[c], combine(scores[c][rows]), threshold)["f1"]
            for c in CASES
        }

    test = {s: detector_f1([i], lambda x: x[0]) for i, s in enumerate(seeds)}
    # the cached scores must reproduce the published E9 numbers
    published = {
        s: measured_test_f1(cfg["test_results"], cfg["result_name"], s, cfg["rate"]) for s in seeds
    }
    gap = max(abs(test[s][c] - published[s][c]) for s in seeds for c in CASES)
    if gap > 1e-3:
        raise RuntimeError(f"scores do not reproduce E9 (largest F1 difference {gap:.4f})")

    val = {}
    for vocab, path in cfg["selection"].items():
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        val[vocab] = {int(s): f for s, f in saved[cfg["result_name"]]["validation_f1"].items()}

    groups = list(combinations(seeds, cfg["group_size"]))
    rows = {"random": [test[s] for s in seeds], "average": []}
    regrets = {"random": [regret(test, g, s) for g in groups for s in g]}
    for vocab in val:
        picks = [pick_by_worst_case({s: val[vocab][s] for s in g}) for g in groups]
        rows[vocab] = [test[p] for p in picks]
        regrets[vocab] = [regret(test, g, p) for g, p in zip(groups, picks, strict=True)]
    for g in groups:
        rows["average"].append(detector_f1([seeds.index(s) for s in g], average_scores))
    all_average = detector_f1(list(range(len(seeds))), average_scores)

    worst_test = [min(test[s].values()) for s in seeds]
    report = {
        "reproduces_e9_within": gap,
        "groups": len(groups),
        "strategies": {k: summary(v) for k, v in rows.items()},
        "mean_regret": {k: float(np.mean(v)) for k, v in regrets.items()},
        "spearman_val_test_worst": {},
        "picked_from_all": {},
        "average_of_all": all_average,
        "test_f1": test,
    }
    for vocab, f in val.items():
        rho, p = spearmanr([min(f[s].values()) for s in seeds], worst_test)
        report["spearman_val_test_worst"][vocab] = {"rho": float(rho), "p": float(p)}
        pick = pick_by_worst_case(f)
        report["picked_from_all"][vocab] = {"seed": pick, "regret": regret(test, seeds, pick)}

    names = {
        "random": "one random seed",
        "dev": "pick on validation, dev word lists",
        "final": "pick on validation, test's word lists",
        "average": f"average {cfg['group_size']} seeds",
    }
    lines = [
        "# E9e seed variability (v1.1, HDFS test split, DriftBench at "
        f"{cfg['rate']:.0%}, {len(seeds)} seeds)",
        "",
        f"Every group of {cfg['group_size']} seeds ({len(groups)} groups; they overlap, so this "
        "is a spread, not a confidence interval). Worst case = lowest F1 of clean + 7 operators.",
        "",
        "| Strategy | Clean F1 | Worst case, mean | 5th percentile | Lowest | Mean regret |",
        "|---|---|---|---|---|---|",
    ]
    for key, label in names.items():
        s = report["strategies"][key]
        r = f"{report['mean_regret'][key]:.3f}" if key in regrets else "-"
        lines.append(
            f"| {label} | {s['clean_mean']:.3f} | {s['worst_mean']:.3f} | {s['worst_p5']:.3f} "
            f"| {s['worst_min']:.3f} | {r} |"
        )
    lines += ["", "Validation vs test worst case, Spearman over seeds:", ""]
    for vocab, c in report["spearman_val_test_worst"].items():
        pick = report["picked_from_all"][vocab]
        lines.append(
            f"- {vocab} word lists: rho = {c['rho']:.2f} (p = {c['p']:.2g}); picks seed "
            f"{pick['seed']} of {len(seeds)}, regret {pick['regret']:.3f}"
        )
    lines += [
        "",
        "| Test F1 | " + " | ".join(CASES) + " | worst case |",
        "|---|" + "---|" * (len(CASES) + 1),
    ]
    for label, f in [*((f"seed {s}", test[s]) for s in seeds), ("average of all", all_average)]:
        cells = " | ".join(f"{f[c]:.3f}" for c in CASES)
        lines.append(f"| {label} | {cells} | {min(f.values()):.3f} |")
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
