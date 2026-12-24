"""P9.3: collect the saved experiment results into one small file for the dashboard.

Reads results/E1_*, E2, E5, E7, E8 and E9 (the numbers in docs/experiments.md) and writes
frontend/src/data/results.json. Nothing is recomputed: the charts show the saved runs.

    uv run python -m driftsense.serve.dashboard_data
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from driftsense.evaluate.run_e2 import summarize

MODEL_NAMES = {
    "driftsense": "DriftSense v1.0",
    "driftsense_v11": "DriftSense v1.1",
    "lightgbm": "LightGBM",
    "deeplog": "DeepLog",
    "iforest_unsup": "Isolation Forest",
    "iforest_semi": "Isolation Forest (normal-only)",
    "pca_semi": "PCA",
    "pca_unsup": "PCA (all data)",
}


def _load(results: Path, name: str):
    return json.loads((results / name / "results.json").read_text(encoding="utf-8"))


def _mean_std(values: list[float]) -> dict:
    return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}


def e1(results: Path) -> list[dict]:
    summary = {}
    for part in ("E1_baselines", "E1_deeplog", "E1_full"):
        summary.update(_load(results, part)["summary"])
    rows = []
    for key, s in summary.items():
        rows.append(
            {
                "model": key,
                "name": MODEL_NAMES.get(key, key),
                "seeds": s["n_seeds"],
                "f1": {"mean": s["test_mean"]["f1"], "std": s["test_std"]["f1"]},
                "pr_auc": {"mean": s["test_mean"]["pr_auc"], "std": s["test_std"]["pr_auc"]},
                "false_alarm_rate": s["test_mean"]["false_alarm_rate"],
                "f1_ci": s["bootstrap_seed0"]["f1_ci"],
            }
        )
    return sorted(rows, key=lambda r: -r["f1"]["mean"])


def e2(results: Path) -> dict:
    data = _load(results, "E2_driftbench")
    rows = [
        {
            "model": r["model"],
            "operator": r["operator"],
            "rate": r["rate"],
            "seeds": r["n_seeds"],
            "f1": r["f1_mean"],
            "f1_std": r["f1_std"],
            "drop": r["f1_drop_mean"],
            "drop_ci": r["f1_drop_ci95"],
        }
        for r in data["summary"]
    ]
    rows += v11_mean(results)
    return {"rows": rows, "share_lines_changed": data["share_lines_changed"]}


def v11_runs(results: Path) -> list[dict]:
    """Test rows of all ten v1.1 training runs (E9 seeds 0-4, Step 0 seeds 5-9)."""
    rows = []
    for seed in range(10):
        folder = "E9_augment" if seed < 5 else "E9_augment_seeds5to9"
        path = results / folder / f"partial_seed{seed}.json"
        rows += [
            r
            for r in json.loads(path.read_text(encoding="utf-8"))
            if r["model"] == "driftsense_aug"
        ]
    return rows


def v11_mean(results: Path) -> list[dict]:
    """v1.1 as the mean of its ten runs, with the lowest, the highest and the served run.

    The served run (seed 1) is not shown as the result: it was picked with a check that used
    the test's own word lists, so its score is too optimistic (docs/experiments.md, Step 0).
    """
    runs = v11_runs(results)
    served = _load(results, "E9c_selection")["driftsense_aug"]["seed"]
    out = []
    for r in summarize(runs):
        f1 = {
            x["seed"]: x["f1"]
            for x in runs
            if (x["operator"], x["rate"]) == (r["operator"], r["rate"])
        }
        out.append(
            {
                "model": "driftsense_v11",
                "operator": r["operator"],
                "rate": r["rate"],
                "seeds": r["n_seeds"],
                "f1": r["f1_mean"],
                "f1_std": r["f1_std"],
                "drop": r["f1_drop_mean"],
                "drop_ci": r["f1_drop_ci95"],
                "f1_min": min(f1.values()),
                "f1_max": max(f1.values()),
                "f1_served": f1[served],
            }
        )
    return out


def e5(results: Path) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in _load(results, "E5_bgl"):
        groups[(r["model"], r["setting"])].append(r)
    return [
        {
            "model": model,
            "setting": setting,
            "seeds": len(runs),
            "labelled_windows": runs[0]["labelled_windows"],
            "pr_auc": _mean_std([r["pr_auc"] for r in runs]),
            "f1": _mean_std([r["f1"] for r in runs]),
        }
        for (model, setting), runs in groups.items()
    ]


def e7(results: Path) -> dict:
    data = _load(results, "E7_efficiency")
    keep = (
        "engine", "f1", "alerts", "alert_diff", "max_abs_diff", "latency_ms_p50",
        "latency_ms_p95", "sessions_per_s", "peak_extra_ram_mb",
    )  # fmt: skip
    return {
        "engines": [{k: e[k] for k in keep} for e in data["engines"]],
        "size_bytes": data["size_bytes"],
    }


def e8(results: Path) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in _load(results, "E8_ablations"):
        groups[r["variant"]].append(r)
    metrics = ("clean_f1", "synonym@0.2_f1", "merge@0.2_f1", "unseen@0.2_f1")
    out = []
    for variant, runs in groups.items():
        row = {"variant": variant, "seeds": len(runs)}
        for m in metrics:
            values = [r[m] for r in runs if r.get(m) is not None]
            row[m.replace("@0.2_f1", "").replace("_f1", "")] = _mean_std(values) if values else None
        out.append(row)
    return out


def build(results: Path) -> dict:
    return {
        "e1": e1(results),
        "e2": e2(results),
        "e5": e5(results),
        "e7": e7(results),
        "e8": e8(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export results for the dashboard.")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("frontend/src/data/results.json"))
    args = parser.parse_args()
    data = build(args.results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
