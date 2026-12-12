"""Experiment E3 (clean data): does the conformal threshold deliver the promised
false-alarm rate on the (later, unseen) test split?

1. Load the tuned DriftSense model (seed 0), or train it once and save it to models/.
2. Fit the conformal calibrator on scores of the calibration split's NORMAL sessions.
3. For each target alpha: threshold -> empirical false-alarm rate on test normals,
   plus recall / precision on the test anomalies.
4. Compare with the usual "best F1 on validation" threshold, which promises nothing.

Run:
    uv run python -m driftsense.evaluate.run_conformal --config configs/e3_conformal.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import yaml

from driftsense.evaluate.conformal import ConformalCalibrator, false_alarm_rate
from driftsense.evaluate.metrics import best_f1_threshold, threshold_metrics
from driftsense.evaluate.run_driftsense import load_embeddings
from driftsense.models.driftsense import DriftSense


def load_or_train(cfg: dict, model_cfg: dict, split: dict) -> DriftSense:
    path = Path(cfg["checkpoint"])
    if path.exists():
        print(f"Loading trained model from {path}")
        return DriftSense.load(path)
    print(f"No checkpoint yet: training DriftSense (seed {cfg['seed']}, ~10 min) ...")
    model = DriftSense(load_embeddings(model_cfg["embeddings"]), **model_cfg["model"])
    model.fit(split["train"], split["val"], seed=cfg["seed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    print(f"Saved {path}")
    return model


def plot(rows: list[dict], path: Path) -> None:
    alphas = [r["alpha"] for r in rows]
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot([0, max(alphas) * 1.1], [0, max(alphas) * 1.1], "--", color="#999999", label="ideal")
    ax.plot(
        alphas,
        [r["test_false_alarm_rate"] for r in rows],
        "o-",
        color="#257de0",
        label="DriftSense + conformal",
    )
    ax.set_xlabel("target false-alarm rate (alpha)")
    ax.set_ylabel("measured false-alarm rate on test")
    ax.set_title("E3: conformal calibration (HDFS, clean)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="E3: conformal thresholds on clean data.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_cfg = yaml.safe_load(Path(cfg["model_config"]).read_text(encoding="utf-8"))
    torch.set_num_threads(model_cfg["threads"])

    sessions = pl.read_parquet(model_cfg["sessions"])
    split = {s: sessions.filter(pl.col("split") == s) for s in ("train", "val", "calib", "test")}
    model = load_or_train(cfg, model_cfg, split)

    calib_normal = split["calib"].filter(pl.col("label") == 0)
    calibrator = ConformalCalibrator().fit(model.score(calib_normal))
    test_scores = model.score(split["test"])
    test_labels = split["test"]["label"].to_numpy()
    test_normal = test_scores[test_labels == 0]

    rows = []
    for alpha in cfg["alphas"]:
        tau = calibrator.threshold(alpha)
        m = threshold_metrics(test_labels, test_scores, tau)
        rows.append(
            {
                "alpha": alpha,
                "threshold": tau,
                "test_false_alarm_rate": false_alarm_rate(test_normal, tau),
                "recall": m["recall"],
                "precision": m["precision"],
                "f1": m["f1"],
            }
        )
    # Sanity check of the method itself: calibrate on a random half of the calibration
    # normals and test on the other half (exchangeable by construction).
    calib_scores = calibrator.scores_
    order = np.random.default_rng(cfg["seed"]).permutation(len(calib_scores))
    half = len(order) // 2
    check = ConformalCalibrator().fit(calib_scores[order[:half]])
    exchangeable = {
        str(a): false_alarm_rate(calib_scores[order[half:]], check.threshold(a))
        for a in cfg["alphas"]
    }
    split_shift = {
        name: {
            "mean_lines": float(split[name].filter(pl.col("label") == 0)["n_lines"].mean()),
            "mean_duration_s": float(split[name].filter(pl.col("label") == 0)["duration_s"].mean()),
        }
        for name in ("calib", "test")
    }

    val_tau = best_f1_threshold(split["val"]["label"].to_numpy(), model.score(split["val"]))
    best_f1 = threshold_metrics(test_labels, test_scores, val_tau)
    reference = {
        "threshold": val_tau,
        "test_false_alarm_rate": false_alarm_rate(test_normal, val_tau),
        "recall": best_f1["recall"],
        "precision": best_f1["precision"],
        "f1": best_f1["f1"],
    }

    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "n_calibration_normal": calibrator.n,
        "n_test_normal": int(len(test_normal)),
        "conformal": rows,
        "best_f1_on_val_threshold": reference,
        "exchangeable_check_false_alarm_rate": exchangeable,
        "normal_sessions_calib_vs_test": split_shift,
    }
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot(rows, out / "calibration_curve.png")

    lines = [
        "# E3 conformal calibration (HDFS, clean test split, DriftSense seed 0)",
        "",
        f"Calibrated on {calibrator.n:,} normal sessions of the calibration split; "
        f"checked on {len(test_normal):,} normal test sessions.",
        "",
        "| Target alpha | Measured false-alarm rate | Gap (pp) | Recall | Precision | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        gap = 100 * (r["test_false_alarm_rate"] - r["alpha"])
        lines.append(
            f"| {r['alpha']:.3f} | {r['test_false_alarm_rate']:.4f} | {gap:+.2f} | "
            f"{r['recall']:.4f} | {r['precision']:.4f} | {r['f1']:.4f} |"
        )
    lines.append(
        f"| best-F1 (val), no promise | {reference['test_false_alarm_rate']:.4f} | - | "
        f"{reference['recall']:.4f} | {reference['precision']:.4f} | {reference['f1']:.4f} |"
    )
    lines += [
        "",
        "Method check (calibrate on a random half of the calibration normals, test on the other "
        "half, i.e. exchangeable data): measured false-alarm rate "
        + ", ".join(f"{float(a):.3f} -> {v:.4f}" for a, v in exchangeable.items())
        + ".",
        "",
        "Normal sessions, calibration vs test period: mean length "
        f"{split_shift['calib']['mean_lines']:.1f} vs {split_shift['test']['mean_lines']:.1f} "
        f"lines, mean duration {split_shift['calib']['mean_duration_s']:.0f} s vs "
        f"{split_shift['test']['mean_duration_s']:.0f} s.",
    ]
    markdown = "\n".join(lines) + "\n"
    (out / "results.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
