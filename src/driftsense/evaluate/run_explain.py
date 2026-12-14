"""Experiment E6: faithfulness of attention and occlusion explanations.

On correctly flagged test anomalies: remove the top-k lines according to each explanation
method, and k random lines as the baseline. A faithful method makes the anomaly score
fall much further than random removal, and switches the alert off more often.

Run:
    uv run python -m driftsense.evaluate.run_explain --config configs/e6_explain.yaml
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

from driftsense.evaluate.metrics import best_f1_threshold
from driftsense.explain.explain import (
    attention,
    explain,
    occlusion,
    remove_lines,
    to_frame,
    top_k,
)
from driftsense.models.driftsense import DriftSense


def main() -> None:
    parser = argparse.ArgumentParser(description="E6: explanation faithfulness.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_cfg = yaml.safe_load(Path(cfg["model_config"]).read_text(encoding="utf-8"))
    torch.set_num_threads(model_cfg["threads"])
    templates = {
        int(k): v["template"]
        for k, v in json.loads(Path(cfg["templates"]).read_text(encoding="utf-8")).items()
    }

    model = DriftSense.load(cfg["checkpoint"])
    sessions = pl.read_parquet(model_cfg["sessions"])
    val = sessions.filter(pl.col("split") == "val")
    threshold = best_f1_threshold(val["label"].to_numpy(), model.score(val))

    test = sessions.filter(
        (pl.col("split") == "test")
        & (pl.col("label") == 1)
        & (pl.col("n_lines") >= cfg["min_lines"])
    )
    test = test.filter(pl.Series(model.score(test) > threshold))  # true positives only
    test = test.sample(n=min(cfg["n_sessions"], test.height), seed=cfg["seed"])
    rows = test.select("template_ids", "gaps_s", "n_lines").to_dicts()
    full = model.score(to_frame(rows))
    print(f"Explaining {len(rows)} correctly flagged anomalies (threshold {threshold:.3f})")

    start = time.perf_counter()
    importance = {"attention": attention(model, rows)}
    seconds = {"attention": time.perf_counter() - start}
    start = time.perf_counter()
    importance["occlusion"] = occlusion(model, rows)
    seconds["occlusion"] = time.perf_counter() - start

    rng = np.random.default_rng(cfg["seed"])
    results = {"n_sessions": len(rows), "threshold": threshold, "seconds": seconds, "by_k": []}
    for k in cfg["ks"]:
        entry = {"k": k}
        for method, imp in importance.items():
            reduced = [remove_lines(r, top_k(i, k)) for r, i in zip(rows, imp, strict=True)]
            after = model.score(to_frame(reduced))
            entry[method] = {
                "mean_score_drop": float(np.mean(full - after)),
                "alert_switched_off": float(np.mean(after <= threshold)),
            }
        drops, flips = [], []
        for _ in range(cfg["random_repeats"]):
            reduced = [
                remove_lines(r, rng.choice(len(r["template_ids"]), k, replace=False)) for r in rows
            ]
            after = model.score(to_frame(reduced))
            drops.append(np.mean(full - after))
            flips.append(np.mean(after <= threshold))
        entry["random"] = {
            "mean_score_drop": float(np.mean(drops)),
            "alert_switched_off": float(np.mean(flips)),
        }
        for method in importance:
            entry[method]["gap_vs_random"] = (
                entry[method]["mean_score_drop"] - entry["random"]["mean_score_drop"]
            )
        results["by_k"].append(entry)
        print(
            f"k={k}: score drop  attention={entry['attention']['mean_score_drop']:.2f}  "
            f"occlusion={entry['occlusion']['mean_score_drop']:.2f}  "
            f"random={entry['random']['mean_score_drop']:.2f}"
        )

    # show the two sessions whose single most important line matters most
    clearest = np.argsort([-float(np.max(i)) for i in importance["occlusion"]])[:2]
    results["examples"] = [
        {
            "lines": [templates.get(int(t), "<unknown message>") for t in rows[i]["template_ids"]],
            "top_lines": explain(model, rows[i], templates, k=3),
        }
        for i in clearest
    ]

    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = [
        f"# E6 explanation faithfulness ({len(rows)} correctly flagged HDFS test anomalies, "
        f">= {cfg['min_lines']} lines)",
        "",
        "Remove the k lines an explanation ranks highest; a faithful explanation lowers the "
        "anomaly score (logit) much more than removing k random lines.",
        "",
        "| k | Method | Mean score drop | Gap vs random | Alerts switched off |",
        "|---|---|---|---|---|",
    ]
    for e in results["by_k"]:
        for method in ("occlusion", "attention", "random"):
            gap = e[method].get("gap_vs_random")
            lines.append(
                f"| {e['k']} | {method} | {e[method]['mean_score_drop']:.2f} | "
                f"{'-' if gap is None else f'{gap:+.2f}'} | {e[method]['alert_switched_off']:.1%} |"
            )
    lines += [
        "",
        f"Cost for {len(rows)} sessions: attention {seconds['attention']:.1f} s, "
        f"occlusion {seconds['occlusion']:.1f} s.",
        "",
        "## Example explanation (occlusion, top 3 lines)",
        "",
    ]
    for line in results["examples"][0]["top_lines"]:
        lines.append(
            f"- line {line['position']}: `{line['template']}` "
            f"(score drops by {line['score_drop_if_removed']:.2f} if removed)"
        )
    markdown = "\n".join(lines) + "\n"
    (out / "results.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)


if __name__ == "__main__":
    main()
