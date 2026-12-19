"""Experiment E8: which part of DriftSense causes its accuracy and drift robustness?

Each variant switches off ONE part (or changes the loss / the split) and is trained with
the tuned settings over several seeds. Every variant is scored on the clean chronological
test split and under DriftBench drift; `random_split` instead shuffles sessions into
train/val/test at random, which leaks future patterns into training and shows how much
a random split overstates results.

Finished (variant, seed) pairs are stored in partial_*.json, so the run can be resumed.

Run:
    uv run python -m driftsense.evaluate.run_ablations --config configs/e8_ablations.yaml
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

from driftsense.drift.driftbench import mutate, resolve
from driftsense.evaluate.metrics import best_f1_threshold, evaluate
from driftsense.features.embeddings import TemplateEmbedder
from driftsense.models.driftsense import DriftSense

SPLIT_SHARES = (("train", 0.6), ("val", 0.1), ("calib", 0.1), ("test", 0.2))


def load_yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def random_split(sessions: pl.DataFrame, seed: int = 0) -> pl.DataFrame:
    """Same split sizes as the chronological split, but sessions assigned at random."""
    order = np.random.default_rng(seed).permutation(sessions.height)
    labels = np.empty(sessions.height, dtype=object)
    start = 0
    for name, share in SPLIT_SHARES:
        end = sessions.height if name == "test" else start + int(round(share * sessions.height))
        labels[order[start:end]] = name
        start = end
    return sessions.with_columns(pl.Series("split", labels.tolist(), dtype=pl.String))


def get_model(variant, overrides, seed, cfg, ds_cfg, split) -> DriftSense:
    path = _checkpoint(variant, seed, cfg)
    if path.exists():
        return DriftSense.load(path)
    print(f"  training {variant} seed {seed} (~10 min) ...")
    emb = np.load(ds_cfg["embeddings"])
    model = DriftSense((emb["ids"], emb["vectors"]), **{**ds_cfg["model"], **overrides}, log=None)
    model.fit(split["train"], split["val"], seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return model


def drift_views(test, templates, embedder, cfg) -> dict:
    views = {}
    for sc in cfg["drift_scenarios"]:
        mutated, new_texts, _ = mutate(
            test, templates, sc["operator"], sc["rate"], cfg["mutation_seed"]
        )
        text = resolve(mutated, new_texts, templates, keep_unknown_text=True)
        new_ids = sorted(set(text["template_ids"].explode().to_list()) & set(new_texts))
        vectors = embedder.embed([new_texts[i] for i in new_ids]) if new_ids else None
        views[f"{sc['operator']}@{sc['rate']}"] = (text, new_ids, vectors)
    return views


def run_variant(variant, overrides, seed, cfg, ds_cfg, splits, views) -> dict:
    split = splits["random"] if variant == "random_split" else splits["chrono"]
    start = time.perf_counter()
    model = get_model(variant, overrides, seed, cfg, ds_cfg, split)
    seconds = time.perf_counter() - start
    threshold = best_f1_threshold(split["val"]["label"].to_numpy(), model.score(split["val"]))
    labels = split["test"]["label"].to_numpy()
    clean = evaluate(labels, model.score(split["test"]), threshold)
    row = {
        "variant": variant,
        "seed": seed,
        "clean_f1": clean["f1"],
        "clean_pr_auc": clean["pr_auc"],
        "seconds": round(seconds, 1),
    }
    if variant != "random_split":  # drift is defined on the chronological test split
        for name, (text, new_ids, vectors) in views.items():
            fresh = DriftSense.load(_checkpoint(variant, seed, cfg))
            if new_ids:
                fresh.extend_templates(np.array(new_ids), vectors)
            row[f"{name}_f1"] = evaluate(labels, fresh.score(text), threshold)["f1"]
    return row


def _checkpoint(variant, seed, cfg) -> Path:
    if variant == "full":
        return Path(cfg["full_checkpoint_pattern"].format(seed=seed))
    return Path(cfg["checkpoint_pattern"].format(variant=variant, seed=seed))


def to_markdown(rows: list[dict], variants, scenarios) -> str:
    df = pl.DataFrame(rows)
    cols = ["clean_f1", "clean_pr_auc", *[f"{s}_f1" for s in scenarios]]
    lines = [
        "# E8 ablations (DriftSense, HDFS; mean +/- std over seeds)",
        "",
        "Each row switches off one part of the full model. Drift columns: test F1 under "
        "DriftBench at 20% of log lines (chronological split only).",
        "",
        "| Variant | Seeds | Clean F1 | Clean PR-AUC | " + " | ".join(scenarios) + " |",
        "|---|---|---|---|" + "---|" * len(scenarios),
    ]
    for v in variants:
        g = df.filter(pl.col("variant") == v)
        if g.height == 0:
            continue
        cells = []
        for c in cols:
            if c not in g.columns or g[c].null_count() == g.height:
                cells.append("-")
            else:
                std = g[c].std() if g.height > 1 else 0.0
                cells.append(f"{g[c].mean():.3f} +/- {std:.3f}")
        lines.append(f"| {v} | {g.height} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="E8: ablations.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="use only N sessions per split (smoke test)")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    ds_cfg = load_yaml(cfg["driftsense_config"])
    torch.set_num_threads(ds_cfg["threads"])
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)

    sessions = pl.read_parquet(ds_cfg["sessions"])
    splits = {}
    for kind, frame in (("chrono", sessions), ("random", random_split(sessions))):
        parts = {s: frame.filter(pl.col("split") == s) for s in ("train", "val", "test")}
        if args.limit:
            parts = {s: df.sample(n=min(args.limit, df.height), seed=0) for s, df in parts.items()}
        splits[kind] = parts
    templates = {
        int(k): v["template"]
        for k, v in json.loads(Path(cfg["templates"]).read_text(encoding="utf-8")).items()
    }
    views = drift_views(
        splits["chrono"]["test"], templates, TemplateEmbedder(Path(cfg["embedding_cache"])), cfg
    )
    scenarios = list(views)

    rows = []
    for variant, overrides in cfg["variants"].items():
        for seed in cfg["seeds"]:
            partial = out / f"partial_{variant}_seed{seed}.json"
            if partial.exists() and not args.limit:
                rows.append(json.loads(partial.read_text(encoding="utf-8")))
                continue
            row = run_variant(variant, overrides or {}, seed, cfg, ds_cfg, splits, views)
            if not args.limit:
                partial.write_text(json.dumps(row, indent=1), encoding="utf-8")
            rows.append(row)
            drift = "  ".join(f"{s}={row[f'{s}_f1']:.3f}" for s in scenarios if f"{s}_f1" in row)
            print(f"{variant:13s} seed={seed}  clean F1={row['clean_f1']:.4f}  {drift}")

    markdown = to_markdown(rows, list(cfg["variants"]), scenarios)
    (out / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out / "results.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)


if __name__ == "__main__":
    main()
