"""Experiments E1 on BGL (second system) and E5 (cross-system transfer HDFS -> BGL).

Part 1, in-distribution: every model is trained on BGL's own chronological train split
(60 s windows) with all labels, exactly as on HDFS, and scored on the BGL test split.

Part 2, transfer with few labels: only 1% or 5% of BGL train windows are labelled.
    transfer_zero_shot   HDFS-trained DriftSense, BGL templates added to its lookup
                         table (MiniLM vectors), no BGL training at all
    transfer_head        same, then only the final head is fine-tuned on the few labels
    scratch_driftsense   DriftSense trained from scratch on the few labels
    scratch_lightgbm     LightGBM trained on the few labels
ID-based models cannot transfer: BGL's templates share no IDs with HDFS.
Every threshold is the best F1 on BGL validation; PR-AUC needs no threshold.

Results are saved per seed (partial_seed*.json), so a stopped run resumes.

Run:
    uv run python -m driftsense.evaluate.run_e5 --config configs/e5_bgl.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from driftsense.drift.adapt import finetune_head
from driftsense.evaluate.metrics import best_f1_threshold, evaluate
from driftsense.evaluate.run_e2 import load_yaml, split_data
from driftsense.features.counts import CountVectorizer
from driftsense.models.baselines import MODELS
from driftsense.models.deeplog import DeepLog
from driftsense.models.driftsense import DriftSense


def few_shot_sample(train: pl.DataFrame, fraction: float, seed: int) -> pl.DataFrame:
    """Stratified sample: the same share of normal and anomalous windows gets labels."""
    parts = []
    for label, group in train.group_by("label"):
        n = max(1, round(fraction * group.height))
        parts.append(group.sample(n=n, seed=seed + 1000 * int(label[0])))
    return pl.concat(parts).sort("start")


def offset_ids(sessions: pl.DataFrame, offset: int) -> pl.DataFrame:
    """BGL template ids -> ids that cannot collide with HDFS ids (-1 stays UNKNOWN)."""
    ids = pl.col("template_ids").list.eval(
        pl.when(pl.element() >= 0).then(pl.element() + offset).otherwise(pl.element())
    )
    return sessions.with_columns(ids.alias("template_ids"))


def scored(model_name, setting, seed, labels_used, val, test, score_fn, extra=None) -> dict:
    threshold = best_f1_threshold(val["label"].to_numpy(), score_fn(val))
    e = evaluate(test["label"].to_numpy(), score_fn(test), threshold)
    row = {
        "model": model_name,
        "setting": setting,
        "seed": seed,
        "labelled_windows": labels_used,
        **{k: e[k] for k in ("pr_auc", "f1", "precision", "recall")},
        **(extra or {}),
    }
    print(f"  seed {seed} {setting:9s} {model_name:20s} PR-AUC={e['pr_auc']:.3f} F1={e['f1']:.3f}")
    return row


def train_driftsense(cfg, ds_cfg, train, val, seed, path=None, epochs=None) -> DriftSense:
    if path is not None and path.exists():
        return DriftSense.load(path)
    emb = np.load(cfg["embeddings"])
    params = dict(ds_cfg["model"])
    if epochs is not None:
        params["epochs"] = epochs
    model = DriftSense((emb["ids"], emb["vectors"]), **params, log=None)
    model.fit(train, val, seed=seed)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save(path)
    return model


def run_seed(seed, cfg, split) -> list[dict]:
    ds_cfg = load_yaml(cfg["driftsense_config"])
    base_cfg = load_yaml(cfg["baselines_config"])
    train, val, test = split["train"], split["val"], split["test"]
    rows = []

    # ---- Part 1: in-distribution, all labels -------------------------------------------
    vec = CountVectorizer().fit(train)
    train_d, val_d = split_data(vec, train), split_data(vec, val)
    for name in cfg["baselines"]:
        params = dict(base_cfg["models"][name])
        model_cls = MODELS[params.pop("type")]
        if model_cls.deterministic and seed != cfg["seeds"][0]:
            continue
        model = model_cls(**params).fit(train_d, val_d, seed=seed)
        rows.append(
            scored(
                name,
                "full",
                seed,
                train.height,
                val,
                test,
                lambda f, m=model: m.score(split_data(vec, f)),
            )
        )

    deeplog = DeepLog(**load_yaml(cfg["deeplog_config"])["model"]).fit(train, val, seed=seed)
    rows.append(scored("deeplog", "full", seed, train.height, val, test, deeplog.score))

    start = time.perf_counter()
    path = Path(cfg["bgl_checkpoint_pattern"].format(seed=seed))
    ds = train_driftsense(cfg, ds_cfg, train, val, seed, path)
    rows.append(
        scored(
            "driftsense",
            "full",
            seed,
            train.height,
            val,
            test,
            ds.score,
            {"seconds": round(time.perf_counter() - start, 1)},
        )
    )

    # ---- Part 2: transfer HDFS -> BGL with few labels ----------------------------------
    off = cfg["template_id_offset"]
    emb = np.load(cfg["embeddings"])
    hdfs = DriftSense.load(cfg["hdfs_checkpoint_pattern"].format(seed=seed))
    hdfs.extend_templates(emb["ids"] + off, emb["vectors"])
    val_o, test_o = offset_ids(val, off), offset_ids(test, off)
    rows.append(scored("transfer_zero_shot", "0%", seed, 0, val_o, test_o, hdfs.score))

    for fraction in cfg["label_fractions"]:
        setting = f"{fraction:.0%}"
        few = few_shot_sample(train, fraction, seed)
        n_lab = few.height
        adapted = finetune_head(
            hdfs, offset_ids(few, off), seed=seed, epochs=cfg["head_epochs"], lr=cfg["head_lr"]
        )
        rows.append(scored("transfer_head", setting, seed, n_lab, val_o, test_o, adapted.score))

        scratch = train_driftsense(cfg, ds_cfg, few, val, seed)
        rows.append(scored("scratch_driftsense", setting, seed, n_lab, val, test, scratch.score))

        few_vec = CountVectorizer().fit(few)
        params = dict(base_cfg["models"]["lightgbm"])
        lgbm = MODELS[params.pop("type")](**params).fit(
            split_data(few_vec, few), split_data(few_vec, val), seed=seed
        )
        rows.append(
            scored(
                "scratch_lightgbm",
                setting,
                seed,
                n_lab,
                val,
                test,
                lambda f, m=lgbm, v=few_vec: m.score(split_data(v, f)),
            )
        )
    return rows


def to_markdown(rows: list[dict]) -> str:
    df = pl.DataFrame(rows)
    agg = df.group_by("setting", "model", maintain_order=True).agg(
        pl.len().alias("n"),
        pl.col("labelled_windows").mean(),
        pl.col("pr_auc").mean().alias("pr"),
        pl.col("pr_auc").std().fill_null(0).alias("pr_sd"),
        pl.col("f1").mean().alias("f1"),
        pl.col("f1").std().fill_null(0).alias("f1_sd"),
    )
    out = [
        "# E1 on BGL and E5 transfer HDFS -> BGL (BGL test split, 60 s windows)",
        "",
        "Mean +/- std over seeds. Thresholds: best F1 on BGL validation.",
        "",
        "| Labels | Model | Labelled windows | Seeds | PR-AUC | F1 |",
        "|---|---|---|---|---|---|",
    ]
    order = {"full": 0, "0%": 1, "1%": 2, "5%": 3}
    for r in sorted(agg.iter_rows(named=True), key=lambda r: order.get(r["setting"], 9)):
        label = "100%" if r["setting"] == "full" else r["setting"]
        out.append(
            f"| {label} | {r['model']} | {r['labelled_windows']:,.0f} | {r['n']} | "
            f"{r['pr']:.3f} +/- {r['pr_sd']:.3f} | {r['f1']:.3f} +/- {r['f1_sd']:.3f} |"
        )
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="E1 on BGL + E5 transfer.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="use only N windows per split (smoke test)")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    torch.set_num_threads(load_yaml(cfg["driftsense_config"])["threads"])
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)

    sessions = pl.read_parquet(cfg["sessions"])
    split = {s: sessions.filter(pl.col("split") == s) for s in ("train", "val", "test")}
    if args.limit:
        split = {s: df.sample(n=min(args.limit, df.height), seed=0) for s, df in split.items()}

    rows = []
    for seed in cfg["seeds"]:
        partial = out / f"partial_seed{seed}.json"
        if partial.exists() and not args.limit:
            print(f"seed {seed}: already done, loading {partial}")
            rows += json.loads(partial.read_text(encoding="utf-8"))
            continue
        start = time.perf_counter()
        seed_rows = run_seed(seed, cfg, split)
        print(f"seed {seed}: done in {time.perf_counter() - start:.0f}s")
        if not args.limit:
            partial.write_text(json.dumps(seed_rows, indent=1), encoding="utf-8")
        rows += seed_rows

    markdown = to_markdown(rows)
    (out / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out / "results.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)


if __name__ == "__main__":
    main()
