"""Experiment E2 (headline, contribution C1): degradation under DriftBench drift.

For every model and training seed:
    train on clean train data -> alert threshold from clean validation (best F1)
    -> score the test split clean, and under each DriftBench operator and rate.
The mutations are identical for every model. Each model sees them the way it would in
production: ID-based models (PCA, Isolation Forest, LightGBM, DeepLog) get UNKNOWN for
text the trained parser cannot match; DriftSense embeds the new text with MiniLM.

Results are saved per seed (partial_seed*.json), so an interrupted run resumes where it
stopped. Re-running with all seeds done only rebuilds the summary, table and figure.

Run:
    uv run python -m driftsense.evaluate.run_e2 --config configs/e2_driftbench.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import yaml
from scipy import stats

from driftsense.drift.driftbench import mutate, resolve
from driftsense.evaluate.metrics import best_f1_threshold, evaluate
from driftsense.features.counts import CountVectorizer, session_stats
from driftsense.features.embeddings import TemplateEmbedder
from driftsense.models.baselines import MODELS, SplitData
from driftsense.models.deeplog import DeepLog
from driftsense.models.driftsense import DriftSense

MODEL_ORDER = ("pca_semi", "iforest_unsup", "lightgbm", "deeplog", "driftsense", "driftsense_aug")
COLORS = {
    "pca_semi": "#9aa5b1",
    "iforest_unsup": "#c9a227",
    "lightgbm": "#2e9e5b",
    "deeplog": "#f47230",
    "driftsense": "#257de0",
    "driftsense_aug": "#6b4fbb",  # v1.1: trained with benign extra lines (E9)
}


def load_yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_scenarios(test, templates, embedder, cfg) -> dict:
    """(operator, rate) -> the test split as ID-based models and as DriftSense see it."""
    scenarios = {("clean", 0.0): {"ids": test, "text": test, "new_ids": [], "vectors": None}}
    for op in cfg["operators"]:
        for rate in cfg["rates"]:
            mutated, new_texts, report = mutate(test, templates, op, rate, cfg["mutation_seed"])
            text = resolve(mutated, new_texts, templates, keep_unknown_text=True)
            new_ids = sorted(set(text["template_ids"].explode().to_list()) & set(new_texts))
            scenarios[(op, rate)] = {
                "ids": resolve(mutated, new_texts, templates, keep_unknown_text=False),
                "text": text,
                "new_ids": new_ids,
                "vectors": embedder.embed([new_texts[i] for i in new_ids]) if new_ids else None,
                "share_lines_changed": report["share_lines_with_new_text"],
            }
    return scenarios


def split_data(vectorizer: CountVectorizer, frame: pl.DataFrame) -> SplitData:
    return SplitData(
        counts=vectorizer.counts(frame),
        tfidf=vectorizer.tfidf(frame),
        stats=session_stats(frame),
        labels=frame["label"].to_numpy().astype(np.int8),
    )


def run_seed(seed, cfg, split, scenarios) -> list[dict]:
    base_cfg = load_yaml(cfg["baselines_config"])
    ds_cfg = load_yaml(cfg["driftsense_config"])
    labels = split["test"]["label"].to_numpy()
    rows = []

    def record(model_name, score_fn, threshold):
        for (op, rate), sc in scenarios.items():
            e = evaluate(labels, score_fn(sc), threshold)
            rows.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "operator": op,
                    "rate": rate,
                    **{k: e[k] for k in ("f1", "pr_auc", "precision", "recall")},
                }
            )
        clean = next(r for r in rows if r["model"] == model_name and r["operator"] == "clean")
        print(f"  seed {seed} {model_name:14s} clean F1={clean['f1']:.4f}")

    # classic baselines: counts / TF-IDF / stats, vocabulary from clean train only
    vectorizer = CountVectorizer().fit(split["train"])
    train_d, val_d = split_data(vectorizer, split["train"]), split_data(vectorizer, split["val"])
    for name in cfg["baselines"]:
        params = dict(base_cfg["models"][name])
        model_cls = MODELS[params.pop("type")]
        if model_cls.deterministic and seed != cfg["seeds"][0]:
            continue  # PCA gives identical results for every seed
        model = model_cls(**params).fit(train_d, val_d, seed=seed)
        threshold = best_f1_threshold(val_d.labels, model.score(val_d))
        record(name, lambda sc, m=model: m.score(split_data(vectorizer, sc["ids"])), threshold)

    if cfg.get("deeplog", True):  # E9 compares DriftSense variants only
        deeplog = DeepLog(**load_yaml(cfg["deeplog_config"])["model"])
        deeplog.fit(split["train"], split["val"], seed=seed)
        val_scores = deeplog.score(split["val"])
        threshold = best_f1_threshold(split["val"]["label"].to_numpy(), val_scores)
        record("deeplog", lambda sc: deeplog.score(sc["ids"]), threshold)

    path = Path(cfg["checkpoint_pattern"].format(seed=seed))
    if not path.exists():
        print(f"  training DriftSense seed {seed} (~10 min) ...")
        ids = np.load(ds_cfg["embeddings"])
        model = DriftSense((ids["ids"], ids["vectors"]), **ds_cfg["model"], log=None)
        model.fit(split["train"], split["val"], seed=seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save(path)
    threshold_model = DriftSense.load(path)
    threshold = best_f1_threshold(
        split["val"]["label"].to_numpy(), threshold_model.score(split["val"])
    )

    def driftsense_scores(sc):
        model = DriftSense.load(path)  # fresh lookup table for every scenario
        if sc["new_ids"]:
            model.extend_templates(np.array(sc["new_ids"]), sc["vectors"])
        return model.score(sc["text"])

    record(cfg.get("driftsense_name", "driftsense"), driftsense_scores, threshold)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    df = pl.DataFrame(rows)
    clean = df.filter(pl.col("operator") == "clean").select(
        "model", "seed", pl.col("f1").alias("clean_f1")
    )
    df = df.join(clean, on=["model", "seed"]).with_columns(
        (pl.col("clean_f1") - pl.col("f1")).alias("f1_drop")
    )
    out = []
    for (model, op, rate), g in df.group_by("model", "operator", "rate", maintain_order=True):
        n = g.height
        drop = g["f1_drop"].to_numpy()
        half = stats.t.ppf(0.975, n - 1) * drop.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
        out.append(
            {
                "model": model,
                "operator": op,
                "rate": rate,
                "n_seeds": n,
                "f1_mean": float(g["f1"].mean()),
                "f1_std": float(g["f1"].std()) if n > 1 else 0.0,
                "pr_auc_mean": float(g["pr_auc"].mean()),
                "f1_drop_mean": float(drop.mean()),
                "f1_drop_ci95": [float(drop.mean() - half), float(drop.mean() + half)],
            }
        )
    return out


def plot(summary: list[dict], operators, rates, path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharey=True)
    xs = [0.0, *rates]
    for ax, op in zip(axes.flat, operators, strict=False):
        for model in MODEL_ORDER:
            pts = {
                (s["rate"] if s["operator"] == op else 0.0): s["f1_mean"]
                for s in summary
                if s["model"] == model and s["operator"] in (op, "clean")
            }
            if pts:
                ax.plot(
                    xs,
                    [pts.get(x, np.nan) for x in xs],
                    "o-",
                    color=COLORS[model],
                    label=model,
                    lw=2.4 if model == "driftsense" else 1.4,
                )
        ax.set_title(op)
        ax.set_xlabel("share of log lines changed")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("test F1")
    axes[1, 0].set_ylabel("test F1")
    axes.flat[-1].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", fontsize=12)
    fig.suptitle("E2: F1 under DriftBench drift (HDFS test split, mean over seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def to_markdown(summary: list[dict], rate: float) -> str:
    by = {(s["model"], s["operator"], s["rate"]): s for s in summary}
    ops = sorted(
        {s["operator"] for s in summary if s["operator"] != "clean"},
        key=lambda o: ["insert", "delete", "synonym", "split", "merge", "unseen", "order"].index(o),
    )
    models = [m for m in MODEL_ORDER if (m, "clean", 0.0) in by]
    lines = [
        f"# E2 DriftBench degradation (HDFS test split, rate = {rate:.0%} of log lines)",
        "",
        "F1 at the clean-validation threshold, mean over seeds. In brackets: change vs clean F1 "
        "with its 95% CI over seeds (closer to 0 = more robust).",
        "",
        "| Model | Clean | " + " | ".join(ops) + " |",
        "|---|---|" + "---|" * len(ops),
    ]
    for m in models:
        cells = [f"{by[(m, 'clean', 0.0)]['f1_mean']:.3f}"]
        for op in ops:
            s = by.get((m, op, rate))
            if s is None:
                cells.append("-")
                continue
            lo, hi = s["f1_drop_ci95"]  # change = -drop, so the CI flips too
            change, c_lo, c_hi = -s["f1_drop_mean"] + 0.0, -hi + 0.0, -lo + 0.0
            cells.append(f"{s['f1_mean']:.3f} ({change:+.3f} [{c_lo:+.3f}, {c_hi:+.3f}])")
        lines.append(f"| {m} (n={by[(m, 'clean', 0.0)]['n_seeds']}) | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="E2: DriftBench degradation curves.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="use only N sessions per split (smoke test)")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    ds_cfg = load_yaml(cfg["driftsense_config"])
    torch.set_num_threads(ds_cfg["threads"])
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)

    sessions = pl.read_parquet(ds_cfg["sessions"])
    split = {s: sessions.filter(pl.col("split") == s) for s in ("train", "val", "test")}
    if args.limit:
        split = {s: df.sample(n=min(args.limit, df.height), seed=0) for s, df in split.items()}
    templates = {
        int(k): v["template"]
        for k, v in json.loads(Path(cfg["templates"]).read_text(encoding="utf-8")).items()
    }
    start = time.perf_counter()
    scenarios = build_scenarios(
        split["test"], templates, TemplateEmbedder(Path(cfg["embedding_cache"])), cfg
    )
    print(f"Built {len(scenarios)} test scenarios in {time.perf_counter() - start:.0f}s")

    all_rows = []
    for seed in cfg["seeds"]:
        partial = out / f"partial_seed{seed}.json"
        if partial.exists() and not args.limit:
            print(f"seed {seed}: already done, loading {partial}")
            all_rows += json.loads(partial.read_text(encoding="utf-8"))
            continue
        start = time.perf_counter()
        rows = run_seed(seed, cfg, split, scenarios)
        print(f"seed {seed}: done in {time.perf_counter() - start:.0f}s")
        if not args.limit:
            partial.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        all_rows += rows

    summary = summarize(all_rows)
    share = {f"{op}@{r}": sc.get("share_lines_changed", 0.0) for (op, r), sc in scenarios.items()}
    (out / "results.json").write_text(
        json.dumps({"summary": summary, "share_lines_changed": share}, indent=2), encoding="utf-8"
    )
    markdown = to_markdown(summary, 0.2) + "\n" + to_markdown(summary, 0.3)
    (out / "results.md").write_text(markdown, encoding="utf-8")
    plot(summary, cfg["operators"], cfg["rates"], out / "fig_degradation.png")
    print("\n" + markdown)


if __name__ == "__main__":
    main()
