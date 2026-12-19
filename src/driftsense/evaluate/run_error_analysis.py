"""P7.3 error analysis: where and why do the models fail?

1. DriftSense on clean test data: which sessions it misses / falsely flags.
2. DriftSense under `unseen`: false-alarm rate per inserted message, and its nearest
   known template (is the failure about new MEANING or about an extra LINE?).
3. Insertion test: insert ONE known, normal line into normal sessions. If false alarms
   jump, the model reacts to structure (an extra line), not to novelty.
4. DriftSense under `merge`: which replacements cause new false alarms.
5. LightGBM: does it use the "unknown template" column at all? (why it shrugs off
   `unseen` but collapses under rewording)
6. DeepLog: recall by session length (why it misses truncated sessions).

Run (about 3 minutes):
    uv run python -m driftsense.evaluate.run_error_analysis --config configs/p7_error_analysis.yaml
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from driftsense.drift.driftbench import UNSEEN_ID_BASE, UNSEEN_MESSAGES, mutate, resolve
from driftsense.evaluate.metrics import best_f1_threshold
from driftsense.features.counts import CountVectorizer, session_stats
from driftsense.features.embeddings import TemplateEmbedder
from driftsense.models.baselines import MODELS, SplitData
from driftsense.models.deeplog import DeepLog
from driftsense.models.driftsense import DriftSense


def load_yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def describe(seq: list[int], templates: dict[int, str]) -> str:
    return " -> ".join(templates.get(int(t), "<unknown>")[:28] for t in seq)


def insert_line(sessions: pl.DataFrame, template_id: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    seqs, gaps = [], []
    for seq, gap in zip(
        sessions["template_ids"].to_list(), sessions["gaps_s"].to_list(), strict=True
    ):
        pos = int(rng.integers(0, len(seq) + 1))
        seqs.append(seq[:pos] + [template_id] + seq[pos:])
        gaps.append(gap[:pos] + [0.0] + gap[pos:])
    return sessions.with_columns(
        pl.Series("template_ids", seqs, dtype=pl.List(pl.Int32)),
        pl.Series("gaps_s", gaps, dtype=pl.List(pl.Float32)),
        pl.Series("n_lines", [len(s) for s in seqs], dtype=pl.UInt32),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="P7.3 error analysis.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    torch.set_num_threads(4)
    templates = {
        int(k): v["template"]
        for k, v in json.loads(Path(cfg["templates"]).read_text(encoding="utf-8")).items()
    }
    embedder = TemplateEmbedder(Path(cfg["embedding_cache"]))
    sessions = pl.read_parquet(cfg["sessions"])
    train, val, test = (sessions.filter(pl.col("split") == s) for s in ("train", "val", "test"))
    y = test["label"].to_numpy()
    model = DriftSense.load(cfg["checkpoint"])
    thr = best_f1_threshold(val["label"].to_numpy(), model.score(val))
    clean_scores = model.score(test)
    flags = clean_scores > thr
    report: dict = {}
    md = ["# P7.3 error analysis (HDFS test split; DriftSense seed 0 unless stated)", ""]

    # 1. clean errors -------------------------------------------------------------------
    fn = test.filter(pl.Series((y == 1) & ~flags))
    fp = test.filter(pl.Series((y == 0) & flags))

    def top_patterns(frame: pl.DataFrame, k: int = 3) -> list[tuple[int, str]]:
        counts = Counter(tuple(s) for s in frame["template_ids"].to_list())
        return [(c, describe(list(s), templates)) for s, c in counts.most_common(k)]

    report["clean"] = {
        "anomalies": int(y.sum()),
        "missed": fn.height,
        "false_alarms": fp.height,
        "false_alarm_lengths": dict(Counter(fp["n_lines"].to_list()).most_common(3)),
    }
    md += [
        "## 1. DriftSense errors on clean data",
        "",
        f"Missed {fn.height} of {int(y.sum())} anomalies; {fp.height} false alarms out of "
        f"{int((y == 0).sum()):,} normal sessions.",
        "",
        "Most common missed anomalies (template flow):",
        *[f"- {c} x `{d[:220]}`" for c, d in top_patterns(fn)],
        "",
        "Most common false alarms:",
        *[f"- {c} x `{d[:220]}`" for c, d in top_patterns(fp)],
        "",
    ]

    # 2. unseen: per-message false alarms ---------------------------------------------
    mutated, new_texts, _ = mutate(test, templates, "unseen", cfg["rate"], cfg["seed"])
    view = resolve(mutated, new_texts, templates, keep_unknown_text=True)
    new_ids = sorted(set(view["template_ids"].explode().to_list()) & set(new_texts))
    drifted = DriftSense.load(cfg["checkpoint"])
    drifted.extend_templates(np.array(new_ids), embedder.embed([new_texts[i] for i in new_ids]))
    scores = drifted.score(view)
    known_ids = sorted(templates)
    known_vectors = embedder.embed([templates[i] for i in known_ids])
    md += [
        f"## 2. DriftSense under `unseen` ({cfg['rate']:.0%} of sessions get one new message)",
        "",
        "| Inserted message | Normal sessions hit | False-alarm rate | Nearest known template "
        "(cosine) |",
        "|---|---|---|---|",
    ]
    report["unseen"] = []
    for k, message in enumerate(UNSEEN_MESSAGES):
        hit = view["template_ids"].list.contains(UNSEEN_ID_BASE + k).to_numpy() & (y == 0)
        sim = known_vectors @ embedder.embed([message])[0]
        j = int(np.argmax(sim))
        far = float(np.mean(scores[hit] > thr))
        report["unseen"].append(
            {"message": message, "false_alarm_rate": far, "similarity": float(sim[j])}
        )
        md.append(
            f"| `{message}` | {int(hit.sum()):,} | {far:.1%} | `{templates[known_ids[j]][:45]}` "
            f"({sim[j]:.2f}) |"
        )
    md.append("")

    # 3. insertion test ------------------------------------------------------------------
    normal = test.filter(pl.col("label") == 0).head(cfg["insertion_sessions"])
    base_far = float(np.mean(model.score(normal) > thr))
    md += [
        "## 3. Insertion test: one extra line in every normal session",
        "",
        f"No insertion: false-alarm rate {base_far:.2%}.",
        "",
        "| Inserted line | False-alarm rate |",
        "|---|---|",
    ]
    report["insertion"] = {"none": base_far}
    for tid, name in (
        (13, "known normal: Verification succeeded"),
        (10, "known normal: Served block"),
        (-1, "unknown line"),
    ):
        far = float(np.mean(model.score(insert_line(normal, tid, cfg["seed"])) > thr))
        report["insertion"][name] = far
        md.append(f"| {name} | {far:.1%} |")
    md.append("")

    # 4. merge: which replacements cause new false alarms -------------------------------
    merged, _, _ = mutate(test, templates, "merge", cfg["rate"], cfg["seed"])
    merged_scores = model.score(merged)
    caused, seen = Counter(), Counter()
    for before, after, s0, s1, label in zip(
        test["template_ids"].to_list(),
        merged["template_ids"].to_list(),
        clean_scores,
        merged_scores,
        y,
        strict=True,
    ):
        changes = {(a, b) for a, b in zip(before, after, strict=True) if a != b}
        for change in changes:
            seen[change] += 1
            if label == 0 and s1 > thr and s0 <= thr:
                caused[change] += 1
    md += [
        f"## 4. DriftSense under `merge` ({cfg['rate']:.0%}): replacements causing false alarms",
        "",
        "| New false alarms / sessions changed | Original message | Logged as |",
        "|---|---|---|",
    ]
    report["merge"] = []
    for (a, b), c in caused.most_common(6):
        report["merge"].append(
            {"from": templates[a], "to": templates[b], "false_alarms": c, "sessions": seen[(a, b)]}
        )
        md.append(f"| {c:,} / {seen[(a, b)]:,} | `{templates[a][:45]}` | `{templates[b][:45]}` |")
    md.append("")

    # 5. LightGBM: does it use the UNKNOWN column? ----------------------------------------
    vec = CountVectorizer().fit(train)

    def split_data(frame):
        return SplitData(
            vec.counts(frame),
            vec.tfidf(frame),
            session_stats(frame),
            frame["label"].to_numpy().astype(np.int8),
        )

    params = dict(load_yaml(cfg["baselines_config"])["models"]["lightgbm"])
    lgbm = MODELS[params.pop("type")](**params).fit(split_data(train), split_data(val), seed=0)
    importance = lgbm.model_.booster_.feature_importance("gain")
    unknown_gain = float(importance[len(vec.vocab) - 1])
    report["lightgbm_unknown_column_gain"] = unknown_gain
    md += [
        "## 5. LightGBM and the UNKNOWN column",
        "",
        f"Gain of the `tmpl_unknown` feature: {unknown_gain:.1f} (total gain "
        f"{importance.sum():.0f}). Training data contains no unknown lines, so the trees "
        "never split on it: an extra unknown line is ignored (robust to `unseen`), but a "
        "reworded line also REMOVES a known count the trees rely on (collapse under rewording).",
        "",
    ]

    # 6. DeepLog recall by session length --------------------------------------------------
    deeplog = DeepLog(**load_yaml(cfg["deeplog_config"])["model"]).fit(train, val, seed=0)
    d_thr = best_f1_threshold(val["label"].to_numpy(), deeplog.score(val))
    d_flag = deeplog.score(test) > d_thr
    by_len = (
        test.with_columns(pl.Series("caught", d_flag))
        .filter(pl.col("label") == 1)
        .group_by(
            pl.when(pl.col("n_lines") <= 2)
            .then(pl.lit("<= 2 lines"))
            .when(pl.col("n_lines") <= 4)
            .then(pl.lit("3-4 lines"))
            .otherwise(pl.lit(">= 5 lines"))
            .alias("length")
        )
        .agg(pl.len().alias("anomalies"), pl.col("caught").mean().alias("recall"))
        .sort("length")
    )
    report["deeplog_recall_by_length"] = by_len.to_dicts()
    md += [
        "## 6. DeepLog recall by session length",
        "",
        "| Length | Anomalies | Recall |",
        "|---|---|---|",
    ]
    md += [f"| {r['length']} | {r['anomalies']} | {r['recall']:.1%} |" for r in by_len.to_dicts()]

    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = "\n".join(md) + "\n"
    (out / "results.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
