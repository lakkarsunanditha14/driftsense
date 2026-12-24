"""Experiment E11: does the drift fingerprint name the right change?

1. Text level: is a text a reworded known message or a new one? Known messages with 1-3 word
   edits against messages that are truly new (DriftBench's, and BGL's templates).
   MiniLM similarity is compared with plain word overlap (Jaccard).
2. Window level: DriftBench changes are injected at known rates; the fingerprint of every
   window must report exactly the injected type. Ablations switch off one step each.

Run (dev first; it freezes the limits that the test stage loads):
    uv run python -m driftsense.evaluate.run_fingerprint --config CFG --stage dev
    uv run python -m driftsense.evaluate.run_fingerprint --config CFG --stage test
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from driftsense.drift.driftbench import (
    FREQUENCY,
    NEW_ID_BASE,
    OPERATORS,
    SPLIT_ID_BASE,
    TEXT_OPERATORS,
    UNSEEN_ID_BASE,
    VOCABS,
    build_matcher,
    mutate,
    resolve,
)
from driftsense.drift.fingerprint import TYPES, Fingerprinter, describe
from driftsense.evaluate.run_e2 import load_yaml
from driftsense.features.embeddings import TemplateEmbedder

TRUE_TYPES = {
    "clean": set(),
    "insert": {"reworded"},
    "delete": {"reworded"},
    "synonym": {"reworded"},
    "split": {"reworded"},
    # a merged message is logged as another one: more of that one, in places it never appears
    "merge": {"frequency", "sequence"},
    "unseen": {"new_message"},
    "order": {"sequence"},
    FREQUENCY: {"frequency"},
}


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def jaccard(a: str, b: str) -> float:
    return len(words(a) & words(b)) / max(len(words(a) | words(b)), 1)


class WordOverlapFingerprinter(Fingerprinter):
    """Ablation: nearest known message by shared words instead of by meaning."""

    def nearest(self, text: str, vector: np.ndarray) -> tuple[int, float]:
        overlap = [jaccard(text, self.templates[int(i)]) for i in self.ids_]
        best = int(np.argmax(overlap))
        return int(self.ids_[best]), float(overlap[best])


def best_limit(same: np.ndarray, new: np.ndarray) -> float:
    """Limit with the best balanced accuracy; the middle of the best range."""
    values = np.unique(np.concatenate([same, new]))
    cuts = (values[1:] + values[:-1]) / 2
    scores = np.array([((same >= c).mean() + (new < c).mean()) / 2 for c in cuts])
    best = cuts[scores == scores.max()]
    return float((best.min() + best.max()) / 2)


def edited_texts(templates, vocab: str, n_edits: int, seed: int) -> list[tuple[int, str]]:
    """Known messages with n random word edits; only those the trained parser cannot match."""
    rng, matcher, out = np.random.default_rng(seed), build_matcher(templates)[0], []
    operators = list(TEXT_OPERATORS.values())
    for _ in range(5):
        for known, text in templates.items():
            for _ in range(n_edits):
                text = operators[int(rng.integers(3))](text, rng, VOCABS[vocab]) or text
            if text != templates[known] and matcher.match(text) is None:
                out.append((known, text))
    return out


def text_level(cfg, stage, templates, known, embedder, limits=None) -> dict:
    """Reworded or new? Returns the limits (dev) and the accuracy of both similarity measures."""
    vocab = "dev" if stage == "dev" else "final"
    other = json.loads(Path(cfg["other_system_templates"]).read_text(encoding="utf-8"))
    other = [v["template"] for _, v in sorted(other.items(), key=lambda kv: int(kv[0]))]
    new = [*VOCABS[vocab].unseen_messages, *other[0 if stage == "dev" else 1 :: 2]]
    edits = {
        n: edited_texts(templates, vocab, n, cfg["mutation_seed"][stage]) for n in cfg["edits"]
    }
    ids = sorted(templates)

    def score(texts: list[str]) -> dict[str, np.ndarray]:
        v = embedder.embed(texts)
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        return {
            "minilm": v @ known.T,
            "word_overlap": np.array([[jaccard(t, templates[i]) for i in ids] for t in texts]),
        }

    new_scores = score(new)
    edit_scores = {n: score([t for _, t in e]) for n, e in edits.items()}
    if limits is None:
        limits = {
            m: best_limit(
                np.concatenate([edit_scores[n][m].max(1) for n in edits]), new_scores[m].max(1)
            )
            for m in new_scores
        }
    n_bench = len(VOCABS[vocab].unseen_messages)
    result = {}
    for m, limit in limits.items():
        nearest = new_scores[m].max(1)
        row = {
            "limit": limit,
            "new_driftbench_correct": float((nearest[:n_bench] < limit).mean()),
            "new_bgl_correct": float((nearest[n_bench:] < limit).mean()),
        }
        for n, e in edits.items():
            source = np.array([ids.index(k) for k, _ in e])
            s = edit_scores[n][m]
            row[f"reworded_{n}_correct"] = float((s.max(1) >= limit).mean())
            row[f"original_{n}_correct"] = float((s.argmax(1) == source).mean())
        result[m] = row
    return {"limits": limits, "accuracy": result, "n_edited": {n: len(e) for n, e in edits.items()}}


def windows(sessions: pl.DataFrame, size: int) -> list[list]:
    seqs = sessions["template_ids"].to_list()
    return [seqs[i : i + size] for i in range(0, len(seqs) - size + 1, size)]


def true_source(new_id: int) -> int | None:
    if NEW_ID_BASE <= new_id < UNSEEN_ID_BASE:
        return new_id - NEW_ID_BASE
    return new_id - SPLIT_ID_BASE if new_id >= SPLIT_ID_BASE else None


def window_level(cfg, stage, evaluation, templates, embedder, variants) -> list[dict]:
    vocab, rows = ("dev" if stage == "dev" else "final"), []
    cases = [("clean", 0.0), *((op, r) for op in OPERATORS for r in cfg["rates"])]
    cases += [(FREQUENCY, r) for r in cfg["frequency_rates"]]
    for op, rate in cases:
        frame, texts, report = evaluation, {}, {}
        if op != "clean":
            frame, texts, report = mutate(
                evaluation, templates, op, rate, cfg["mutation_seed"][stage], vocab
            )
            frame = resolve(frame, texts, templates, keep_unknown_text=True)
        vectors = (
            dict(zip(texts, embedder.embed(list(texts.values())), strict=True)) if texts else {}
        )
        truth = TRUE_TYPES[op]
        for name, fp in variants.items():
            results = [fp.fingerprint(w, texts, vectors) for w in windows(frame, cfg["window"])]
            pairs = [(e["was_id"], true_source(e["id"])) for r in results for e in r["reworded"]]
            row = {
                "variant": name,
                "operator": op,
                "rate": rate,
                "windows": len(results),
                "exact": float(np.mean([set(r["types"]) == truth for r in results])),
                "reported": {t: float(np.mean([t in r["types"] for r in results])) for t in TYPES},
                "example": next((describe(r) for r in results if r["types"]), None),
                "reworded_pairs": len(pairs),
                "reworded_pairs_correct": sum(a == b for a, b in pairs),
            }
            if op == FREQUENCY:
                targets = {report["noisier"], report["quieter"]}
                hits = [r["frequency"][0]["id"] in targets for r in results if r["frequency"]]
                row["top_message_correct"] = float(np.mean(hits)) if hits else None
            rows.append(row)
    return rows


def to_markdown(stage, text, rows, rates, limits) -> str:
    lists = "DEV" if stage == "dev" else "FINAL"
    lines = [
        f"# E11 drift fingerprint, {stage} stage ({lists} word lists)",
        "",
        "## Reworded or new? (text level, share decided correctly)",
        "",
        "| Similarity | Limit | 1 edit | 2 edits | 3 edits | Original found (1/2/3 edits) "
        "| New: DriftBench | New: BGL |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m, a in text["accuracy"].items():
        lines.append(
            f"| {m} | {a['limit']:.3f} | "
            + " | ".join(f"{a[f'reworded_{n}_correct']:.3f}" for n in (1, 2, 3))
            + " | "
            + " / ".join(f"{a[f'original_{n}_correct']:.3f}" for n in (1, 2, 3))
            + f" | {a['new_driftbench_correct']:.2f} | {a['new_bgl_correct']:.3f} |"
        )
    n = rows[0]["windows"]
    lines += [
        "",
        f"## What each window reports ({n} windows; full method)",
        "",
        f"Limit for rare steps: {limits['sequence']:.4f}. Exact = the window reports the true "
        "type(s) and nothing else.",
        "",
        "| Injected | Rate | True type | " + " | ".join(TYPES) + " | **Exact** |",
        "|---|---|---|" + "---|" * (len(TYPES) + 1),
    ]
    for r in (r for r in rows if r["variant"] == "full"):
        cells = " | ".join(f"{r['reported'][t]:.2f}" for t in TYPES)
        truth = " + ".join(sorted(TRUE_TYPES[r["operator"]])) or "nothing"
        lines.append(
            f"| {r['operator']} | {r['rate']} | {truth} | {cells} | **{r['exact']:.2f}** |"
        )
    named = [r for r in rows if r["variant"] == "full" and r["operator"] == FREQUENCY]
    lines += [
        "",
        "Frequency changes that are reported: the first message named is one of the two changed "
        "ones in "
        + ", ".join(
            "-" if r["top_message_correct"] is None else f"{r['top_message_correct']:.0%}"
            for r in named
        )
        + " of windows (rates "
        + ", ".join(str(r["rate"]) for r in named)
        + ").",
        "",
        "## Ablations (mean exact share over the seven original operators)",
        "",
        "| Variant | Clean | "
        + " | ".join(f"rate {r}" for r in rates)
        + " | Frequency changes, rate >= 0.2 | Reworded -> original |",
        "|---|---|" + "---|" * (len(rates) + 2),
    ]
    for v in dict.fromkeys(r["variant"] for r in rows):
        mine = [r for r in rows if r["variant"] == v]
        by_rate = [
            np.mean([r["exact"] for r in mine if r["rate"] == x and r["operator"] != FREQUENCY])
            for x in (0.0, *rates)
        ]
        frequency = [r["exact"] for r in mine if r["operator"] == FREQUENCY and r["rate"] >= 0.2]
        by_rate.append(np.mean(frequency))
        right = sum(r["reworded_pairs_correct"] for r in mine)
        total = sum(r["reworded_pairs"] for r in mine)
        lines.append(
            f"| {v} | "
            + " | ".join(f"{x:.3f}" for x in by_rate)
            + f" | {right / max(total, 1):.3f} |"
        )
    lines += ["", "## Example reports (first window that reports something)", ""]
    for r in rows:
        if r["variant"] == "full" and r["example"] and r["rate"] in (0.0, 0.2):
            lines += [f"**{r['operator']}** (rate {r['rate']})", ""]
            lines += [f"- {x}".replace("<", "&lt;") for x in r["example"][:3]] + [""]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="E11: drift fingerprint.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("dev", "test"), required=True)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    templates = {
        int(k): v["template"]
        for k, v in json.loads(Path(cfg["templates"]).read_text(encoding="utf-8")).items()
    }
    ids = sorted(templates)
    embedder = TemplateEmbedder(Path(cfg["embedding_cache"]))
    known = embedder.embed([templates[i] for i in ids])
    vectors = dict(zip(ids, known, strict=True))
    known = known / np.linalg.norm(known, axis=1, keepdims=True)

    frozen = out / "settings.json"
    limits = None
    if args.stage == "test":
        limits = json.loads(frozen.read_text(encoding="utf-8"))["similarity_limits"]
    text = text_level(cfg, args.stage, templates, known, embedder, limits)
    if args.stage == "dev":
        frozen.write_text(json.dumps({"similarity_limits": text["limits"]}, indent=2), "utf-8")
    limits = text["limits"]

    sessions = pl.read_parquet(cfg["sessions"]).sort("start")
    val = sessions.filter(pl.col("split") == "val")
    size = cfg["window"]
    n_ref, n_tune = (int(val.height * cfg[k]) for k in ("reference_share", "tuning_share"))
    reference = val.head(n_ref)["template_ids"].to_list()
    clean = windows(val.slice(n_ref, n_tune), size)
    if args.stage == "dev":
        evaluation = val.slice(n_ref + n_tune)
        evaluation = evaluation.head(evaluation.height // size * size)
    else:
        test = sessions.filter(pl.col("split") == "test")
        starts = np.linspace(0, test.height // size - 1, cfg["test_windows"]).astype(int) * size
        evaluation = pl.concat([test.slice(int(s), size) for s in starts])

    def build(cls=Fingerprinter, limit="minilm", **options) -> Fingerprinter:
        return cls(templates, vectors, limits[limit], **options).fit(reference, clean)

    variants = {
        "full": build(),
        "word overlap instead of MiniLM": build(WordOverlapFingerprinter, "word_overlap"),
        "no mapping back": build(map_back=False),
        "no setting aside": build(set_aside=False),
    }
    rows = window_level(cfg, args.stage, evaluation, templates, embedder, variants)
    window_limits = {"sequence": variants["full"].sequence_limit}
    report = {"text_level": text, "window_limits": window_limits, "windows": rows}
    (out / f"{args.stage}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = to_markdown(args.stage, text, rows, cfg["rates"], window_limits)
    (out / f"{args.stage}.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
