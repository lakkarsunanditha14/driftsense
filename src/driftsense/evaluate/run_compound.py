"""Experiment E10: compound drift (several changes at once) and gradual drift (a roll-out).

Stages (each saves its result; `score` skips scenarios that are already scored):
    dev      validation, DEV word lists: F1 of every v1.1 seed under the compounds
    score    test split: scores of all models under every scenario
    monitor  test split: how long until the drift monitor and the fingerprint notice?
    report   tables from the saved scores: F1 per scenario and per part of the test period,
             compound F1 against what single operators predict, and seed selection with and
             without compounds

    uv run python -m driftsense.evaluate.run_compound --config configs/e10_compound.yaml --stage dev
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
import torch

from driftsense.drift.driftbench import (
    UNKNOWN_ID,
    mutate_compound,
    rate_schedule,
    resolve,
)
from driftsense.drift.fingerprint import Fingerprinter
from driftsense.drift.monitor import DriftMonitor, Window
from driftsense.evaluate.metrics import best_f1_threshold, threshold_metrics
from driftsense.evaluate.run_e2 import load_yaml, split_data
from driftsense.evaluate.run_monitor import session_means
from driftsense.evaluate.run_selection import measured_test_f1, pick_by_worst_case
from driftsense.features.counts import CountVectorizer
from driftsense.features.embeddings import TemplateEmbedder
from driftsense.models.baselines import MODELS
from driftsense.models.deeplog import DeepLog
from driftsense.models.driftsense import DriftSense

PARTS = 10
EXPECTED = {"synonym": "reworded", "unseen": "new_message"}


def load_sessions(cfg: dict) -> dict[str, pl.DataFrame]:
    path = load_yaml(load_yaml(cfg["e2_config"])["driftsense_config"])["sessions"]
    sessions = pl.read_parquet(path)
    split = {s: sessions.filter(pl.col("split") == s) for s in ("train", "val")}
    return split | {"test": sessions.filter(pl.col("split") == "test").sort("start")}


def load_templates(cfg: dict) -> dict[int, str]:
    raw = json.loads(Path(cfg["templates"]).read_text(encoding="utf-8"))
    return {int(k): v["template"] for k, v in raw.items()}


def scenario_list(cfg: dict) -> dict[str, tuple]:
    """name -> (operators, rate or schedule name)."""
    out = {"clean": ((), 0.0)}
    for name, ops in cfg["compounds"].items():
        out |= {f"{name}@{r}": (tuple(ops), r) for r in cfg["rates"]}
    return out | {n: (tuple(o), kind) for n, (o, kind) in cfg["gradual"]["scenarios"].items()}


def build(cfg, sessions, templates, embedder, operators, rate, seed, vocab):
    """The mutated sessions as DriftSense sees them, with the new ids and their vectors."""
    if not operators:
        return sessions, [], None, {}
    if isinstance(rate, str):
        rate = rate_schedule(rate, sessions.height, cfg["gradual"]["peak"], PARTS)
    mutated, texts, _ = mutate_compound(sessions, templates, operators, rate, seed, vocab)
    frame = resolve(mutated, texts, templates, keep_unknown_text=True)
    ids = sorted(set(frame["template_ids"].explode().to_list()) & set(texts))
    vectors = embedder.embed([texts[i] for i in ids]) if ids else None
    return frame, ids, vectors, {i: texts[i] for i in ids}


def as_ids(frame: pl.DataFrame, new_ids: list[int]) -> pl.DataFrame:
    """What ID-based models see: UNKNOWN for every text the trained parser cannot match."""
    if not new_ids:
        return frame
    known = pl.when(pl.element().is_in(new_ids)).then(UNKNOWN_ID).otherwise(pl.element())
    return frame.with_columns(pl.col("template_ids").list.eval(known.cast(pl.Int32)))


def driftsense_scores(path: str, frame, ids, vectors) -> np.ndarray:
    model = DriftSense.load(path)
    if ids:
        model.extend_templates(np.array(ids), vectors)
    return model.score(frame)


# ---------------------------------------------------------------- dev: validation only
def stage_dev(cfg, out: Path, limit: int | None) -> None:
    sel, model = cfg["selection"], cfg["models"]["driftsense_aug"]
    val = load_sessions(cfg)["val"]
    if limit:
        val = val.head(limit)
    val = val.sample(fraction=1.0, seed=sel["shuffle_seed"], shuffle=True)  # halves as in E9c
    half = val.height // 2
    val_thr, val_eval = val.head(half), val.tail(val.height - half)
    templates, embedder = load_templates(cfg), TemplateEmbedder(Path(cfg["embedding_cache"]))
    paths = {s: model["checkpoint"].format(seed=s) for s in model["seeds"]}
    thresholds = {
        s: best_f1_threshold(val_thr["label"].to_numpy(), DriftSense.load(p).score(val_thr))
        for s, p in paths.items()
    }
    labels = val_eval["label"].to_numpy()
    f1 = {s: {} for s in paths}
    for name, ops in cfg["compounds"].items():
        frame, ids, vectors, _ = build(
            cfg, val_eval, templates, embedder, tuple(ops), sel["rate"],
            cfg["mutation_seed"]["dev"], "dev",
        )  # fmt: skip
        for s, p in paths.items():
            scores = driftsense_scores(p, frame, ids, vectors)
            f1[s][name] = threshold_metrics(labels, scores, thresholds[s])["f1"]
        print(name, {s: round(f1[s][name], 3) for s in f1}, flush=True)
    (out / "dev.json").write_text(json.dumps(f1, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- score: test split
def stage_score(cfg, cache: Path, limit: int | None) -> None:
    split = load_sessions(cfg)
    if limit:  # smoke test: validation sessions stand in for the test split
        split["test"] = split["val"].sort("start").head(limit)
    templates, embedder = load_templates(cfg), TemplateEmbedder(Path(cfg["embedding_cache"]))
    todo = {n: s for n, s in scenario_list(cfg).items() if not (cache / f"{n}.npz").exists()}
    paths = {
        (name, s): m["checkpoint"].format(seed=s)
        for name, m in cfg["models"].items()
        for s in m["seeds"]
    }
    e2 = load_yaml(cfg["e2_config"])
    vectorizer = CountVectorizer().fit(split["train"])
    train, val = split_data(vectorizer, split["train"]), split_data(vectorizer, split["val"])
    params = dict(load_yaml(e2["baselines_config"])["models"]["lightgbm"])
    lightgbm_cls = MODELS[params.pop("type")]
    fitted = {}
    for s in cfg["baseline_seeds"]:
        model = lightgbm_cls(**params).fit(train, val, seed=s)
        fitted["lightgbm", s] = lambda f, m=model: m.score(split_data(vectorizer, f))
    del train, val
    for s in cfg["baseline_seeds"]:
        model = DeepLog(**load_yaml(e2["deeplog_config"])["model"])
        model.fit(split["train"], split["val"], seed=s)
        fitted["deeplog", s] = model.score
    print("baselines fitted", flush=True)

    if not (cache / "thresholds.json").exists():
        labels = split["val"]["label"].to_numpy()
        scorers = {k: lambda f, p=p: DriftSense.load(p).score(f) for k, p in paths.items()}
        thresholds = {
            f"{m}:{s}": best_f1_threshold(labels, score(split["val"]))
            for (m, s), score in (scorers | fitted).items()
        }
        (cache / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
        print("thresholds done", flush=True)

    for name, (operators, rate) in todo.items():
        frame, ids, vectors, _ = build(
            cfg, split["test"], templates, embedder, operators, rate,
            cfg["mutation_seed"]["test"], "final",
        )  # fmt: skip
        scores = {
            f"{m}:{s}": driftsense_scores(p, frame, ids, vectors) for (m, s), p in paths.items()
        }
        id_frame = as_ids(frame, ids)
        scores |= {f"{m}:{s}": score(id_frame) for (m, s), score in fitted.items()}
        scores = {k: np.asarray(v, dtype=np.float32) for k, v in scores.items()}
        np.savez(cache / f"{name}.npz", labels=frame["label"].to_numpy(), **scores)
        print(f"scored {name}", flush=True)


# ---------------------------------------------------------------- monitor: detection delay
def first_true(flags: list[bool], start: int) -> int | None:
    return next((i for i in range(start, len(flags)) if flags[i]), None)


def stage_monitor(cfg, cache: Path, out: Path, limit: int | None) -> None:
    split, mon = load_sessions(cfg), cfg["monitor"]
    test = split["val"].sort("start").head(limit) if limit else split["test"]
    templates, embedder = load_templates(cfg), TemplateEmbedder(Path(cfg["embedding_cache"]))
    ids = sorted(templates)
    known = dict(zip(ids, embedder.embed([templates[i] for i in ids]), strict=True))
    monitor, size = DriftMonitor.load(Path(mon["bundle"]))
    val = split["val"].sort("start")
    n_ref, n_tune = (int(val.height * mon[k]) for k in ("reference_share", "tuning_share"))
    clean = val.slice(n_ref, n_tune)["template_ids"].to_list()
    limit_similarity = json.loads(Path(mon["fingerprint_settings"]).read_text(encoding="utf-8"))
    fingerprinter = Fingerprinter(
        templates, known, limit_similarity["similarity_limits"]["minilm"]
    ).fit(
        val.head(n_ref)["template_ids"].to_list(),
        [clean[i : i + size] for i in range(0, len(clean) - size + 1, size)],
    )
    seed = mon["checkpoint"].split("seed")[-1].removesuffix(".pt")
    rows = []
    names = ["clean", *cfg["gradual"]["scenarios"]]
    for name in names:
        operators, kind = scenario_list(cfg)[name]
        frame, new_ids, vectors, texts = build(
            cfg, test, templates, embedder, operators, kind, cfg["mutation_seed"]["test"], "final"
        )
        model = DriftSense.load(mon["checkpoint"])
        if new_ids:
            model.extend_templates(np.array(new_ids), vectors)
        means = session_means(frame, model)
        scores = np.load(cache / f"{name}.npz")[f"driftsense_aug:{seed}"]
        seqs, unknown = frame["template_ids"].to_list(), frame["n_unknown"].to_numpy()
        lines = frame["n_lines"].to_numpy()
        new_vectors = dict(zip(new_ids, vectors, strict=True)) if new_ids else {}
        rates = (
            rate_schedule(kind, frame.height, cfg["gradual"]["peak"], PARTS)
            if operators
            else np.zeros(frame.height)
        )
        expected = {EXPECTED[o] for o in operators}
        alarms, seen = [], []
        starts = list(range(0, frame.height - size + 1, size))
        for a in starts:
            w = slice(a, a + size)
            window = Window(int(lines[w].sum()), int(unknown[w].sum()), means[w], scores[w])
            alarms.append(monitor.check(window)["alarm"])
            found = fingerprinter.fingerprint(seqs[w], texts, new_vectors)["types"]
            seen.append(bool(expected & set(found)) if expected else bool(found))
        drifted = np.array([rates[a + size - 1] > 0 for a in starts])
        row = {"scenario": name, "windows": len(starts)}
        for method, flags in (("monitor", alarms), ("fingerprint", seen)):
            flags_ = np.array(flags)
            entry = {"clean_window_rate": float(flags_[~drifted].mean())}
            if drifted.any():
                start = int(drifted.argmax())
                first = first_true(flags, start)
                onset = int((rates > 0).argmax())
                entry["drift_window_rate"] = float(flags_[drifted].mean())
                entry["delay_sessions"] = None if first is None else starts[first] + size - onset
                entry["rate_at_detection"] = (
                    None if first is None else float(rates[starts[first] + size - 1])
                )
            row[method] = entry
        rows.append(row)
        print(json.dumps(row), flush=True)
    (out / "monitor.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- report
def predict_from_singles(clean: float, singles: list[float]) -> dict[str, float]:
    """Two simple guesses of the compound F1 from the F1 of its operators alone."""
    return {
        "worst_single": min(singles),
        "product": clean * float(np.prod([f / clean for f in singles])),
    }


def stage_report(cfg, cache: Path, out: Path) -> None:
    thresholds = json.loads((cache / "thresholds.json").read_text(encoding="utf-8"))
    families = [*cfg["models"], "lightgbm", "deeplog"]
    seeds = {
        m: [int(k.split(":")[1]) for k in thresholds if k.split(":")[0] == m] for m in families
    }
    f1: dict[str, dict] = {}  # scenario -> model -> seed -> F1
    by_part: dict[str, dict] = {}  # gradual scenario -> model -> F1 per part (seed mean)
    part_anomalies = None
    for name in scenario_list(cfg):
        data = np.load(cache / f"{name}.npz")
        labels = data["labels"]
        f1[name] = {
            m: {
                s: threshold_metrics(labels, data[f"{m}:{s}"], thresholds[f"{m}:{s}"])["f1"]
                for s in seeds[m]
            }
            for m in families
        }
        if name in cfg["gradual"]["scenarios"] or name == "clean":
            part = np.arange(len(labels)) * PARTS // len(labels)
            part_anomalies = [int(labels[part == p].sum()) for p in range(PARTS)]
            by_part[name] = {
                m: [
                    float(np.mean([
                        threshold_metrics(
                            labels[part == p], data[f"{m}:{s}"][part == p], thresholds[f"{m}:{s}"]
                        )["f1"]
                        for s in seeds[m]
                    ]))
                    for p in range(PARTS)
                ]
                for m in families
            }  # fmt: skip
    mean = {n: {m: float(np.mean(list(v.values()))) for m, v in f.items()} for n, f in f1.items()}

    single = {  # model -> rate -> seed -> operator -> F1
        m: {
            r: {s: measured_test_f1(cfg["single_results"][m], m, s, r) for s in seeds[m]}
            for r in cfg["rates"]
        }
        for m in families
    }  # fmt: skip
    gap = max(
        abs(f1["clean"][m][s] - single[m][0.2][s]["clean"]) for m in families for s in seeds[m]
    )
    predictions = []
    for name, ops in cfg["compounds"].items():
        for r in cfg["rates"]:
            for m in families:
                one = {o: np.mean([single[m][r][s][o] for s in seeds[m]]) for o in ("clean", *ops)}
                guess = predict_from_singles(one["clean"], [one[o] for o in ops])
                predictions.append(
                    {"scenario": f"{name}@{r}", "model": m, "f1": mean[f"{name}@{r}"][m], **guess}
                )

    # ---- seed selection with and without compounds (validation picks, test only scores)
    sel, dev_path = cfg["selection"], out / "dev.json"
    aug, r = seeds["driftsense_aug"], sel["rate"]
    val_single = json.loads(Path(sel["single_validation"]).read_text(encoding="utf-8"))
    val_single = {int(s): v for s, v in val_single["driftsense_aug"]["validation_f1"].items()}
    val_compound = json.loads(dev_path.read_text(encoding="utf-8"))
    rules = {
        "single operators": val_single,
        "single + compound": {s: val_single[s] | val_compound[str(s)] for s in aug},
    }
    test_all = {
        s: single["driftsense_aug"][r][s]
        | {n: f1[f"{n}@{r}"]["driftsense_aug"][s] for n in cfg["compounds"]}
        for s in aug
    }
    worst = {s: min(v.values()) for s, v in test_all.items()}
    groups = list(combinations(aug, sel["group_size"]))
    selection = {
        rule: {
            "picked_from_all": pick_by_worst_case(v),
            "group_worst_mean": float(
                np.mean([worst[pick_by_worst_case({s: v[s] for s in g})] for g in groups])
            ),
        }
        for rule, v in rules.items()
    }
    selection["random seed"] = {
        "picked_from_all": None,
        "group_worst_mean": float(np.mean(list(worst.values()))),
    }

    monitor = json.loads((out / "monitor.json").read_text(encoding="utf-8"))
    report = {
        "clean_f1_gap_to_e2_e9": gap,
        "f1_mean": mean,
        "f1_per_seed": f1,
        "by_part": by_part,
        "anomalies_per_part": part_anomalies,
        "predictions": predictions,
        "selection": selection,
        "test_worst_per_seed": worst,
    }
    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    title = {
        "driftsense": "DriftSense v1.0",
        "driftsense_aug": "DriftSense v1.1",
        "lightgbm": "LightGBM",
        "deeplog": "DeepLog",
    }
    head = " | ".join(f"{title[m]} (n={len(seeds[m])})" for m in families)
    lines = [
        "# E10 compound and gradual drift (HDFS test split, F1, mean over seeds)",
        "",
        "## Compound drift: several operators at once, each at its own rate",
        "",
        f"| Scenario | Rate | {head} | v1.1, min-max over seeds |",
        "|---|---|" + "---|" * (len(families) + 1),
    ]
    for name in ("clean", *(f"{n}@{x}" for x in cfg["rates"] for n in cfg["compounds"])):
        label, _, rate = name.partition("@")
        v = f1[name]["driftsense_aug"].values()
        lines.append(
            f"| {label} | {rate or 0} | "
            + " | ".join(f"{mean[name][m]:.3f}" for m in families)
            + f" | {min(v):.3f}-{max(v):.3f} |"
        )
    lines += [
        "",
        "## Can single-operator results predict compound F1? (mean absolute error)",
        "",
        "| Model | Lowest single F1 | Product of the relative losses |",
        "|---|---|---|",
    ]
    for m in families:
        mine = [p for p in predictions if p["model"] == m]
        e = [np.mean([abs(p[g] - p["f1"]) for p in mine]) for g in ("worst_single", "product")]
        lines.append(f"| {title[m]} | {e[0]:.3f} | {e[1]:.3f} |")
    lines += [
        "",
        "## Gradual drift: F1 in each tenth of the test period "
        f"(peak rate {cfg['gradual']['peak']})",
        "",
        "Parts 1-2 are clean. Anomalies per part: " + ", ".join(map(str, part_anomalies)) + ".",
    ]
    for name in by_part:
        kind = scenario_list(cfg)[name][1]
        rates = (
            rate_schedule(kind, PARTS, cfg["gradual"]["peak"]) if name != "clean" else [0] * PARTS
        )
        lines += [
            "",
            f"**{name}**",
            "",
            "| Drift rate | " + " | ".join(f"{x:.2f}" for x in rates) + " | all |",
            "|---|" + "---|" * (PARTS + 1),
        ]
        for m in families:
            cells = " | ".join(f"{x:.2f}" for x in by_part[name][m])
            lines.append(f"| {title[m]} | {cells} | {mean[name][m]:.3f} |")
    lines += [
        "",
        "## How soon is it noticed? (served model, one check per 300 sessions)",
        "",
        "Delay = sessions from the first drifted one to the end of the first window that raises "
        "an alarm (monitor) or names an injected type (fingerprint). Drift can start inside a "
        "window, so a delay under 300 means it was noticed at the very next check.",
        "",
        "| Scenario | Monitor: delay | rate then | alarms in drifted windows | in clean windows "
        "| Fingerprint: delay | rate then | right type in drifted windows |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def show(x, spec):
        return "-" if x is None else format(x, spec)

    for row in monitor:
        a, b = row["monitor"], row["fingerprint"]
        cells = [
            show(a.get("delay_sessions"), ",d"), show(a.get("rate_at_detection"), ".3f"),
            show(a.get("drift_window_rate"), ".0%"), show(a["clean_window_rate"], ".1%"),
            show(b.get("delay_sessions"), ",d"), show(b.get("rate_at_detection"), ".3f"),
            show(b.get("drift_window_rate"), ".0%"),
        ]  # fmt: skip
        lines.append(f"| {row['scenario']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Seed selection for v1.1: does validating on compounds help?",
        "",
        f"Worst case = lowest test F1 over clean, 7 operators and {len(cfg['compounds'])} "
        f"compounds at {r:.0%}. Mean over all {len(groups)} groups of {sel['group_size']} seeds.",
        "",
        "| Validation cases | Seed picked from all | Worst case, mean over groups |",
        "|---|---|---|",
    ]
    for rule, v in selection.items():
        pick = v["picked_from_all"]
        shown = "-" if pick is None else f"{pick} (worst case {worst[pick]:.3f})"
        lines.append(f"| {rule} | {shown} | {v['group_worst_mean']:.3f} |")
    markdown = "\n".join(lines) + "\n"
    (out / "results.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"clean F1 differs from E2/E9 by at most {gap:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="E10: compound and gradual drift.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("dev", "score", "monitor", "report"), required=True)
    parser.add_argument("--limit", type=int, help="smoke test on N validation sessions")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    torch.set_num_threads(cfg["threads"])
    suffix = "_smoke" if args.limit else ""
    cache, out = Path(cfg["score_cache"] + suffix), Path(cfg["output"])
    if args.limit:
        out = cache / "results"
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "dev":
        stage_dev(cfg, out, args.limit)
    elif args.stage == "score":
        stage_score(cfg, cache, args.limit)
    elif args.stage == "monitor":
        stage_monitor(cfg, cache, out, args.limit)
    else:
        stage_report(cfg, cache, out)


if __name__ == "__main__":
    main()
