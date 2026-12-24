"""Experiment E12: does the Drift Impact Score, a label-free proxy, follow the real F1 loss?

Every row is one window of one model under one drift scenario: the label-free signals, and the
F1 the model really lost there (F1 on the same sessions without the drift, minus F1 with it).

The score itself is `verdict_change` (drift/impact.py) and has nothing to fit. It is compared
with the drift monitor's alarm, with single signals, and with the originally planned score: a
weighted sum of all signals, weights >= 0 fitted by least squares on the validation rows.

Stages:
    dev    validation, DEV word lists, even seeds -> rows (also used to fit the weighted sum)
    test   test split, FINAL word lists, odd seeds -> rows, from the saved E10 / E9e scores
    real   BGL's later period, where most messages are really new
    report tables from the rows

    uv run python -m driftsense.evaluate.run_impact --config configs/e12_impact.yaml --stage dev
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.optimize import nnls
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from driftsense.drift.driftbench import OPERATORS
from driftsense.drift.fingerprint import Fingerprinter
from driftsense.drift.impact import band, undo_new_texts, verdict_change
from driftsense.drift.monitor import DriftMonitor, Window
from driftsense.evaluate.metrics import best_f1_threshold, threshold_metrics
from driftsense.evaluate.run_compound import build, driftsense_scores, load_templates, scenario_list
from driftsense.evaluate.run_e2 import load_yaml
from driftsense.evaluate.run_monitor import session_means
from driftsense.features.embeddings import TemplateEmbedder
from driftsense.models.driftsense import DriftSense

# The first four count only above their clean limit (largest clean value + margin).
LIMITED = ("unknown_rate", "mmd", "score_ks", "score_shift")
SIGNALS = (*LIMITED, "alert_change", "verdict_change")


def score_shift(reference: np.ndarray, now: np.ndarray) -> float:
    """Move of the median score, in units of the usual spread (IQR)."""
    q1, q2, q3 = np.percentile(reference, [25, 50, 75])
    return float(abs(np.median(now) - q2) / max(q3 - q1, 1e-6))


def alert_change(rate: float, low: float, high: float) -> float:
    """0 inside the clean range of the alert rate, else |a - b| / (a + b) to its nearest end."""
    nearest = min(max(rate, low), high)
    return abs(rate - nearest) / (rate + nearest) if rate != nearest else 0.0


def excess(value: np.ndarray, limit: np.ndarray) -> np.ndarray:
    """0 up to the clean limit, then rising towards 1."""
    return np.where(value > limit, 1 - limit / np.maximum(value, 1e-12), 0.0)


class ModelView:
    """One model's reference: monitor, clean limits of all five signals, alert threshold."""

    def __init__(self, scores, ref: slice, tune: slice, means, lines, unknown, threshold, size):
        self.threshold, self.size = threshold, size
        self.ref_scores = scores[ref]
        clean_alerts = [
            float((scores[a : a + size] >= threshold).mean())
            for a in range(0, tune.stop - size + 1, size)
        ]
        self.alert_range = min(clean_alerts), max(clean_alerts)
        whole = Window(int(lines[ref].sum()), int(unknown[ref].sum()), means[ref], self.ref_scores)
        self.monitor = DriftMonitor(seed=0).fit_reference(whole)
        clean = self.signals(scores[tune], scores[tune], means[tune], lines[tune], unknown[tune])
        self.limits = {s: max(c[s] for c in clean) * (1 + self.monitor.margin) for s in LIMITED}
        self.limits["unknown_rate"] = max(self.limits["unknown_rate"], 0.005)  # as in P6.3

    def signals(self, scores, undone, means, lines, unknown) -> list[dict[str, float]]:
        out = []
        self.monitor.rng_ = np.random.default_rng(0)  # the same samples for every model
        for a in range(0, len(scores) - self.size + 1, self.size):
            w = slice(a, a + self.size)
            window = Window(int(lines[w].sum()), int(unknown[w].sum()), means[w], scores[w])
            alerts = scores[w] >= self.threshold
            out.append(
                self.monitor.signals(window)
                | {
                    "score_shift": score_shift(self.ref_scores, scores[w]),
                    "alert_change": alert_change(float(alerts.mean()), *self.alert_range),
                    "verdict_change": verdict_change(alerts, undone[w] >= self.threshold),
                }
            )
        return out


def columns(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return frame["n_lines"].to_numpy(), frame["n_unknown"].to_numpy()


def window_f1(labels, scores, threshold, size) -> list[float]:
    return [
        threshold_metrics(labels[a : a + size], scores[a : a + size], threshold)["f1"]
        for a in range(0, len(labels) - size + 1, size)
    ]


def rows_for(view, name, scenario, frame, means, labels, clean_scores, scores, undone) -> list:
    signals = view.signals(scores, undone, means, *columns(frame))
    before = window_f1(labels, clean_scores, view.threshold, view.size)
    after = window_f1(labels, scores, view.threshold, view.size)
    return [
        {
            "model": name,
            "scenario": scenario,
            "window": i,
            "anomalies": int(labels[i * view.size : (i + 1) * view.size].sum()),
            "f1_clean": b,
            "f1": f,
            **s,
            **{f"limit_{k}": v for k, v in view.limits.items()},
        }
        for i, (s, b, f) in enumerate(zip(signals, before, after, strict=True))
    ]


def model_list(cfg, which: str) -> dict[str, str]:
    return {
        f"{m}:{s}": cfg["models"][m].format(seed=s)
        for m, seeds in cfg[which].items()
        for s in seeds
    }


def views(cfg, val: pl.DataFrame, models: dict[str, str]) -> dict[str, tuple]:
    """name -> (ModelView, its scores on validation in time order)."""
    n_ref, n_tune = (int(val.height * cfg[k]) for k in ("reference_share", "tuning_share"))
    means = session_means(val, DriftSense.load(next(iter(models.values()))))
    labels, out = val["label"].to_numpy(), {}
    for name, path in models.items():
        scores = DriftSense.load(path).score(val)
        view = ModelView(
            scores, slice(0, n_ref), slice(n_ref, n_ref + n_tune), means, *columns(val),
            best_f1_threshold(labels, scores), cfg["window"],
        )  # fmt: skip
        out[name] = (view, scores)
    return out


def means_of(frame, ids, vectors, path) -> np.ndarray:
    model = DriftSense.load(path)
    if ids:
        model.extend_templates(np.array(ids), vectors)
    return session_means(frame, model)


class Undo:
    """Scores of the same sessions with the new texts undone (see `undo_new_texts`)."""

    def __init__(self, cfg, templates, embedder):
        ids = sorted(templates)
        vectors = dict(zip(ids, embedder.embed([templates[i] for i in ids]), strict=True))
        settings = load_yaml(cfg["compound_config"])["monitor"]["fingerprint_settings"]
        limit = json.loads(Path(settings).read_text(encoding="utf-8"))["similarity_limits"]
        self.printer = Fingerprinter(templates, vectors, limit["minilm"])
        self.limit = limit["minilm"]

    def frame(self, frame, original, new_ids, vectors, texts):
        """(undone sessions, which of them differ from the un-mutated `original`)."""
        known_as = {}
        for i, v in zip(new_ids, vectors if new_ids else [], strict=True):
            known, similarity = self.printer.nearest(texts[i], v)
            known_as[i] = known if similarity >= self.limit else None
        pairs = [
            undo_new_texts(s, g, known_as)
            for s, g in zip(frame["template_ids"].to_list(), frame["gaps_s"].to_list(), strict=True)
        ]
        out = frame.with_columns(
            pl.Series("template_ids", [p[0] for p in pairs], dtype=pl.List(pl.Int32)),
            pl.Series("gaps_s", [p[1] for p in pairs], dtype=pl.List(pl.Float32)),
            pl.Series("n_lines", [len(p[0]) for p in pairs], dtype=pl.UInt32),
        )
        differs = (out["template_ids"] != original["template_ids"]) | (
            out["gaps_s"] != original["gaps_s"]
        )
        return out, differs.to_numpy()

    @staticmethod
    def scores(path, undone, differs, clean_scores, ids, vectors) -> np.ndarray:
        """Sessions that are back to their original keep the score they had (same input)."""
        out = clean_scores.copy()
        if differs.any():
            out[differs] = driftsense_scores(path, undone.filter(differs), ids, vectors)
        return out


def stage_dev(cfg, out: Path) -> None:
    val = pl.read_parquet(cfg["sessions"]).filter(pl.col("split") == "val").sort("start")
    start = int(val.height * (cfg["reference_share"] + cfg["tuning_share"]))
    models = model_list(cfg, "fit_seeds")
    fitted = views(cfg, val, models)
    part = val.slice(start)
    labels = part["label"].to_numpy()
    templates, embedder = load_templates(cfg), TemplateEmbedder(Path(cfg["embedding_cache"]))
    undo = Undo(cfg, templates, embedder)
    scenarios = {"clean": ((), 0.0)}
    scenarios |= {f"{o}@{r}": ((o,), r) for o in OPERATORS for r in cfg["dev_rates"]}
    rate = cfg["dev_compound_rate"]
    scenarios |= {f"{n}@{rate}": (tuple(o), rate) for n, o in cfg["dev_compounds"].items()}
    rows = []
    for scenario, (ops, r) in scenarios.items():
        seed = cfg["mutation_seed"]["dev"]
        frame, ids, vectors, texts = build(cfg, part, templates, embedder, ops, r, seed, "dev")
        means = means_of(frame, ids, vectors, next(iter(models.values())))
        repaired, differs = undo.frame(frame, part, ids, vectors, texts)
        for name, path in models.items():
            view, scores = fitted[name]
            clean = scores[start:]
            now = driftsense_scores(path, frame, ids, vectors) if ops else clean
            undone = undo.scores(path, repaired, differs, clean, ids, vectors) if ids else now
            rows += rows_for(view, name, scenario, frame, means, labels, clean, now, undone)
        print(scenario, flush=True)
    pl.DataFrame(rows).write_parquet(out / "dev_rows.parquet")


def stage_test(cfg, out: Path) -> None:
    sessions = pl.read_parquet(cfg["sessions"])
    val = sessions.filter(pl.col("split") == "val").sort("start")
    test = sessions.filter(pl.col("split") == "test")
    models = model_list(cfg, "test_seeds")
    fitted = views(cfg, val, models)
    compound = load_yaml(cfg["compound_config"])
    templates, embedder = load_templates(cfg), TemplateEmbedder(Path(cfg["embedding_cache"]))
    undo, seed = Undo(cfg, templates, embedder), cfg["mutation_seed"]["test"]
    folder = out / "test_rows"
    folder.mkdir(exist_ok=True)
    first = next(iter(models.values()))

    # E10: sessions in time order, all models saved. E9e: file order, only v1.1 saved.
    ordered = test.sort("start")
    plan = [(n, "e10", ordered, o, r) for n, (o, r) in scenario_list(compound).items()]
    plan += [(f"{o}@0.2", "e9e", test, (o,), 0.2) for o in OPERATORS]
    e9e_seeds = {f"driftsense_aug:{s}": s for s in range(10)}

    def saved(source: str, name: str, model: str) -> np.ndarray | None:
        if source == "e10":
            return np.load(Path(cfg["e10_scores"]) / f"{name}.npz")[model]
        path = Path(cfg["e9e_scores"]) / f"{name.partition('@')[0]}.npz"
        return np.load(path)["scores"][e9e_seeds[model]] if model in e9e_seeds else None

    for scenario, source, original, ops, rate in plan:
        path = folder / f"{source}_{scenario}.parquet"
        if path.exists():
            continue
        frame, ids, vectors, texts = build(
            compound, original, templates, embedder, ops, rate, seed, "final"
        )
        means = means_of(frame, ids, vectors, first)
        repaired, differs = undo.frame(frame, original, ids, vectors, texts)
        order = np.argsort(original["start"].to_numpy(), kind="stable")
        labels = original["label"].to_numpy()
        rows = []
        for name, model_path in models.items():
            clean, now = saved(source, "clean", name), saved(source, scenario, name)
            if clean is None:
                clean = DriftSense.load(model_path).score(original)
                now = driftsense_scores(model_path, frame, ids, vectors)
            undone = undo.scores(model_path, repaired, differs, clean, ids, vectors) if ids else now
            rows += rows_for(
                fitted[name][0], name, scenario, frame[order], means[order], labels[order],
                clean[order], now[order], undone[order],
            )  # fmt: skip
        pl.DataFrame(rows).write_parquet(path)
        print(f"{scenario} ({differs.mean():.0%} of sessions rescored)", flush=True)


def stage_real(cfg, out: Path) -> None:
    """BGL: every message the trained parser does not know is left out, then scored again."""
    real = cfg["bgl"]
    sessions = pl.read_parquet(real["sessions"]).sort("start")
    val, test = (sessions.filter(pl.col("split") == s) for s in ("val", "test"))
    pairs = [
        undo_new_texts(s, g, {-1: None})
        for s, g in zip(test["template_ids"].to_list(), test["gaps_s"].to_list(), strict=True)
    ]
    undone = test.with_columns(
        pl.Series("template_ids", [p[0] for p in pairs], dtype=pl.List(pl.Int32)),
        pl.Series("gaps_s", [p[1] for p in pairs], dtype=pl.List(pl.Float32)),
        pl.Series("n_lines", [len(p[0]) for p in pairs], dtype=pl.UInt32),
    )
    labels, size, rows = test["label"].to_numpy(), real["window"], []
    for seed in real["seeds"]:
        model = DriftSense.load(real["checkpoint"].format(seed=seed))
        threshold = best_f1_threshold(val["label"].to_numpy(), model.score(val))
        now, back = (model.score(f) >= threshold for f in (test, undone))
        for a in [*range(0, len(labels) - size + 1, size), None]:  # None = the whole period
            w = slice(None) if a is None else slice(a, a + size)
            f1 = [threshold_metrics(labels[w], x[w].astype(float), 0.5)["f1"] for x in (now, back)]
            rows.append(
                {
                    "seed": seed,
                    "window": -1 if a is None else a // size,
                    "anomalies": int(labels[w].sum()),
                    "score": 100 * verdict_change(now[w], back[w]),
                    "f1": f1[0],
                    "f1_undone": f1[1],
                }
            )
    pl.DataFrame(rows).write_parquet(out / "bgl_rows.parquet")


# ---------------------------------------------------------------- report
def prepare(rows: pl.DataFrame, cfg) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """(kept rows, signal matrix with clean limits applied, real F1 loss >= 0)."""
    rows = rows.filter(pl.col("anomalies") >= cfg["min_anomalies"])
    signals = np.column_stack(
        [
            excess(rows[s].to_numpy(), rows[f"limit_{s}"].to_numpy())
            if s in LIMITED
            else rows[s].to_numpy()
            for s in SIGNALS
        ]
    )
    return rows, signals, np.maximum((rows["f1_clean"] - rows["f1"]).to_numpy(), 0.0)


def fit_weights(signals: np.ndarray, loss: np.ndarray) -> np.ndarray:
    return nnls(signals, loss)[0]


def quality(estimate: np.ndarray, loss: np.ndarray, is_loss: bool) -> dict:
    """`is_loss`: the estimate is meant as an F1 loss, so its error can be measured."""
    constant = estimate.min() == estimate.max()
    return {
        "spearman": None if constant else float(spearmanr(estimate, loss)[0]),
        "auroc": 0.5 if constant else float(roc_auc_score(loss > 0.1, estimate)),
        "mae": float(np.abs(np.clip(estimate, 0, 1) - loss).mean()) if is_loss else None,
    }


def stage_report(cfg, out: Path) -> None:
    _, dev_x, dev_y = prepare(pl.read_parquet(out / "dev_rows.parquet"), cfg)
    rows, x, y = prepare(pl.read_parquet(out / "test_rows" / "*.parquet"), cfg)
    weights = fit_weights(dev_x, dev_y)
    k = {s: i for i, s in enumerate(SIGNALS)}
    alarm = (x[:, :3] > 0).any(axis=1).astype(float)  # what the drift monitor says today
    score = x[:, k["verdict_change"]]
    without = [i for s, i in k.items() if s != "verdict_change"]
    estimates = {
        "**Impact score** (undo and compare)": (score, True),
        "Weighted sum of all signals": (x @ weights, True),
        "Weighted sum without undo-and-compare": (
            x[:, without] @ fit_weights(dev_x[:, without], dev_y),
            True,
        ),
        "Drift monitor alarm (yes/no)": (alarm, False),
        "Unknown-line rate": (x[:, k["unknown_rate"]], False),
        "Alert-rate change": (x[:, k["alert_change"]], True),
        "Always 0": (np.zeros_like(y), True),
    }
    covered = ~rows["scenario"].str.contains("merge|order|all_seven").to_numpy()
    table = {
        n: {"all": quality(e, y, r), "covered": quality(e[covered], y[covered], r)}
        for n, (e, r) in estimates.items()
    }
    lines = [
        "# E12 Drift Impact Score (HDFS test split, odd seeds, FINAL word lists)",
        "",
        f"{rows.height} windows of {cfg['window']} sessions with at least {cfg['min_anomalies']} "
        f"anomalies, {rows['model'].n_unique()} models, {rows['scenario'].n_unique()} scenarios. "
        "Windows of the same scenario share sessions, so they are not independent.",
        "",
        "Spearman: does a higher score mean a larger real F1 loss? AUROC: does it find windows "
        "that lost more than 0.10? Error: mean absolute difference to the real loss.",
        "",
        "| Estimate | Spearman | AUROC | Error | Spearman (only new texts) | AUROC | Error |",
        "|---|---|---|---|---|---|---|",
    ]

    def show(v):
        return "-" if v is None else f"{v:.3f}"

    for n, t in table.items():
        cells = [show(t[g][m]) for g in ("all", "covered") for m in ("spearman", "auroc", "mae")]
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Only new texts = without merge, order and all_seven, which the score cannot fully undo.",
        "Weights fitted on validation: "
        + ", ".join(f"{s} {w:.2f}" for s, w in zip(SIGNALS, weights, strict=True))
        + ".",
        "",
        "## Per model",
        "",
        "| Model | Spearman | AUROC | Error | Mean real loss | Mean score / 100 |",
        "|---|---|---|---|---|---|",
    ]
    names, per_model = rows["model"].to_numpy(), {}
    for m in dict.fromkeys(names):
        pick = names == m
        q = per_model[m] = quality(score[pick], y[pick], True)
        lines.append(
            f"| {m} | {show(q['spearman'])} | {show(q['auroc'])} | {show(q['mae'])} | "
            f"{y[pick].mean():.3f} | {score[pick].mean():.3f} |"
        )
    lines += [
        "",
        "## Per scenario (mean over windows and models)",
        "",
        "| Scenario | Real F1 loss | Score / 100 | Monitor alarms | none / low / medium / high |",
        "|---|---|---|---|---|",
    ]
    scenarios, per_scenario = rows["scenario"].to_numpy(), {}
    for n in dict.fromkeys(scenarios):
        p = scenarios == n
        bands = [band(100 * v) for v in score[p]]
        share = [bands.count(b) / len(bands) for b in ("none", "low", "medium", "high")]
        per_scenario[n] = {
            "loss": float(y[p].mean()),
            "score": float(score[p].mean()),
            "alarms": float(alarm[p].mean()),
            "bands": share,
        }
        lines.append(
            f"| {n} | {y[p].mean():.3f} | {score[p].mean():.3f} | {alarm[p].mean():.0%} | "
            + " / ".join(f"{v:.0%}" for v in share)
            + " |"
        )
    lines += ["", "## BGL: real new messages (labels show what really happened)", ""]
    bgl = pl.read_parquet(out / "bgl_rows.parquet")
    parts = bgl.filter((pl.col("window") >= 0) & (pl.col("anomalies") >= cfg["min_anomalies"]))
    gain = (parts["f1_undone"] - parts["f1"]).to_numpy()
    rho = float(spearmanr(parts["score"], gain)[0])
    lines += [
        "| Seed | Impact score | F1 as logged | F1 without the new messages |",
        "|---|---|---|---|",
        *(
            f"| {r['seed']} | {r['score']:.0f} ({band(r['score'])}) | {r['f1']:.3f} "
            f"| {r['f1_undone']:.3f} |"
            for r in bgl.filter(pl.col("window") == -1).to_dicts()
        ),
        "",
        f"In parts of {cfg['bgl']['window']} windows ({parts.height} parts with enough anomalies "
        f"over {parts['seed'].n_unique()} seeds): the new messages lowered F1 in "
        f"{(gain > 0).sum()} and raised it in {(gain < 0).sum()}; Spearman between score and F1 "
        f"loss {rho:.2f}, between score and size of the F1 change "
        f"{float(spearmanr(parts['score'], np.abs(gain))[0]):.2f}.",
    ]
    report = {
        "estimates": table,
        "weights": dict(zip(SIGNALS, weights.tolist(), strict=True)),
        "per_model": per_model,
        "per_scenario": per_scenario,
        "bgl": bgl.to_dicts(),
    }
    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="E12: Drift Impact Score.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("dev", "test", "real", "report"), required=True)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    torch.set_num_threads(cfg["threads"])
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    {"dev": stage_dev, "test": stage_test, "real": stage_real, "report": stage_report}[args.stage](
        cfg, out
    )


if __name__ == "__main__":
    main()
