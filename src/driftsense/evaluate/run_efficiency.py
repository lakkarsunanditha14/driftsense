"""Experiment E7: is the ONNX model as accurate and how much faster is it? (P8.1)

Engines: PyTorch FP32 (the trained model), ONNX Runtime FP32 and ONNX Runtime INT8
(dynamic quantisation). For each engine, on the HDFS test split:
    accuracy   PR-AUC, F1 at its own best-F1 validation threshold, and how many alerts
               differ from PyTorch's (same threshold rule for every engine)
    latency    one session at a time, from the session row to the score (what an API call
               costs): p50 / p95 / mean in milliseconds, plus model-only time
    throughput the whole test split in batches of 1024: sessions/s and lines/s
    size       model file on disk; peak extra memory (RSS) while batch scoring

Run:
    uv run python -m driftsense.evaluate.run_efficiency --config configs/e7_efficiency.yaml
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl
import psutil
import torch
import yaml

from driftsense.evaluate.metrics import best_f1_threshold, evaluate
from driftsense.export.onnx_model import OnnxScorer, export_onnx, quantize_int8
from driftsense.models.driftsense import DriftSense, SessionBatcher


class PeakMemory:
    """Samples this process's resident memory in a background thread."""

    def __enter__(self):
        self.proc = psutil.Process()
        self.base = self.peak = self.proc.memory_info().rss
        self.running = True
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def _sample(self):
        while self.running:
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.005)

    def __exit__(self, *exc):
        self.running = False
        self.thread.join()

    @property
    def extra_mb(self) -> float:
        return (self.peak - self.base) / 2**20


def model_only_ms(engine, kind: str, sessions: pl.DataFrame, table) -> list[float]:
    """Time of the network call alone (inputs already built), one session at a time."""
    data = SessionBatcher(sessions, table, 128)
    times = []
    for i in range(len(data)):
        batch = data.batch(np.array([i]))
        start = time.perf_counter()
        if kind == "torch":
            with torch.no_grad():
                engine.net_(batch["rows"], batch["gaps"], batch["mask"])
        else:
            engine.run(batch)
        times.append((time.perf_counter() - start) * 1000)
    return times


def benchmark(name, engine, kind, split, sample, table, warmup) -> dict:
    val, test = split["val"], split["test"]
    threshold = best_f1_threshold(val["label"].to_numpy(), engine.score(val))

    with PeakMemory() as mem:
        start = time.perf_counter()
        scores = engine.score(test)
        seconds = time.perf_counter() - start
    metrics = evaluate(test["label"].to_numpy(), scores, threshold)

    rows = [sample[i : i + 1] for i in range(sample.height)]
    for row in rows[:warmup]:
        engine.score(row)
    latency = []
    for row in rows:
        start = time.perf_counter()
        engine.score(row)
        latency.append((time.perf_counter() - start) * 1000)
    model_ms = model_only_ms(engine, kind, sample, table)

    return {
        "engine": name,
        "pr_auc": metrics["pr_auc"],
        "f1": metrics["f1"],
        "threshold": threshold,
        "alerts": int((scores > threshold).sum()),
        "latency_ms_p50": float(np.percentile(latency, 50)),
        "latency_ms_p95": float(np.percentile(latency, 95)),
        "latency_ms_mean": float(np.mean(latency)),
        "model_only_ms_p50": float(np.percentile(model_ms, 50)),
        "model_only_ms_p95": float(np.percentile(model_ms, 95)),
        "sessions_per_s": test.height / seconds,
        "lines_per_s": float(test["n_lines"].sum()) / seconds,
        "peak_extra_ram_mb": mem.extra_mb,
        "_scores": scores,
    }


def to_markdown(rows: list[dict], sizes: dict, n_latency: int) -> str:
    torch_row = rows[0]
    lines = [
        "# E7 efficiency (HDFS test split, CPU, 4 threads)",
        "",
        f"Latency: {n_latency} random test sessions scored one at a time (session row -> score). "
        "Throughput: all test sessions in batches of 1024.",
        "",
        "| Engine | Size | PR-AUC | F1 | Alerts differing from PyTorch | Latency p50 / p95 (ms) "
        "| Model-only p50 / p95 (ms) | Sessions/s | Lines/s | Peak extra RAM |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        diff = r["alert_diff"]
        lines.append(
            f"| {r['engine']} | {sizes[r['engine']] / 1024:.0f} KB | {r['pr_auc']:.4f} | "
            f"{r['f1']:.4f} | {diff} | {r['latency_ms_p50']:.2f} / {r['latency_ms_p95']:.2f} | "
            f"{r['model_only_ms_p50']:.2f} / {r['model_only_ms_p95']:.2f} | "
            f"{r['sessions_per_s']:,.0f} | {r['lines_per_s']:,.0f} | "
            f"{r['peak_extra_ram_mb']:.0f} MB |"
        )
    best = min(rows, key=lambda r: r["latency_ms_p95"])
    lines += [
        "",
        f"Speed-up of {best['engine']} vs PyTorch: "
        f"{torch_row['latency_ms_p95'] / best['latency_ms_p95']:.1f}x at p95 latency, "
        f"{best['sessions_per_s'] / torch_row['sessions_per_s']:.1f}x in throughput. "
        f"Max |score difference| ONNX FP32 vs PyTorch: {rows[1]['max_abs_diff']:.2e}; "
        f"INT8 vs PyTorch: {rows[2]['max_abs_diff']:.2f} (logit units).",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="E7: efficiency benchmark.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(cfg["threads"])

    model = DriftSense.load(cfg["checkpoint"])
    onnx_dir = Path(cfg["onnx_dir"])
    fp32 = export_onnx(model, onnx_dir / "driftsense_fp32.onnx")
    int8 = quantize_int8(fp32, onnx_dir / "driftsense_int8.onnx")
    np.savez(onnx_dir / "templates.npz", ids=model.table.ids, vectors=model.table.vectors[2:])
    sizes = {
        "pytorch_fp32": Path(cfg["checkpoint"]).stat().st_size,
        "onnx_fp32": fp32.stat().st_size,
        "onnx_int8": int8.stat().st_size,
    }

    sessions = pl.read_parquet(cfg["sessions"])
    split = {s: sessions.filter(pl.col("split") == s) for s in ("val", "test")}
    sample = split["test"].sample(n=cfg["latency_sessions"], seed=cfg["seed"])
    engines = [
        ("pytorch_fp32", model, "torch"),
        ("onnx_fp32", OnnxScorer.from_model(fp32, model, cfg["threads"]), "onnx"),
        ("onnx_int8", OnnxScorer.from_model(int8, model, cfg["threads"]), "onnx"),
    ]
    rows = []
    for name, engine, kind in engines:
        print(f"benchmarking {name} ...")
        rows.append(benchmark(name, engine, kind, split, sample, model.table, cfg["warmup"]))
    reference = rows[0]
    for r in rows:
        ref_alerts = reference["_scores"] > reference["threshold"]
        r["alert_diff"] = int(((r["_scores"] > r["threshold"]) != ref_alerts).sum())
        r["max_abs_diff"] = float(np.abs(r["_scores"] - reference["_scores"]).max())

    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    (out / "results.json").write_text(
        json.dumps({"engines": clean, "size_bytes": sizes}, indent=2), encoding="utf-8"
    )
    markdown = to_markdown(rows, sizes, cfg["latency_sessions"])
    (out / "results.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)


if __name__ == "__main__":
    main()
