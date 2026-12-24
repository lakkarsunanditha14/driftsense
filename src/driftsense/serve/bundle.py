"""P8.2: build the serving bundle - everything the API needs, in one folder.

    model.onnx       DriftSense, ONNX FP32 (E7: identical to PyTorch, 2x faster per call)
    templates.json   template id -> template text (rebuilds the Drain parser exactly)
    vectors.npz      MiniLM vector of every template (the lookup table, outside the graph)
    calibration.json alert threshold (best F1 on validation, as in every experiment),
                     sorted calibration-normal scores (conformal p-values, C2) and the
                     conformal threshold at the configured alpha
    monitor.json/.npz the drift monitor (C3, v1.1): reference = first 40% of validation
                     (time order), alarm thresholds from clean windows of the next 30%
    fingerprint.npz  the drift fingerprint (E11), fitted on the same reference and windows

Run:
    uv run python -m driftsense.serve.bundle --config configs/serve.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from driftsense.drift.fingerprint import Fingerprinter
from driftsense.drift.monitor import DriftMonitor, Window
from driftsense.evaluate.conformal import ConformalCalibrator
from driftsense.evaluate.metrics import best_f1_threshold
from driftsense.evaluate.run_monitor import session_means
from driftsense.export.onnx_model import OnnxScorer, export_onnx
from driftsense.models.driftsense import DriftSense


def build_bundle(cfg: dict) -> dict:
    out = Path(cfg["bundle_dir"])
    out.mkdir(parents=True, exist_ok=True)
    model = DriftSense.load(cfg["checkpoint"])
    onnx_path = export_onnx(model, out / "model.onnx")
    np.savez(out / "vectors.npz", ids=model.table.ids, vectors=model.table.vectors[2:])
    templates = json.loads(Path(cfg["templates"]).read_text(encoding="utf-8"))
    (out / "templates.json").write_text(
        json.dumps({k: v["template"] for k, v in templates.items()}, indent=2), encoding="utf-8"
    )

    scorer = OnnxScorer.from_model(onnx_path, model)
    sessions = pl.read_parquet(cfg["sessions"])
    val = sessions.filter(pl.col("split") == "val")
    calib = sessions.filter((pl.col("split") == "calib") & (pl.col("label") == 0))
    calib_scores = np.sort(scorer.score(calib)).astype(float)
    calibrator = ConformalCalibrator().fit(calib_scores)
    alpha = cfg["conformal_alpha"]
    calibration = {
        "alert_threshold": float(best_f1_threshold(val["label"].to_numpy(), scorer.score(val))),
        "alert_rule": "best F1 on the validation split",
        "conformal_alpha": alpha,
        "conformal_threshold": calibrator.threshold(alpha),
        "max_len": model.arch["max_len"],
        "calibration_scores": calib_scores.round(5).tolist(),
    }
    (out / "calibration.json").write_text(json.dumps(calibration), encoding="utf-8")
    monitor = fit_monitor(model, scorer, val, cfg)
    monitor.save(out, cfg["monitor_window"])
    fit_fingerprint(model, {int(k): v["template"] for k, v in templates.items()}, val, cfg).save(
        out / "fingerprint.npz"
    )
    if Path(cfg["embedding_cache"]).exists():  # lets the API embed known texts offline
        shutil.copy(cfg["embedding_cache"], out / "minilm_cache.npz")
    return {k: v for k, v in calibration.items() if k != "calibration_scores"} | {
        "templates": len(templates),
        "calibration_sessions": len(calib_scores),
        "monitor_thresholds": monitor.thresholds,
    }


def fit_monitor(model: DriftSense, scorer, val: pl.DataFrame, cfg: dict) -> DriftMonitor:
    """The P6.3 recipe on validation, with the window size used live."""
    val = val.sort("start")
    n_ref = int(val.height * cfg["monitor_reference_share"])
    n_tune = int(val.height * cfg["monitor_tuning_share"])
    size = cfg["monitor_window"]

    def window(part: pl.DataFrame) -> Window:
        return Window(int(part["n_lines"].sum()), 0, session_means(part, model), scorer.score(part))

    tuning = val.slice(n_ref, n_tune)
    monitor = DriftMonitor(seed=0).fit_reference(window(val.slice(0, n_ref)))
    return monitor.fit_thresholds(
        [window(tuning.slice(i, size)) for i in range(0, tuning.height - size + 1, size)]
    )


def fit_fingerprint(
    model: DriftSense, templates: dict[int, str], val: pl.DataFrame, cfg: dict
) -> Fingerprinter:
    """Same split as the monitor; the similarity limit is the one chosen on validation (E11)."""
    sessions = val.sort("start")["template_ids"].to_list()
    n_ref = int(len(sessions) * cfg["monitor_reference_share"])
    tuning = sessions[n_ref : n_ref + int(len(sessions) * cfg["monitor_tuning_share"])]
    size = cfg["monitor_window"]
    limits = json.loads(Path(cfg["fingerprint_settings"]).read_text(encoding="utf-8"))
    vectors = dict(zip(model.table.ids.tolist(), model.table.vectors[2:], strict=True))
    return Fingerprinter(templates, vectors, limits["similarity_limits"]["minilm"]).fit(
        sessions[:n_ref],
        [tuning[i : i + size] for i in range(0, len(tuning) - size + 1, size)],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the DriftSense serving bundle.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    print(json.dumps(build_bundle(cfg), indent=2))


if __name__ == "__main__":
    main()
