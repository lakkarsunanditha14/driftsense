"""P8.2: build the serving bundle - everything the API needs, in one folder.

    model.onnx       DriftSense, ONNX FP32 (E7: identical to PyTorch, 2x faster per call)
    templates.json   template id -> template text (rebuilds the Drain parser exactly)
    vectors.npz      MiniLM vector of every template (the lookup table, outside the graph)
    calibration.json alert threshold (best F1 on validation, as in every experiment),
                     sorted calibration-normal scores (conformal p-values, C2) and the
                     conformal threshold at the configured alpha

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

from driftsense.evaluate.conformal import ConformalCalibrator
from driftsense.evaluate.metrics import best_f1_threshold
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
    if Path(cfg["embedding_cache"]).exists():  # lets the API embed known texts offline
        shutil.copy(cfg["embedding_cache"], out / "minilm_cache.npz")
    return {k: v for k, v in calibration.items() if k != "calibration_scores"} | {
        "templates": len(templates),
        "calibration_sessions": len(calib_scores),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the DriftSense serving bundle.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    print(json.dumps(build_bundle(cfg), indent=2))


if __name__ == "__main__":
    main()
