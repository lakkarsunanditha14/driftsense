"""P8.2: the scoring service behind the API (no web code here, so it is easy to test).

raw log lines -> header split (HDFS format, optional) -> masking -> Drain match
    -> known template id, or a NEW template learned on the fly (its text is embedded with
       MiniLM, so a reworded message lands near its old meaning: drift robustness, C1)
    -> ONNX model -> score, alert, conformal p-value, attention per line (C4)
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from driftsense.data.drain import Drain
from driftsense.data.parse import MASKS
from driftsense.drift.fingerprint import Fingerprinter
from driftsense.drift.monitor import DriftMonitor
from driftsense.evaluate.conformal import ConformalCalibrator
from driftsense.export.onnx_model import OnnxScorer
from driftsense.models.driftsense import SessionBatcher, TemplateTable

HDFS_HEADER = re.compile(
    r"^(?P<date>\d{6}) (?P<time>\d{6}) (?P<pid>\d+) (?P<level>\w+) (?P<component>[^:]+): "
    r"(?P<content>.*)$"
)
_MASKS = [(re.compile(p), token) for p, token in MASKS]
NEW_ID_START = 1_000_000  # ids of templates learned while serving
MAX_NEW_TEMPLATES = 10_000  # memory guard


def mask(text: str) -> str:
    for pattern, token in _MASKS:
        text = pattern.sub(token, text)
    return text


@dataclass
class ParsedLine:
    raw: str
    content: str
    timestamp: datetime | None
    template_id: int
    template: str
    is_new: bool


class DriftSenseService:
    def __init__(self, bundle_dir: Path, embedder=None, threads: int = 4):
        bundle_dir = Path(bundle_dir)
        self.templates: dict[int, str] = {
            int(k): v
            for k, v in json.loads(
                (bundle_dir / "templates.json").read_text(encoding="utf-8")
            ).items()
        }
        self.drain = Drain(depth=4, sim_th=0.5)
        for template_id in sorted(self.templates):
            cluster = self.drain.add_template(self.templates[template_id])
            if cluster.cluster_id != template_id:
                raise ValueError("templates.json ids must be 1..n in order")
        self.n_trained = len(self.templates)
        vectors = np.load(bundle_dir / "vectors.npz")
        cal = json.loads((bundle_dir / "calibration.json").read_text(encoding="utf-8"))
        self.scorer = OnnxScorer(
            bundle_dir / "model.onnx",
            TemplateTable(vectors["ids"], vectors["vectors"]),
            cal["max_len"],
            threads,
        )
        self.threshold = float(cal["alert_threshold"])
        self.alert_rule = cal["alert_rule"]
        self.conformal_alpha = cal["conformal_alpha"]
        self.conformal_threshold = cal["conformal_threshold"]
        self.calibrator = ConformalCalibrator().fit(np.array(cal["calibration_scores"]))
        self.embedder = embedder
        # drift monitor (C3, v1.1); bundles built before v1.1 have none
        self.monitor, self.monitor_window = (
            DriftMonitor.load(bundle_dir) if (bundle_dir / "monitor.json").exists() else (None, 0)
        )
        # drift fingerprint and impact score; they need MiniLM to compare new texts
        path = bundle_dir / "fingerprint.npz"
        self.fingerprinter = (
            Fingerprinter.load(
                path,
                self.templates,
                dict(zip(vectors["ids"].tolist(), vectors["vectors"], strict=True)),
            )
            if path.exists() and embedder is not None
            else None
        )
        self.new_texts: dict[str, int] = {}  # masked text -> learned template id
        self._lock = threading.Lock()

    # ---- parsing ------------------------------------------------------------------------
    def _template_for(self, masked: str) -> tuple[int, str, bool]:
        cluster = self.drain.match(masked)
        if cluster is not None:
            return cluster.cluster_id, cluster.template, False
        with self._lock:
            if masked in self.new_texts:
                return self.new_texts[masked], masked, True
            if self.embedder is None or len(self.new_texts) >= MAX_NEW_TEMPLATES:
                return -1, masked, True  # UNKNOWN: the model's learned unk vector
            new_id = NEW_ID_START + len(self.new_texts)
            vector = self.embedder.embed([masked])
            self.scorer.extend_templates(np.array([new_id]), vector)
            self.new_texts[masked] = new_id
            self.templates[new_id] = masked
            return new_id, masked, True

    def parse(self, lines: list[str]) -> list[ParsedLine]:
        out = []
        for raw in lines:
            raw = raw.rstrip("\r\n")
            header = HDFS_HEADER.match(raw)
            content, stamp = raw, None
            if header:
                content = header["content"]
                stamp = datetime.strptime(header["date"] + header["time"], "%y%m%d%H%M%S")
            template_id, template, is_new = self._template_for(mask(content))
            out.append(ParsedLine(raw, content, stamp, template_id, template, is_new))
        return out

    # ---- scoring ------------------------------------------------------------------------
    def score(self, lines: list[str], gaps_s: list[float] | None = None, top_k: int = 3) -> dict:
        if not lines:
            raise ValueError("a session needs at least one log line")
        parsed = self.parse(lines)
        if gaps_s is None:
            stamps = [p.timestamp for p in parsed]
            if all(s is not None for s in stamps):
                gaps_s = [0.0] + [
                    max(0.0, (b - a).total_seconds())
                    for a, b in zip(stamps, stamps[1:], strict=False)
                ]
            else:
                gaps_s = [0.0] * len(parsed)
        if len(gaps_s) != len(parsed):
            raise ValueError("gaps_s must have one value per line")
        session = pl.DataFrame(
            {
                "template_ids": [[p.template_id for p in parsed]],
                "gaps_s": [[float(g) for g in gaps_s]],
                "n_lines": [len(parsed)],
                "label": [0],
            },
            schema_overrides={"template_ids": pl.List(pl.Int32), "gaps_s": pl.List(pl.Float32)},
        )
        batch = SessionBatcher(session, self.scorer.table, self.scorer.max_len).batch(np.array([0]))
        logit, alpha = self.scorer.run(batch)
        score = float(logit[0])
        attention = alpha[0][: min(len(parsed), self.scorer.max_len)].tolist()
        attention += [0.0] * (len(parsed) - len(attention))  # lines beyond max_len
        line_info = [
            {
                "position": i,
                "text": p.content,
                "template_id": p.template_id,
                "template": p.template,
                "is_new_template": p.is_new,
                "attention": round(float(a), 5),
            }
            for i, (p, a) in enumerate(zip(parsed, attention, strict=True))
        ]
        top = sorted(line_info, key=lambda r: -r["attention"])[:top_k]
        return {
            "score": score,
            "probability": float(1 / (1 + np.exp(-score))),
            "alert": score > self.threshold,
            "threshold": self.threshold,
            "p_value": float(self.calibrator.p_values(np.array([score]))[0]),
            "n_lines": len(parsed),
            "n_new_templates": sum(p.is_new for p in parsed),
            "truncated": len(parsed) > self.scorer.max_len,
            "top_lines": top,
            "lines": line_info,
            "gaps_s": [float(g) for g in gaps_s],
        }

    def template_vector(self, template_id: int) -> np.ndarray:
        table = self.scorer.table
        return table.vectors[table.rows(np.array([template_id]))[0]]

    def session_vector(self, template_ids: list[int]) -> np.ndarray:
        """Mean MiniLM vector of a session's lines: what the drift monitor compares."""
        table = self.scorer.table
        return table.vectors[table.rows(np.array(template_ids))].mean(axis=0)

    def info(self) -> dict:
        return {
            "templates_trained": self.n_trained,
            "templates_learned_online": len(self.new_texts),
            "alert_threshold": self.threshold,
            "alert_rule": self.alert_rule,
            "conformal_alpha": self.conformal_alpha,
            "conformal_threshold": self.conformal_threshold,
            "calibration_sessions": self.calibrator.n,
            "max_lines_per_session": self.scorer.max_len,
            "semantic_embedder": self.embedder is not None,
            "drift_monitor": self.monitor is not None,
            "drift_window": self.monitor_window,
            "drift_explanation": self.fingerprinter is not None,
        }
