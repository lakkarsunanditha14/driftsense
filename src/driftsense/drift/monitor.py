"""Phase 6, Step P6.3 (contribution C3, part 1): the drift monitor.

Logs arrive as a stream. Every `window` sessions, the monitor compares the newest window
with a REFERENCE sample of known-good traffic, using three label-free signals:

    unknown_rate   share of lines the trained parser cannot match to any known template
                   (new or reworded messages after a software update)
    mmd            Maximum Mean Discrepancy between the reference and the window, computed
                   on session "meaning" vectors (mean MiniLM vector of the session's lines).
                   0 = same distribution; bigger = the kind of traffic has changed.
    score_ks       Kolmogorov-Smirnov distance between the model's anomaly scores on the
                   window and on the reference: did the model's behaviour shift?

Alarm thresholds are learned on clean validation windows: each signal's largest value on
clean windows, plus a safety margin. A window raises a DRIFT ALARM if any signal is above
its threshold. No labels are needed anywhere.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

SIGNALS = ("unknown_rate", "mmd", "score_ks")


def session_vectors(rows: list[np.ndarray], table: np.ndarray) -> np.ndarray:
    """Mean embedding of each session (rows = lookup-table row of each line)."""
    return np.stack([table[r].mean(axis=0) for r in rows]).astype(np.float32)


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T, 0.0)


def mmd2(x: np.ndarray, y: np.ndarray, bandwidth: float) -> float:
    """Unbiased squared MMD with an RBF kernel."""
    gamma = 1.0 / (2 * bandwidth**2)
    kxx, kyy = np.exp(-gamma * _sq_dists(x, x)), np.exp(-gamma * _sq_dists(y, y))
    kxy = np.exp(-gamma * _sq_dists(x, y))
    n, m = len(x), len(y)
    return float(
        (kxx.sum() - np.trace(kxx)) / (n * (n - 1))
        + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
        - 2 * kxy.mean()
    )


@dataclass
class Window:
    """What the monitor sees of one window of sessions."""

    n_lines: int
    n_unknown: int
    vectors: np.ndarray  # session meaning vectors
    scores: np.ndarray  # model anomaly scores


@dataclass
class DriftMonitor:
    sample_size: int = 300  # sessions per side for MMD (keeps it fast on CPU)
    margin: float = 0.25  # threshold = max on clean windows * (1 + margin)
    seed: int = 0
    thresholds: dict = field(default_factory=dict)

    def fit_reference(self, reference: Window) -> DriftMonitor:
        self.rng_ = np.random.default_rng(self.seed)
        self.ref_vectors_ = self._sample(reference.vectors)
        self.ref_scores_ = reference.scores
        self.ref_unknown_rate_ = reference.n_unknown / max(reference.n_lines, 1)
        d = np.sqrt(_sq_dists(self.ref_vectors_, self.ref_vectors_))
        self.bandwidth_ = float(np.median(d[d > 0])) if np.any(d > 0) else 1.0
        return self

    def _sample(self, vectors: np.ndarray) -> np.ndarray:
        if len(vectors) <= self.sample_size:
            return vectors
        return vectors[self.rng_.choice(len(vectors), self.sample_size, replace=False)]

    def signals(self, window: Window) -> dict[str, float]:
        return {
            "unknown_rate": window.n_unknown / max(window.n_lines, 1),
            "mmd": mmd2(self.ref_vectors_, self._sample(window.vectors), self.bandwidth_),
            "score_ks": float(ks_2samp(self.ref_scores_, window.scores).statistic),
        }

    def fit_thresholds(self, clean_windows: list[Window]) -> DriftMonitor:
        values = [self.signals(w) for w in clean_windows]
        for name in SIGNALS:
            worst = max(v[name] for v in values)
            # unknown_rate is ~0 on clean data: allow at least 0.5% unknown lines
            floor = 0.005 if name == "unknown_rate" else 0.0
            self.thresholds[name] = max(worst * (1 + self.margin), floor)
        return self

    def check(self, window: Window) -> dict:
        values = self.signals(window)
        fired = [name for name in SIGNALS if values[name] > self.thresholds[name]]
        return {**values, "alarm": bool(fired), "fired": fired}

    # ---- saving, for the live service (v1.1) ------------------------------------------
    def save(self, folder: Path, window: int) -> None:
        """Write monitor.json (thresholds, settings) and monitor.npz (the reference)."""
        folder = Path(folder)
        np.savez(
            folder / "monitor.npz",
            ref_vectors=self.ref_vectors_.astype(np.float32),
            ref_scores=np.asarray(self.ref_scores_, dtype=np.float32),
        )
        settings = {
            "window": window,
            "sample_size": self.sample_size,
            "margin": self.margin,
            "seed": self.seed,
            "bandwidth": self.bandwidth_,
            "ref_unknown_rate": self.ref_unknown_rate_,
            "thresholds": self.thresholds,
        }
        (folder / "monitor.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> tuple[DriftMonitor, int]:
        """The saved monitor and its window size (sessions per check)."""
        folder = Path(folder)
        settings = json.loads((folder / "monitor.json").read_text(encoding="utf-8"))
        ref = np.load(folder / "monitor.npz")
        monitor = cls(settings["sample_size"], settings["margin"], settings["seed"])
        monitor.thresholds = settings["thresholds"]
        monitor.rng_ = np.random.default_rng(settings["seed"])
        monitor.ref_vectors_ = ref["ref_vectors"]
        monitor.ref_scores_ = ref["ref_scores"]
        monitor.bandwidth_ = settings["bandwidth"]
        monitor.ref_unknown_rate_ = settings["ref_unknown_rate"]
        return monitor, int(settings["window"])


class LiveDriftMonitor:
    """Collects live session verdicts and checks every `window` of them (v1.1).

    Live verdicts can be provisional (a block that is still open), so a block may be
    counted more than once; the clean replay raises no alarm with this (checked in tests
    and in docs/experiments.md).
    """

    def __init__(self, monitor: DriftMonitor, window: int):
        self.monitor, self.window = monitor, window
        self.buffer: list[tuple[int, int, np.ndarray, float]] = []
        self.checks = 0

    def add(self, n_lines: int, n_unknown: int, vector: np.ndarray, score: float) -> dict | None:
        self.buffer.append((n_lines, n_unknown, vector, score))
        if len(self.buffer) < self.window:
            return None
        lines, unknown, vectors, scores = zip(*self.buffer, strict=True)
        self.buffer = []
        self.checks += 1
        result = self.monitor.check(
            Window(sum(lines), sum(unknown), np.stack(vectors), np.array(scores))
        )
        return {
            "type": "drift",
            "check": self.checks,
            "sessions": self.window,
            **{name: round(float(result[name]), 5) for name in SIGNALS},
            "thresholds": {k: round(float(v), 5) for k, v in self.monitor.thresholds.items()},
            "alarm": result["alarm"],
            "fired": result["fired"],
        }
