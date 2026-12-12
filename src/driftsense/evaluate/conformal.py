"""Phase 6, Step P6.2 (contribution C2): conformal alert thresholds.

Problem: a threshold tuned for "best F1" says nothing about how many false alarms an
operator will get. Too many false alarms -> people ignore the alerts.

Split conformal prediction fixes this with a simple, distribution-free rule:
1. Take n NORMAL sessions the model never trained on (the calibration split).
2. Score them. For a target false-alarm rate alpha, let k = ceil((n + 1) * (1 - alpha)).
3. The threshold tau is the k-th smallest calibration score. Alert if score > tau.

Guarantee: if new normal sessions are exchangeable with the calibration ones ("look like
the same distribution"), then P(a normal session raises an alert) <= alpha.
Under drift that assumption breaks - which is exactly what E3/E4 measure, and what
recalibration (A1 in Phase 6.4) repairs, without needing any labels.

Conformal p-value of a session: p = (1 + #{calibration scores >= its score}) / (n + 1).
A small p-value means "more unusual than almost every normal session I know".
"""

from __future__ import annotations

import math

import numpy as np


class ConformalCalibrator:
    def fit(self, normal_scores: np.ndarray) -> ConformalCalibrator:
        scores = np.asarray(normal_scores, dtype=np.float64)
        if scores.ndim != 1 or len(scores) == 0:
            raise ValueError("need a non-empty 1-D array of calibration scores")
        self.scores_ = np.sort(scores)
        return self

    @property
    def n(self) -> int:
        return len(self.scores_)

    def threshold(self, alpha: float) -> float:
        """Alert if score > threshold(alpha): false-alarm rate <= alpha (exchangeable data)."""
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        k = math.ceil((self.n + 1) * (1 - alpha))
        if k > self.n:  # too few calibration points for this alpha: never alert
            return math.inf
        return float(self.scores_[k - 1])

    def p_values(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=np.float64)
        n_at_least = self.n - np.searchsorted(self.scores_, scores, side="left")
        return (1 + n_at_least) / (self.n + 1)

    def min_alpha(self) -> float:
        """The smallest alpha this calibration set can support: 1 / (n + 1)."""
        return 1 / (self.n + 1)


def false_alarm_rate(normal_scores: np.ndarray, threshold: float) -> float:
    return float(np.mean(np.asarray(normal_scores) > threshold))
