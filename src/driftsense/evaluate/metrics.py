"""Phase 4, Step P4.4: metrics, threshold selection and bootstrap confidence intervals.

Protocol (fixed for EVERY model in the project):
1. The model outputs an anomaly score per session (higher = more anomalous).
2. The alert threshold is chosen on the VALIDATION split (the one that maximises F1).
3. That frozen threshold is applied to the TEST split. Test labels are never used to
   choose anything.
4. Threshold-free metrics (PR-AUC, ROC-AUC) are reported too. PR-AUC is the primary
   metric because anomalies are rare (about 1.5% of test sessions).
5. A bootstrap (resample test sessions with replacement, 1,000 times) gives 95%
   confidence intervals, so we can tell real improvements from luck.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Threshold that maximises F1 on the given (validation) data."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    # precision/recall have one more element than thresholds; drop the last point.
    return float(thresholds[int(np.argmax(f1[:-1]))])


def threshold_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    tp = int(np.sum(predicted & (y_true == 1)))
    fp = int(np.sum(predicted & (y_true == 0)))
    fn = int(np.sum(~predicted & (y_true == 1)))
    tn = int(np.sum(~predicted & (y_true == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    false_alarm_rate = fp / (fp + tn) if fp + tn else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarm_rate": false_alarm_rate,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def evaluate(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """All metrics for one model on one split, at a fixed threshold."""
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "threshold": float(threshold),
        **threshold_metrics(y_true, scores, threshold),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    n_resamples: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """95% bootstrap confidence intervals for PR-AUC and F1 on the test split."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pr_aucs, f1s = [], []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        y, s = y_true[idx], scores[idx]
        if y.min() == y.max():  # a resample with only one class has no PR-AUC
            continue
        pr_aucs.append(average_precision_score(y, s))
        f1s.append(threshold_metrics(y, s, threshold)["f1"])
    low, high = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "pr_auc_ci": [float(np.percentile(pr_aucs, low)), float(np.percentile(pr_aucs, high))],
        "f1_ci": [float(np.percentile(f1s, low)), float(np.percentile(f1s, high))],
        "n_resamples": len(pr_aucs),
    }
