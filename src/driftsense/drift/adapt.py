"""Phase 6, Step P6.4 (contribution C3, part 2): adapting the model after drift.

When the monitor raises a drift alarm, we hold a small pool of RECENT sessions (after
the change). Four options, from cheapest to most expensive:

    A0  do nothing                 old model, old threshold
    A1  recalibrate only           new conformal threshold from the recent sessions'
                                   scores, treated as normal - NO labels at all
    A2  head-only fine-tuning      an operator labels k recent sessions; only the small
                                   final layer (the "head") is retrained, then A1 again
    A3  full retrain               all training data + every recent session labelled
                                   (the expensive upper bound)
"""

from __future__ import annotations

import copy

import numpy as np
import polars as pl
import torch
from torch import nn

from driftsense.evaluate.conformal import ConformalCalibrator
from driftsense.models.driftsense import DriftSense, SessionBatcher


def conformal_threshold(recent_scores: np.ndarray, alpha: float) -> float:
    """A1 from scores: conformal threshold treating every recent session as normal."""
    return ConformalCalibrator().fit(recent_scores).threshold(alpha)


def shift_threshold(
    recent_scores: np.ndarray, reference_scores: np.ndarray, threshold: float
) -> float:
    """A1-shift from scores: move `threshold` by the change in the median score."""
    return threshold + float(np.median(recent_scores) - np.median(reference_scores))


def recalibrate(model: DriftSense, recent: pl.DataFrame, alpha: float) -> float:
    """A1: conformal threshold from recent, unlabelled sessions (assumed mostly normal)."""
    return conformal_threshold(model.score(recent), alpha)


def recalibrate_shift(
    model: DriftSense, recent: pl.DataFrame, reference_scores: np.ndarray, threshold: float
) -> float:
    """A1-shift (v1.1): move the validation threshold by how far the typical score moved.

    The median score of recent, unlabelled sessions is compared with the median on
    validation. Failures are a few percent of sessions, so the median tracks normal
    traffic. Unlike A1, it keeps the validation-chosen threshold's margin instead of
    forcing a fixed share of alerts. Added after E9 showed threshold-only false alarms.
    """
    return shift_threshold(model.score(recent), reference_scores, threshold)


def label_sample(recent: pl.DataFrame, k: int, seed: int) -> pl.DataFrame:
    """k sessions an operator would label: a random sample of the recent traffic."""
    return recent.sample(n=min(k, recent.height), seed=seed, shuffle=True)


def finetune_head(
    model: DriftSense,
    labelled: pl.DataFrame,
    seed: int = 0,
    epochs: int = 10,
    lr: float = 1e-4,
    batch_size: int = 32,
) -> DriftSense:
    """A2: retrain only the final MLP head on a few labelled sessions (rest frozen)."""
    adapted = copy.deepcopy(model)
    net = adapted.net_
    for name, param in net.named_parameters():
        param.requires_grad = name.startswith("head.")
    data = SessionBatcher(labelled, adapted.table, adapted.arch["max_len"])
    # No class weighting: with a handful of labelled anomalies, up-weighting them makes
    # the head over-fit (P6.4 diagnostic). Small learning rate + few epochs = gentle update.
    optim = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net.train()
    for _ in range(epochs):
        for _, b in data.batches(batch_size, rng):
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(b["rows"], b["gaps"], b["mask"]), b["labels"]
            )
            optim.zero_grad()
            loss.backward()
            optim.step()
    net.eval()
    for param in net.parameters():
        param.requires_grad = True
    return adapted
