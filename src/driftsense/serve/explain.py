"""Live drift explanation: WHAT changed (fingerprint, E11) and how many alerts depend on
it (Drift Impact Score, E12: a label-free drift impact proxy, not a measurement of lost F1).

One `DriftExplainer` belongs to one stream. It collects the same verdicts as the live drift
monitor. At every monitor check it
    - fingerprints the sessions since the last check,
    - scores those with new texts again, with the new texts undone, and
    - reports the impact score over the last `IMPACT_SESSIONS` verdicts. E12 tested the score on
      windows of that size; one check (300 sessions) holds too few alerts for a stable number.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import polars as pl

from driftsense.drift.fingerprint import TYPES
from driftsense.drift.impact import drift_impact, undo_new_texts

IMPACT_SESSIONS = 1500  # as in E12
MIN_ALERTS = 10  # as in E12: with fewer (or no) alerts there is too little to compare
TOP = 3  # entries sent per kind of change


class DriftExplainer:
    def __init__(self, service):
        self.service = service
        self.window: list[tuple[list[int], list[float], float]] = []
        self.alerts: deque[tuple[bool, bool]] = deque(maxlen=IMPACT_SESSIONS)

    def add(self, ids: list[int], gaps: list[float], score: float) -> None:
        self.window.append((ids, gaps, score))

    def report(self) -> dict:
        """{"changes", "impact"} for the sessions added since the last report."""
        service, printer = self.service, self.service.fingerprinter
        sessions = [ids for ids, _, _ in self.window]
        new_ids = sorted({i for ids in sessions for i in ids if i not in printer.templates})
        texts = {i: service.templates[i] for i in new_ids}
        vectors = {i: service.template_vector(i) for i in new_ids}
        changes = printer.fingerprint(sessions, texts, vectors)
        known_as = printer.known_as(texts, vectors)

        now = np.array([score for _, _, score in self.window])
        undone = now.copy()
        hit = [k for k, ids in enumerate(sessions) if any(i in texts for i in ids)]
        if hit:
            pairs = [undo_new_texts(*self.window[k][:2], known_as) for k in hit]
            frame = pl.DataFrame(
                {
                    "template_ids": [p[0] for p in pairs],
                    "gaps_s": [p[1] for p in pairs],
                    "n_lines": [len(p[0]) for p in pairs],
                    "label": [0] * len(pairs),
                },
                schema_overrides={"template_ids": pl.List(pl.Int32), "gaps_s": pl.List(pl.Float32)},
            )
            undone[hit] = service.scorer.score(frame)
        self.window = []
        limit = service.threshold
        self.alerts.extend(zip((now > limit).tolist(), (undone > limit).tolist(), strict=True))

        a, b = (np.array(side, dtype=bool) for side in zip(*self.alerts, strict=True))
        impact = drift_impact(a, b, changes["types"])
        impact["sessions"] = len(self.alerts)
        impact["few_alerts"] = max(int(a.sum()), int(b.sum())) < MIN_ALERTS
        return {
            "changes": {
                "types": changes["types"],
                **{t: changes[t][:TOP] for t in TYPES},
                "counts": {t: len(changes[t]) for t in TYPES},
            },
            "impact": impact,
        }
