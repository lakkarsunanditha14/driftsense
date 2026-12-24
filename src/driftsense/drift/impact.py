"""Drift Impact Score: how much is a change hurting the detector? (0-100, no labels)

The drift monitor raises the same alarm for a harmless rewording and for a change that floods
the operator with false alerts. The impact score separates them by asking the model itself:

    1. take the sessions of one window as they were logged            -> alerts A
    2. undo the new texts: a reworded line gets its original text back (the drift fingerprint
       knows it), a new message is left out                           -> alerts B
    3. score = 100 x (1 - F1 between A and B)

0 means the new texts changed no verdict. 40 means the two sets of alerts agree with an F1 of
only 0.60, which is the F1 the detector loses if it was right before the change.

Both passes see the same sessions, so normal ups and downs of the traffic cancel out. No model
is trained and no weight is fitted; the cost is one more scoring pass over the sessions that
contain new texts.

What it cannot see: merged messages and changes of order or frequency. They bring no new text,
so there is nothing to undo; the fingerprint reports them as `not_covered`. It also assumes
that new messages are harmless: if one announces a real failure, the alert it causes is right.
"""

from __future__ import annotations

import numpy as np

BANDS = ((30, "high"), (10, "medium"), (3, "low"), (0, "none"))  # F1 points; fixed, not fitted
NOT_COVERED = ("frequency", "sequence")  # fingerprint types without a new text


def undo_new_texts(ids: list, gaps: list, known_as: dict[int, int | None]) -> tuple[list, list]:
    """One session with every new text replaced by its known message, or left out (None).

    The time gap of a line that is left out moves to the next line. A session made only of
    new messages stays as it is.
    """
    new_ids, new_gaps, carry = [], [], 0.0
    for t, g in zip(ids, gaps, strict=True):
        known = known_as.get(t, t)
        if known is None:
            carry += g
            continue
        new_ids.append(known)
        new_gaps.append(g + carry if len(new_ids) > 1 else 0.0)
        carry = 0.0
    return (new_ids, new_gaps) if new_ids else (list(ids), list(gaps))


def verdict_change(alerts: np.ndarray, alerts_undone: np.ndarray) -> float:
    """1 - F1 between two sets of alerts (0 if neither has any)."""
    total = int(alerts.sum()) + int(alerts_undone.sum())
    return 1 - 2 * int((alerts & alerts_undone).sum()) / total if total else 0.0


def band(score: float) -> str:
    return next(name for start, name in BANDS if score >= start)


def drift_impact(alerts: np.ndarray, alerts_undone: np.ndarray, types: list[str] = ()) -> dict:
    """The score with the numbers behind it. `types` = what the fingerprint reported."""
    score = 100 * verdict_change(alerts, alerts_undone)
    return {
        "score": round(score, 1),
        "band": band(score),
        "alerts": int(alerts.sum()),
        "caused_by_new_texts": int((alerts & ~alerts_undone).sum()),
        "hidden_by_new_texts": int((~alerts & alerts_undone).sum()),
        "not_covered": [t for t in types if t in NOT_COVERED],
    }
