"""Phase 6, Step P6.5 (contribution C4): line-level explanations, tested for faithfulness.

When DriftSense raises an alert, an operator asks "WHICH lines made it suspicious?".
Two ways to answer:

    attention   the attention-pooling weights alpha_i (free: computed in the same pass)
    occlusion   remove line i, re-score the session; importance = how much the score
                drops (slower: one extra pass per line, but it measures the effect directly)

An explanation is only useful if it is TRUE. Faithfulness test (E6): remove the k lines an
explanation ranks highest and measure the score drop; compare with removing k random lines.
A faithful explanation causes a much larger drop than random. We report that gap.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from driftsense.models.driftsense import DriftSense


def remove_lines(session: dict, positions) -> dict:
    """Session without the given line positions. The time gap of a removed line is added
    to the next kept line, so gaps still mean 'time since the previous kept line'."""
    drop = set(int(p) for p in positions)
    ids, gaps, carry = [], [], 0.0
    for i, (t, g) in enumerate(zip(session["template_ids"], session["gaps_s"], strict=True)):
        if i in drop:
            carry += g
            continue
        ids.append(t)
        gaps.append(0.0 if not ids[:-1] else g + carry)
        carry = 0.0
    return {"template_ids": ids, "gaps_s": gaps, "n_lines": len(ids)}


def to_frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "template_ids": [r["template_ids"] for r in rows],
            "gaps_s": [r["gaps_s"] for r in rows],
            "n_lines": [r["n_lines"] for r in rows],
            "label": [0] * len(rows),  # unused when scoring
        },
        schema_overrides={"template_ids": pl.List(pl.Int32), "gaps_s": pl.List(pl.Float32)},
    )


def occlusion(model: DriftSense, sessions: list[dict]) -> list[np.ndarray]:
    """Importance of each line = score(full session) - score(session without that line)."""
    variants = []
    for s in sessions:
        variants.append(s)
        variants.extend(remove_lines(s, [i]) for i in range(len(s["template_ids"])))
    scores = model.score(to_frame(variants))
    out, pos = [], 0
    for s in sessions:
        n = len(s["template_ids"])
        full = scores[pos]
        out.append(full - scores[pos + 1 : pos + 1 + n])
        pos += 1 + n
    return out


def attention(model: DriftSense, sessions: list[dict]) -> list[np.ndarray]:
    return model.attention(to_frame(sessions))


def top_k(importance: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-importance, kind="stable")[:k]


def explain(model: DriftSense, session: dict, templates: dict[int, str], k: int = 3) -> list:
    """Human-readable explanation of one session: its k most important lines."""
    importance = occlusion(model, [session])[0]
    return [
        {
            "position": int(i),
            "template": templates.get(int(session["template_ids"][i]), "<unknown message>"),
            "score_drop_if_removed": float(importance[i]),
        }
        for i in top_k(importance, k)
    ]
