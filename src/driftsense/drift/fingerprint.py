"""Drift fingerprint: WHAT changed in the logs, in words an operator can check.

The drift monitor says that something changed. The fingerprint compares one window of
sessions with a reference sample of known-good traffic and reports four kinds of change:

    reworded      a new text that is close in meaning to a known message (MiniLM cosine
                  similarity >= `min_similarity`), with the words that changed
    new_message   a new text that is close to no known message
    frequency     a known message is logged more or less often: its share of the lines is
                  outside the range seen in clean windows, by more than `margin` of that range
    sequence      known messages follow each other in steps that good traffic (almost) never
                  takes: the share of such rare steps is above the clean windows' limit

One change must not be reported as another, so the steps run in this order:
    1. reworded lines are counted as their original message, new messages are left out;
    2. frequency: the most deviating message is named and set aside, the shares of the rest
       are recomputed (one noisy message lowers every other share), and so on;
    3. sequence is compared on the remaining messages, with repeats collapsed.
There is no model and no training; no labels are used.

A first version compared overall Jensen-Shannon divergences. On validation it reported an
order change in 42% of clean windows, because HDFS lines interleave differently as the load
changes (docs/experiments.md, E11).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

TYPES = ("reworded", "new_message", "frequency", "sequence")


def word_diff(old: str, new: str) -> str:
    """The changed words only, e.g. "block -> chunk", "+remote", "-src:"."""
    a, b = old.split(), new.split()
    parts = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        gone, added = " ".join(a[i1:i2]), " ".join(b[j1:j2])
        if tag == "replace":
            parts.append(f"{gone} -> {added}")
        elif tag == "delete":
            parts.append(f"-{gone}")
        elif tag == "insert":
            parts.append(f"+{added}")
    return ", ".join(parts)


def _share(counts: np.ndarray) -> np.ndarray:
    return counts / max(counts.sum(), 1)


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


@dataclass
class Fingerprinter:
    """`templates` and `vectors` describe the known messages (id -> text, id -> MiniLM vector)."""

    templates: dict[int, str]
    vectors: dict[int, np.ndarray]
    min_similarity: float
    margin: float = 0.25  # as in the drift monitor
    min_range: float = 0.005  # clean ranges narrower than this share of lines count as this
    rare_step: float = 1e-4  # a step is rare if the reference takes it less often than this
    min_lines: int = 3  # a new text must appear this often in a window to be reported
    set_aside: bool = True  # step 2 -> 3; switched off only in the ablation
    map_back: bool = True  # step 1; switched off only in the ablation
    sequence_limit: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self.ids_ = np.array(sorted(self.templates))
        self.unit_ = _unit(np.stack([self.vectors[int(i)] for i in self.ids_]))
        self._reference_pairs: dict[frozenset, np.ndarray] = {}

    # ---- counting -------------------------------------------------------------------------
    def _rows(self, sessions: list, mapping: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """(message row, session number) of every line; row -1 = not a known message."""
        lengths = [len(s) for s in sessions]
        flat = np.concatenate([np.asarray(s, dtype=np.int64) for s in sessions])
        for new, known in mapping.items():
            flat[flat == new] = known
        pos = np.minimum(np.searchsorted(self.ids_, flat), len(self.ids_) - 1)
        rows = np.where(self.ids_[pos] == flat, pos, -1)
        return rows, np.repeat(np.arange(len(sessions)), lengths)

    def _pairs(self, rows: np.ndarray, session: np.ndarray, aside: frozenset) -> np.ndarray:
        """Shares of adjacent pairs, without `aside` messages and with repeats collapsed."""
        keep = (rows >= 0) & ~np.isin(rows, list(aside))
        rows, session = rows[keep], session[keep]
        same = session[1:] == session[:-1]
        moved = same & (rows[1:] != rows[:-1])
        k = len(self.ids_)
        return _share(np.bincount(rows[:-1][moved] * k + rows[1:][moved], minlength=k * k))

    # ---- fitting --------------------------------------------------------------------------
    def fit(self, reference: list, clean_windows: list[list]) -> Fingerprinter:
        """`reference` = known-good sessions; it is also cut into windows of the same size."""
        size = len(clean_windows[0])
        ref_windows = [reference[i : i + size] for i in range(0, len(reference) - size + 1, size)]
        self._reference = self._rows(reference, {})
        self._reference_pairs.clear()
        self.clean_counts_ = np.stack(
            [self._counts(self._rows(w, {})[0]) for w in [*ref_windows, *clean_windows]]
        )
        rare = [self._rare_steps(*self._rows(w, {}), frozenset())[0].sum() for w in clean_windows]
        self.sequence_limit = float(max(rare) * (1 + self.margin))
        return self

    def _counts(self, rows: np.ndarray) -> np.ndarray:
        return np.bincount(rows[rows >= 0], minlength=len(self.ids_)).astype(float)

    def _rare_steps(self, rows, session, aside: frozenset) -> tuple[np.ndarray, np.ndarray]:
        """(share now of every pair that is rare in the reference, the reference shares)."""
        if aside not in self._reference_pairs:
            self._reference_pairs[aside] = self._pairs(*self._reference, aside)
        ref, now = self._reference_pairs[aside], self._pairs(rows, session, aside)
        return np.where(ref < self.rare_step, now, 0.0), ref

    def _frequency_changes(self, counts: np.ndarray) -> list[tuple[int, float, float]]:
        """(row, usual share, share now) of every message outside its clean range."""
        keep, changed = np.ones(len(counts), bool), []
        while keep.sum() > 1:
            clean = self.clean_counts_ * keep
            clean = clean / np.maximum(clean.sum(axis=1, keepdims=True), 1)
            now = _share(counts * keep)
            low, high = clean.min(axis=0), clean.max(axis=0)
            outside = np.maximum(low - now, now - high) / np.maximum(high - low, self.min_range)
            outside[~keep] = -1
            top = int(outside.argmax())
            if outside[top] <= self.margin:
                break
            changed.append((top, float(np.median(clean[:, top])), float(now[top])))
            keep[top] = False
        return changed

    # ---- new texts ------------------------------------------------------------------------
    def nearest(self, text: str, vector: np.ndarray) -> tuple[int, float]:
        """(id of the closest known message, its similarity)."""
        similarity = self.unit_ @ _unit(vector[None])[0]
        best = int(similarity.argmax())
        return int(self.ids_[best]), float(similarity[best])

    def known_as(
        self, new_texts: dict[int, str], new_vectors: dict[int, np.ndarray]
    ) -> dict[int, int | None]:
        """New id -> the known message it rewords, or None for a new message."""
        found = {i: self.nearest(text, new_vectors[i]) for i, text in new_texts.items()}
        return {i: known if s >= self.min_similarity else None for i, (known, s) in found.items()}

    # ---- saving, for the live service -----------------------------------------------------
    def save(self, path: Path) -> None:
        """What `fit` learned. Texts and vectors are already in the serving bundle."""
        rows, session = self._reference
        np.savez_compressed(
            path,
            rows=rows.astype(np.int32),
            session=session.astype(np.int32),
            clean_counts=self.clean_counts_,
            sequence_limit=self.sequence_limit,
            min_similarity=self.min_similarity,
        )

    @classmethod
    def load(
        cls, path: Path, templates: dict[int, str], vectors: dict[int, np.ndarray]
    ) -> Fingerprinter:
        with np.load(path) as saved:
            out = cls(dict(templates), vectors, float(saved["min_similarity"]))
            out._reference = saved["rows"].astype(np.int64), saved["session"]
            out.clean_counts_ = saved["clean_counts"]
            out.sequence_limit = float(saved["sequence_limit"])
        return out

    # ---- the fingerprint ------------------------------------------------------------------
    def fingerprint(
        self, sessions: list, new_texts: dict[int, str], new_vectors: dict[int, np.ndarray]
    ) -> dict:
        """What changed in this window. `new_texts` = texts the trained parser cannot match."""
        flat = np.concatenate([np.asarray(s, dtype=np.int64) for s in sessions])
        reworded, unseen, mapping = [], [], {}
        for new_id, count in zip(*np.unique(flat, return_counts=True), strict=True):
            if int(new_id) not in new_texts:
                continue
            text = new_texts[int(new_id)]
            known, similarity = self.nearest(text, new_vectors[int(new_id)])
            entry = {"id": int(new_id), "text": text, "lines": int(count)}
            entry["similarity"] = round(similarity, 3)
            if similarity >= self.min_similarity:
                if self.map_back:
                    mapping[int(new_id)] = known
                old = self.templates[known]
                if count >= self.min_lines:
                    reworded.append(
                        {**entry, "was_id": known, "was": old, "diff": word_diff(old, text)}
                    )
            elif count >= self.min_lines:
                unseen.append(entry)

        rows, session = self._rows(sessions, mapping)
        changed = self._frequency_changes(self._counts(rows))
        aside = frozenset(row for row, _, _ in changed) if self.set_aside else frozenset()
        steps, ref_steps = self._rare_steps(rows, session, aside)
        rare_share = float(steps.sum())

        out = {
            "reworded": sorted(reworded, key=lambda e: -e["lines"]),
            "new_message": sorted(unseen, key=lambda e: -e["lines"]),
            "frequency": [
                {
                    "id": int(self.ids_[row]),
                    "text": self.templates[int(self.ids_[row])],
                    "share_before": round(before, 4),
                    "share_now": round(now, 4),
                }
                for row, before, now in changed
            ],
            "sequence": [],
        }
        if rare_share > self.sequence_limit:
            k = len(self.ids_)
            for cell in np.argsort(-steps, kind="stable")[:3]:
                if steps[cell] == 0:
                    break
                a, b = int(self.ids_[cell // k]), int(self.ids_[cell % k])
                out["sequence"].append(
                    {
                        "ids": [a, b],
                        "first": self.templates[a],
                        "then": self.templates[b],
                        "share_before": round(float(ref_steps[cell]), 5),
                        "share_now": round(float(steps[cell]), 5),
                    }
                )
        out["types"] = [t for t in TYPES if out[t]]
        out["rare_steps"] = {"share": rare_share, "limit": self.sequence_limit}
        return out


def describe(fp: dict) -> list[str]:
    """The fingerprint as short sentences."""
    lines = [f'Reworded ({e["lines"]} lines): "{e["was"]}" [{e["diff"]}]' for e in fp["reworded"]]
    lines += [f'New message ({e["lines"]} lines): "{e["text"]}"' for e in fp["new_message"]]
    for e in fp["frequency"]:
        way = "more" if e["share_now"] > e["share_before"] else "less"
        lines.append(
            f'Logged {way} often: "{e["text"]}" '
            f"({e['share_before']:.1%} -> {e['share_now']:.1%} of lines)"
        )
    for e in fp["sequence"]:
        lines.append(
            f'Order changed: "{e["first"]}" then "{e["then"]}" '
            f"({e['share_before']:.1%} -> {e['share_now']:.1%} of steps)"
        )
    return lines or ["No change found."]
