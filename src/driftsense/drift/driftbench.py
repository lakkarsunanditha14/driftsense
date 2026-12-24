"""Phase 6, Step P6.1 (contribution C1): DriftBench, seeded "software update" mutations.

Real systems change their log messages over time: a developer rewords a message, adds a
word, splits one message into two variants, or adds a brand-new message. Models trained
on last month's logs then see text they never saw. DriftBench simulates this on the TEST
split only (training never sees it), so we can measure how much each model degrades.

`rate` is the share of LOG LINES affected (like LogRobust's injection ratio): every
template gets one fixed new wording, and each of its lines uses it with probability `rate`
(a partial rollout: some machines run the new version, some the old). For `unseen` it is
the share of sessions that get a new message, for `order` the swap probability.

Operators:

    insert   add a word            "Receiving block <BLK>"  -> "Receiving data block <BLK>"
    delete   remove a word         "Deleting block <BLK> file" -> "Deleting <BLK> file"
    synonym  replace a word        "Served block"  -> "Sent block"   (fixed SYNONYMS list)
    split    a template appears in two new variants (word added / word replaced)
    merge    a template is replaced by its most similar other template
    unseen   a brand-new benign message is inserted into a fraction of sessions
    order    adjacent lines are swapped with probability `rate`

Labels never change: these are benign changes, so a robust model should keep its scores.

Every mutated template gets a NEW id (>= NEW_ID_BASE) and its new text. Each model then
sees the change the way it would in production, through `resolve`: the trained parser
tries to match the new text; if it matches a known template the line gets that id,
otherwise the line is UNKNOWN (-1) for ID-based models (counts, DeepLog), while
DriftSense keeps the new text and embeds it with MiniLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import polars as pl

from driftsense.data.drain import Drain

DRIFTBENCH_VERSION = "1.2"
NEW_ID_BASE = 1000  # mutated templates: 1000 + original id
UNSEEN_ID_BASE = 2000  # brand-new messages: 2000 + k
SPLIT_ID_BASE = 3000  # second variant of a split template: 3000 + original id
UNKNOWN_ID = -1
OPERATORS = ("insert", "delete", "synonym", "split", "merge", "unseen", "order")
# v1.2: a change in HOW OFTEN messages are logged. Kept out of OPERATORS so that the E2 / E9 /
# P6 experiments keep their original seven cases. `rate` = share of the two chosen messages'
# lines that are repeated / no longer logged.
FREQUENCY = "frequency"

INSERT_WORDS = ("data", "remote", "local", "new", "async", "pending")
SYNONYMS = {
    "receiving": "getting",
    "received": "got",
    "block": "chunk",
    "size": "length",
    "served": "sent",
    "transmitted": "sent",
    "deleting": "removing",
    "delete": "remove",
    "exception": "error",
    "starting": "launching",
    "thread": "worker",
    "transfer": "copy",
    "replicate": "duplicate",
    "verification": "validation",
    "succeeded": "passed",
    "added": "inserted",
    "updated": "refreshed",
    "request": "call",
    "redundant": "duplicate",
    "empty": "blank",
    "packet": "frame",
    "unexpected": "unforeseen",
    "error": "fault",
    "trying": "attempting",
    "changing": "modifying",
    "failed": "unable",
}
UNSEEN_MESSAGES = (
    "Checksum verified for block <BLK>",
    "Heartbeat sent to namenode <IP>",
    "Block report processed for <BLK> in <NUM> ms",
    "Cache refreshed for volume <PATH>",
    "Scanner started verification of <BLK>",
)


# DEV vocabulary (v1.2): a second, disjoint set of replacement words, inserted words and
# new messages. Model selection and any weight fitting use ONLY this vocabulary; the test
# scenarios use the original ("final") one. Without this, validation-based selection would
# be tuned on exactly the perturbations it is later scored on (only the random seed differs).
DEV_INSERT_WORDS = ("extra", "internal", "primary", "backup", "active", "queued")
DEV_SYNONYMS = {
    "receiving": "accepting",
    "received": "obtained",
    "block": "segment",
    "size": "extent",
    "served": "delivered",
    "transmitted": "relayed",
    "deleting": "erasing",
    "delete": "erase",
    "exception": "anomaly",
    "starting": "initiating",
    "thread": "task",
    "transfer": "move",
    "replicate": "mirror",
    "verification": "check",
    "succeeded": "completed",
    "added": "appended",
    "updated": "modified",
    "request": "query",
    "redundant": "superfluous",
    "empty": "vacant",
    "packet": "datagram",
    "unexpected": "surprising",
    "error": "problem",
    "trying": "seeking",
    "changing": "altering",
    "failed": "broke",
}
DEV_UNSEEN_MESSAGES = (
    "Lease renewed for client <IP> on <PATH>",
    "Disk usage report written for volume <PATH>",
    "Metrics flushed after <NUM> ms",
    "Balancer moved <NUM> bytes to node <IP>",
    "Snapshot created for directory <PATH>",
)


@dataclass(frozen=True)
class Vocab:
    insert_words: tuple[str, ...]
    synonyms: dict[str, str]
    unseen_messages: tuple[str, ...]


VOCABS = {
    "final": Vocab(INSERT_WORDS, SYNONYMS, UNSEEN_MESSAGES),
    "dev": Vocab(DEV_INSERT_WORDS, DEV_SYNONYMS, DEV_UNSEEN_MESSAGES),
}


def _is_word(token: str) -> bool:
    return token.isalpha()


# ---------------------------------------------------------------- text operators
def insert_word(template: str, rng: np.random.Generator, vocab: Vocab | None = None) -> str:
    words = (vocab or VOCABS["final"]).insert_words
    tokens = template.split()
    pos = int(rng.integers(0, len(tokens) + 1))
    return " ".join([*tokens[:pos], str(rng.choice(words)), *tokens[pos:]])


def delete_word(template: str, rng: np.random.Generator, vocab: Vocab | None = None) -> str | None:
    tokens = template.split()
    candidates = [i for i, t in enumerate(tokens) if _is_word(t)]
    if len(tokens) < 3 or not candidates:
        return None
    pos = int(rng.choice(candidates))
    return " ".join(tokens[:pos] + tokens[pos + 1 :])


def replace_synonym(
    template: str, rng: np.random.Generator, vocab: Vocab | None = None
) -> str | None:
    synonyms = (vocab or VOCABS["final"]).synonyms
    tokens = template.split()
    candidates = [i for i, t in enumerate(tokens) if t.lower() in synonyms]
    if not candidates:
        return None
    pos = int(rng.choice(candidates))
    new = synonyms[tokens[pos].lower()]
    tokens[pos] = new.capitalize() if tokens[pos][0].isupper() else new
    return " ".join(tokens)


TEXT_OPERATORS = {"insert": insert_word, "delete": delete_word, "synonym": replace_synonym}


def _words(template: str) -> set[str]:
    return set(re.findall(r"[a-z]+", template.lower()))


def most_similar(template_id: int, templates: dict[int, str]) -> int:
    """Another template with the highest word overlap (Jaccard); used by `merge`."""
    mine = _words(templates[template_id])
    best, best_score = template_id, -1.0
    for other, text in sorted(templates.items()):
        if other == template_id:
            continue
        words = _words(text)
        score = len(mine & words) / max(len(mine | words), 1)
        if score > best_score:
            best, best_score = other, score
    return best


def pick_frequency_templates(seqs, templates, rng, min_share: float = 0.01) -> tuple[int, int]:
    """Two different common templates (at least `min_share` of all lines)."""
    ids, counts = np.unique([t for s in seqs for t in s], return_counts=True)
    share = dict(zip(ids.tolist(), (counts / counts.sum()).tolist(), strict=True))
    common = sorted(t for t in share if t in templates and share[t] >= min_share)
    if len(common) < 2:
        raise ValueError("the frequency operator needs two common templates")
    noisier, quieter = rng.choice(common, 2, replace=False)
    return int(noisier), int(quieter)


# ---------------------------------------------------------------- session mutation
def mutate(
    sessions: pl.DataFrame,
    templates: dict[int, str],
    operator: str,
    rate: float | np.ndarray,
    seed: int = 0,
    vocab: str = "final",
    id_shift: int = 0,
) -> tuple[pl.DataFrame, dict[int, str], dict]:
    """Apply one DriftBench operator to (test) sessions.

    `vocab` picks the word lists: "final" (test scenarios, the default, unchanged since
    v1.0) or "dev" (validation, model selection and weight fitting; disjoint from "final").

    `id_shift` is added to every new template id (used by `mutate_compound`).
    `rate` is one number, or one rate per session (gradual drift, see `rate_schedule`).

    Returns the mutated sessions, the text of every NEW template id, and a small report.
    Columns used: template_ids, gaps_s (lists); others are passed through, with n_lines and
    duration-related columns kept consistent.
    """
    if operator not in (*OPERATORS, FREQUENCY):
        raise ValueError(f"unknown operator {operator!r}; choose from {(*OPERATORS, FREQUENCY)}")
    if vocab not in VOCABS:
        raise ValueError(f"unknown vocab {vocab!r}; choose from {tuple(VOCABS)}")
    words = VOCABS[vocab]
    new_base, unseen_base, split_base = (
        base + id_shift for base in (NEW_ID_BASE, UNSEEN_ID_BASE, SPLIT_ID_BASE)
    )
    rng = np.random.default_rng(seed)
    seqs = [list(s) for s in sessions["template_ids"].to_list()]
    gaps = [list(g) for g in sessions["gaps_s"].to_list()]
    rates = np.broadcast_to(np.asarray(rate, dtype=float), len(seqs))
    new_texts: dict[int, str] = {}
    present = sorted({t for s in seqs for t in s if t in templates})
    report = {
        "operator": operator,
        "rate": rate if np.ndim(rate) == 0 else float(rates.mean()),
        "seed": seed,
        "vocab": vocab,
        "version": DRIFTBENCH_VERSION,
    }

    def apply(mapping: dict[int, list[int]]) -> list[list[int]]:
        """Each line of a mapped template switches to a new variant with probability rate."""
        return [
            [
                mapping[t][int(rng.integers(len(mapping[t])))]
                if t in mapping and rng.random() < r
                else t
                for t in s
            ]
            for s, r in zip(seqs, rates, strict=True)
        ]

    if operator in TEXT_OPERATORS:
        make = TEXT_OPERATORS[operator]
        mapping = {}
        for t in present:  # one new wording per template, fixed by the seed
            text = make(templates[t], rng, words)
            if text is not None:
                new_texts[new_base + t] = text
                mapping[t] = [new_base + t]
        seqs = apply(mapping)
        report["templates_changed"] = {str(t): new_texts[m[0]] for t, m in mapping.items()}

    elif operator == "split":  # two new variants (word added / word removed or replaced)
        mapping = {}
        for t in present:
            first = insert_word(templates[t], rng, words)
            second = replace_synonym(templates[t], rng, words) or delete_word(
                templates[t], rng, words
            )
            new_texts[new_base + t] = first
            mapping[t] = [new_base + t]
            if second is not None:
                new_texts[split_base + t] = second
                mapping[t].append(split_base + t)
        seqs = apply(mapping)
        report["templates_changed"] = {
            str(t): [new_texts[i] for i in m] for t, m in mapping.items()
        }

    elif operator == "merge":  # a template is logged as its most similar other template
        mapping = {t: [most_similar(t, templates)] for t in present}
        seqs = apply(mapping)
        report["templates_merged"] = {str(t): m[0] for t, m in mapping.items()}

    elif operator == "unseen":
        for k, text in enumerate(words.unseen_messages):
            new_texts[unseen_base + k] = text
        hit = rng.random(len(seqs)) < rates
        for i in np.flatnonzero(hit):
            pos = int(rng.integers(0, len(seqs[i]) + 1))
            new_id = unseen_base + int(rng.integers(0, len(words.unseen_messages)))
            seqs[i].insert(pos, new_id)
            gaps[i].insert(pos, 0.0)  # logged in the same second as its neighbour
        report["sessions_changed"] = int(hit.sum())

    elif operator == FREQUENCY:  # one message gets noisier, another one quieter
        noisier, quieter = pick_frequency_templates(seqs, templates, rng)
        for i, (s, g) in enumerate(zip(seqs, gaps, strict=True)):
            new_s, new_g, carry = [], [], 0.0
            for t, gap in zip(s, g, strict=True):
                hit = t in (noisier, quieter) and rng.random() < rates[i]
                if hit and t == quieter and len(s) > 1 and (new_s or t != s[-1]):
                    carry += gap  # the line is no longer logged; its time gap moves on
                    continue
                new_s.append(t)
                new_g.append(gap + carry if len(new_s) > 1 else 0.0)
                carry = 0.0
                if hit and t == noisier:  # logged twice, in the same second
                    new_s.append(t)
                    new_g.append(0.0)
            if new_s:
                seqs[i], gaps[i] = new_s, new_g
        report["noisier"], report["quieter"] = noisier, quieter

    else:  # order noise: swap adjacent lines (non-overlapping pairs), gaps stay in place
        swaps = 0
        for s, r in zip(seqs, rates, strict=True):
            i = 0
            while i < len(s) - 1:
                if rng.random() < r:
                    s[i], s[i + 1] = s[i + 1], s[i]
                    swaps += 1
                    i += 2
                else:
                    i += 1
        report["swaps"] = swaps

    total = sum(len(s) for s in seqs)
    changed = sum(1 for s in seqs for t in s if t >= NEW_ID_BASE)
    report["lines_with_new_text"] = changed
    report["share_lines_with_new_text"] = round(changed / max(total, 1), 4)
    out = sessions.with_columns(
        pl.Series("template_ids", seqs, dtype=pl.List(pl.Int32)),
        pl.Series("gaps_s", gaps, dtype=pl.List(pl.Float32)),
        pl.Series("n_lines", [len(s) for s in seqs], dtype=pl.UInt32),
    )
    if "line_ids" in out.columns:  # line ids no longer line up with inserted lines
        out = out.drop("line_ids")
    return out, new_texts, report


# ---------------------------------------------------------------- compound and gradual drift
# Operators that need known messages come first; new lines and swaps come last.
COMPOUND_ORDER = ("merge", FREQUENCY, "synonym", "insert", "delete", "split", "unseen", "order")
COMPOUND_ID_STEP = 10_000  # the k-th operator's new ids are shifted by k * this


def mutate_compound(
    sessions: pl.DataFrame,
    templates: dict[int, str],
    operators: tuple[str, ...],
    rate: float | np.ndarray,
    seed: int = 0,
    vocab: str = "final",
) -> tuple[pl.DataFrame, dict[int, str], list[dict]]:
    """Several operators on the same sessions, each at `rate` (v1.2).

    A line is reworded at most once: later text operators skip lines that already have a new
    text. Every operator has its own random stream and its own range of new template ids. With
    one operator the result is identical to `mutate`.
    """
    unknown = set(operators) - set(COMPOUND_ORDER)
    if unknown or not operators:
        raise ValueError(f"unknown operators {sorted(unknown)}; choose from {COMPOUND_ORDER}")
    out, texts, reports = sessions, {}, []
    for k, operator in enumerate(op for op in COMPOUND_ORDER if op in operators):
        shift = k * COMPOUND_ID_STEP
        out, new, report = mutate(
            out, templates, operator, rate, seed + 1000 * k, vocab, id_shift=shift
        )
        texts |= new
        reports.append(report)
    return out, texts, reports


def rate_schedule(kind: str, n_sessions: int, peak: float, chunks: int = 10) -> np.ndarray:
    """Drift rate of every session (time order), constant inside each of `chunks` parts.

    The first two parts are always clean. Then:
        step    `peak` from part 3 to the end              (update installed everywhere at once)
        ramp    rises evenly from part 3, `peak` at the end (gradual roll-out)
        spike   `peak` in parts 5 and 6 only               (update rolled back)
    """
    part = np.arange(n_sessions) * chunks // max(n_sessions, 1)
    if kind == "step":
        return np.where(part >= 2, peak, 0.0)
    if kind == "ramp":
        return peak * np.clip(part - 1, 0, None) / (chunks - 2)
    if kind == "spike":
        return np.where((part == 4) | (part == 5), peak, 0.0)
    raise ValueError(f"unknown schedule {kind!r}; choose from step, ramp, spike")


# ---------------------------------------------------------------- how models see it
def build_matcher(templates: dict[int, str]) -> tuple[Drain, dict[int, int]]:
    """Rebuild the trained parser from its templates (cluster -> template id)."""
    drain = Drain()
    cluster_to_id = {}
    for template_id, text in sorted(templates.items()):
        cluster_to_id[drain.add_template(text).cluster_id] = template_id
    return drain, cluster_to_id


def resolve(
    sessions: pl.DataFrame,
    new_texts: dict[int, str],
    templates: dict[int, str],
    keep_unknown_text: bool,
) -> pl.DataFrame:
    """Re-parse new texts with the trained parser.

    Matched -> that known template id. Not matched -> UNKNOWN (-1) for ID-based models, or
    (keep_unknown_text=True, for DriftSense) the new id stays so its text can be embedded.
    """
    drain, cluster_to_id = build_matcher(templates)
    mapping = {}
    for new_id, text in new_texts.items():
        match = drain.match(text)
        if match is not None:
            mapping[new_id] = cluster_to_id[match.cluster_id]
        else:
            mapping[new_id] = new_id if keep_unknown_text else UNKNOWN_ID
    if not mapping:
        return sessions
    resolved = sessions.with_columns(
        pl.col("template_ids").list.eval(pl.element().replace(mapping).cast(pl.Int32))
    )
    return resolved.with_columns(
        pl.col("template_ids")
        .list.eval((pl.element() == UNKNOWN_ID) | (pl.element() >= NEW_ID_BASE))
        .list.sum()
        .cast(pl.UInt32)
        .alias("n_unknown")
    )
