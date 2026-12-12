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

import numpy as np
import polars as pl

from driftsense.data.drain import Drain

DRIFTBENCH_VERSION = "1.1"
NEW_ID_BASE = 1000  # mutated templates: 1000 + original id
UNSEEN_ID_BASE = 2000  # brand-new messages: 2000 + k
SPLIT_ID_BASE = 3000  # second variant of a split template: 3000 + original id
UNKNOWN_ID = -1
OPERATORS = ("insert", "delete", "synonym", "split", "merge", "unseen", "order")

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


def _is_word(token: str) -> bool:
    return token.isalpha()


# ---------------------------------------------------------------- text operators
def insert_word(template: str, rng: np.random.Generator) -> str:
    tokens = template.split()
    pos = int(rng.integers(0, len(tokens) + 1))
    return " ".join([*tokens[:pos], str(rng.choice(INSERT_WORDS)), *tokens[pos:]])


def delete_word(template: str, rng: np.random.Generator) -> str | None:
    tokens = template.split()
    candidates = [i for i, t in enumerate(tokens) if _is_word(t)]
    if len(tokens) < 3 or not candidates:
        return None
    pos = int(rng.choice(candidates))
    return " ".join(tokens[:pos] + tokens[pos + 1 :])


def replace_synonym(template: str, rng: np.random.Generator) -> str | None:
    tokens = template.split()
    candidates = [i for i, t in enumerate(tokens) if t.lower() in SYNONYMS]
    if not candidates:
        return None
    pos = int(rng.choice(candidates))
    new = SYNONYMS[tokens[pos].lower()]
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


# ---------------------------------------------------------------- session mutation
def mutate(
    sessions: pl.DataFrame,
    templates: dict[int, str],
    operator: str,
    rate: float,
    seed: int = 0,
) -> tuple[pl.DataFrame, dict[int, str], dict]:
    """Apply one DriftBench operator to (test) sessions.

    Returns the mutated sessions, the text of every NEW template id, and a small report.
    Columns used: template_ids, gaps_s (lists); others are passed through, with n_lines and
    duration-related columns kept consistent.
    """
    if operator not in OPERATORS:
        raise ValueError(f"unknown operator {operator!r}; choose from {OPERATORS}")
    rng = np.random.default_rng(seed)
    seqs = [list(s) for s in sessions["template_ids"].to_list()]
    gaps = [list(g) for g in sessions["gaps_s"].to_list()]
    new_texts: dict[int, str] = {}
    present = sorted({t for s in seqs for t in s if t in templates})
    report = {"operator": operator, "rate": rate, "seed": seed, "version": DRIFTBENCH_VERSION}

    def apply(mapping: dict[int, list[int]]) -> list[list[int]]:
        """Each line of a mapped template switches to a new variant with probability rate."""
        return [
            [
                mapping[t][int(rng.integers(len(mapping[t])))]
                if t in mapping and rng.random() < rate
                else t
                for t in s
            ]
            for s in seqs
        ]

    if operator in TEXT_OPERATORS:
        make = TEXT_OPERATORS[operator]
        mapping = {}
        for t in present:  # one new wording per template, fixed by the seed
            text = make(templates[t], rng)
            if text is not None:
                new_texts[NEW_ID_BASE + t] = text
                mapping[t] = [NEW_ID_BASE + t]
        seqs = apply(mapping)
        report["templates_changed"] = {str(t): new_texts[m[0]] for t, m in mapping.items()}

    elif operator == "split":  # two new variants (word added / word removed or replaced)
        mapping = {}
        for t in present:
            first = insert_word(templates[t], rng)
            second = replace_synonym(templates[t], rng) or delete_word(templates[t], rng)
            new_texts[NEW_ID_BASE + t] = first
            mapping[t] = [NEW_ID_BASE + t]
            if second is not None:
                new_texts[SPLIT_ID_BASE + t] = second
                mapping[t].append(SPLIT_ID_BASE + t)
        seqs = apply(mapping)
        report["templates_changed"] = {
            str(t): [new_texts[i] for i in m] for t, m in mapping.items()
        }

    elif operator == "merge":  # a template is logged as its most similar other template
        mapping = {t: [most_similar(t, templates)] for t in present}
        seqs = apply(mapping)
        report["templates_merged"] = {str(t): m[0] for t, m in mapping.items()}

    elif operator == "unseen":
        for k, text in enumerate(UNSEEN_MESSAGES):
            new_texts[UNSEEN_ID_BASE + k] = text
        hit = rng.random(len(seqs)) < rate
        for i in np.flatnonzero(hit):
            pos = int(rng.integers(0, len(seqs[i]) + 1))
            new_id = UNSEEN_ID_BASE + int(rng.integers(0, len(UNSEEN_MESSAGES)))
            seqs[i].insert(pos, new_id)
            gaps[i].insert(pos, 0.0)  # logged in the same second as its neighbour
        report["sessions_changed"] = int(hit.sum())

    else:  # order noise: swap adjacent lines (non-overlapping pairs), gaps stay in place
        swaps = 0
        for s in seqs:
            i = 0
            while i < len(s) - 1:
                if rng.random() < rate:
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
