"""Phase 4, Step P4.1: fixed-length features for the classic baselines.

Each session (a variable-length template sequence) becomes a fixed-length vector:

    counts     how many times each template appears          (one column per template)
    tfidf      counts re-weighted so rare templates matter more (idf from TRAIN only)
    stats      n_lines, n_unknown, n_unique, duration, mean gap, max gap

The template vocabulary and the idf weights are learned from the training split only and
then frozen, so validation and test data never influence the features (no leakage).
Templates unseen in training all share the UNKNOWN column (-1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

UNKNOWN_ID = -1
STAT_COLUMNS = ("n_lines", "n_unknown", "n_unique", "duration_s", "gap_mean", "gap_max")


@dataclass
class CountVectorizer:
    """Learns the template vocabulary + idf on train; turns sessions into matrices."""

    vocab: list[int] | None = None
    idf: np.ndarray | None = None

    def fit(self, train: pl.DataFrame) -> CountVectorizer:
        seen = train.select(pl.col("template_ids").explode().unique()).to_series()
        known = sorted(int(t) for t in seen.drop_nulls().to_list() if t != UNKNOWN_ID)
        self.vocab = [*known, UNKNOWN_ID]  # UNKNOWN is always the last column
        counts = self.counts(train)
        n_docs = counts.shape[0]
        doc_freq = (counts > 0).sum(axis=0)
        self.idf = (np.log((1 + n_docs) / (1 + doc_freq)) + 1).astype(np.float32)
        return self

    def counts(self, sessions: pl.DataFrame) -> np.ndarray:
        if self.vocab is None:
            raise RuntimeError("call fit() first")
        column_of = {t: i for i, t in enumerate(self.vocab)}
        unknown_col = column_of[UNKNOWN_ID]
        pairs = (
            sessions.select(pl.col("template_ids"))
            .with_row_index("row")
            .explode("template_ids")
            .drop_nulls("template_ids")
            .with_columns(
                pl.col("template_ids")
                .replace_strict(column_of, default=unknown_col, return_dtype=pl.Int64)
                .alias("col")
            )
            .group_by("row", "col")
            .len()
        )
        matrix = np.zeros((sessions.height, len(self.vocab)), dtype=np.float32)
        matrix[pairs["row"].to_numpy(), pairs["col"].to_numpy()] = pairs["len"].to_numpy()
        return matrix

    def tfidf(self, sessions: pl.DataFrame) -> np.ndarray:
        counts = self.counts(sessions)
        # Divide by session length (term frequency), then weight by idf.
        lengths = np.maximum(counts.sum(axis=1, keepdims=True), 1)
        return (counts / lengths) * self.idf

    @property
    def feature_names(self) -> list[str]:
        assert self.vocab is not None
        return [f"tmpl_{t}" if t != UNKNOWN_ID else "tmpl_unknown" for t in self.vocab]


def session_stats(sessions: pl.DataFrame) -> np.ndarray:
    """Simple per-session numbers (log-scaled so huge values do not dominate)."""
    stats = sessions.select(
        pl.col("n_lines").cast(pl.Float32),
        pl.col("n_unknown").cast(pl.Float32),
        pl.col("template_ids").list.n_unique().cast(pl.Float32).alias("n_unique"),
        pl.col("duration_s").cast(pl.Float32),
        pl.col("gaps_s").list.mean().fill_null(0).cast(pl.Float32).alias("gap_mean"),
        pl.col("gaps_s").list.max().fill_null(0).cast(pl.Float32).alias("gap_max"),
    )
    return np.log1p(stats.to_numpy()).astype(np.float32)
