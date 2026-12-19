"""Phase 5, Step P5.1: DeepLog-style LSTM (Du et al., CCS 2017).

Idea: learn what "normal" log flow looks like by predicting the NEXT template from the
previous `window` templates. Trained on normal training sessions only (semi-supervised).
At test time, a session is suspicious if some template in it was very unexpected.

    session score = max over positions of  -log P(actual next template | previous window)

(The original paper flags a session if the true template is outside the top-g predictions;
a continuous score lets us compute PR-AUC and pick the threshold on validation, exactly as
for every other model.)

CPU trick: HDFS sessions are very repetitive, so the millions of (window -> next) pairs
collapse to a few thousand unique ones. We train on unique pairs weighted by how often
they occur (identical maths, ~1000x less work), and score each unique pair only once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from torch import nn

PAD, UNK = 0, 1
BITS = 6  # minimum bits per token in a window code (HDFS: 46 tokens, 10 per int64 word)


@dataclass
class Windows:
    """Every (history window, next template) pair of a set of sessions."""

    codes: np.ndarray  # (positions, words) int64 codes of each history window
    targets: np.ndarray  # int64 index of the actual next template
    session_starts: np.ndarray  # first target position of each session (for reduceat)


class TokenMap:
    """Template id -> model token index. Learned from training sessions only."""

    def __init__(self, train: pl.DataFrame):
        known = train.select(pl.col("template_ids").explode().unique()).to_series().drop_nulls()
        known = sorted(int(t) for t in known if t >= 0)
        self.size = len(known) + 2
        # bits per token; a window is packed into as many 63-bit words as it needs
        # (HDFS: 6 bits, one word; BGL's bigger vocabulary needs two words)
        self.bits = max(BITS, int(np.ceil(np.log2(self.size))))
        self.lookup = np.full(max(known) + 2, UNK, dtype=np.int64)  # shifted by 1 for -1
        for i, t in enumerate(known):
            self.lookup[t + 1] = i + 2

    def encode(self, template_ids: np.ndarray) -> np.ndarray:
        shifted = template_ids.astype(np.int64) + 1
        out = np.full(len(shifted), UNK, dtype=np.int64)
        inside = (shifted >= 0) & (shifted < len(self.lookup))
        out[inside] = self.lookup[shifted[inside]]
        return out


def make_windows(sessions: pl.DataFrame, tokens: TokenMap, window: int) -> Windows:
    """Left-pad each session with `window` PADs and cut one window per template."""
    lengths = sessions["n_lines"].to_numpy().astype(np.int64)
    flat = tokens.encode(sessions["template_ids"].explode().to_numpy())
    n = len(lengths)
    padded_starts = np.concatenate([[0], np.cumsum(lengths + window)[:-1]])
    padded = np.full(int(lengths.sum() + window * n), PAD, dtype=np.int64)
    # position of every real token inside the padded array
    token_pos = np.repeat(padded_starts + window, lengths) + (
        np.arange(len(flat)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    )
    padded[token_pos] = flat
    views = np.lib.stride_tricks.sliding_window_view(padded, window)
    history = views[token_pos - window]  # the `window` tokens before each real token
    codes = pack(history, tokens.bits)
    session_starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    return Windows(codes=codes, targets=flat, session_starts=session_starts)


def pack(history: np.ndarray, bits: int) -> np.ndarray:
    """(n, window) tokens -> (n, words) int64 codes, `63 // bits` tokens per word."""
    per_word = 63 // bits
    words = []
    for start in range(0, history.shape[1], per_word):
        chunk = history[:, start : start + per_word]
        shifts = (np.arange(chunk.shape[1], dtype=np.int64) * bits)[None, :]
        words.append(np.sum(chunk << shifts, axis=1))
    return np.stack(words, axis=1)


def decode(codes: np.ndarray, window: int, bits: int = BITS) -> np.ndarray:
    """Inverse of `pack`."""
    codes = codes.reshape(len(codes), -1)
    per_word = 63 // bits
    columns = []
    for j in range(window):
        word, slot = divmod(j, per_word)
        columns.append((codes[:, word] >> (slot * bits)) & (2**bits - 1))
    return np.stack(columns, axis=1)


def code_frame(w: Windows) -> pl.DataFrame:
    data = {f"code{i}": w.codes[:, i] for i in range(w.codes.shape[1])}
    return pl.DataFrame({**data, "target": w.targets})


def code_columns(frame: pl.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith("code")]


def unique_pairs(w: Windows) -> pl.DataFrame:
    frame = code_frame(w)
    codes = code_columns(frame)
    # sort: last word first, so the order equals sorting by the single HDFS code
    return frame.group_by(*codes, "target").len().sort(*reversed(codes), "target")


class DeepLogNet(nn.Module):
    def __init__(self, vocab: int, embed: int, hidden: int, layers: int):
        super().__init__()
        self.embed = nn.Embedding(vocab, embed, padding_idx=PAD)
        self.lstm = nn.LSTM(embed, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(self.embed(history))
        return self.head(out[:, -1])  # logits for the next template


class DeepLog:
    name = "deeplog"
    deterministic = False

    def __init__(
        self,
        window: int = 10,
        embed: int = 32,
        hidden: int = 64,
        layers: int = 2,
        epochs: int = 30,
        batch_size: int = 512,
        lr: float = 2e-3,
        patience: int = 3,
    ):
        self.window, self.embed, self.hidden, self.layers = window, embed, hidden, layers
        self.epochs, self.batch_size, self.lr, self.patience = epochs, batch_size, lr, patience

    # --- training -------------------------------------------------------------------
    def _tensors(self, pairs: pl.DataFrame):
        codes = pairs.select(code_columns(pairs)).to_numpy()
        history = torch.from_numpy(decode(codes, self.window, self.tokens_.bits))
        target = torch.from_numpy(pairs["target"].to_numpy().copy())
        weight = torch.from_numpy(pairs["len"].to_numpy().astype(np.float32))
        return history, target, weight

    def _weighted_loss(self, history, target, weight) -> float:
        self.net_.eval()
        total = 0.0
        with torch.no_grad():
            for i in range(0, len(target), 8192):
                ce = nn.functional.cross_entropy(
                    self.net_(history[i : i + 8192]), target[i : i + 8192], reduction="none"
                )
                total += float((ce * weight[i : i + 8192]).sum())
        return total / float(weight.sum())

    def fit(self, train: pl.DataFrame, val: pl.DataFrame, seed: int = 0) -> DeepLog:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        normal_train = train.filter(pl.col("label") == 0)
        self.tokens_ = TokenMap(normal_train)
        train_pairs = unique_pairs(make_windows(normal_train, self.tokens_, self.window))
        # early stopping watches the loss on NORMAL validation sessions (no anomaly labels
        # are needed to train DeepLog; anomaly labels are only used to pick the threshold)
        val_pairs = unique_pairs(
            make_windows(val.filter(pl.col("label") == 0), self.tokens_, self.window)
        )
        h, t, w = self._tensors(train_pairs)
        vh, vt, vw = self._tensors(val_pairs)
        self.n_train_pairs_ = int(w.sum())
        self.n_unique_pairs_ = len(t)

        self.net_ = DeepLogNet(self.tokens_.size, self.embed, self.hidden, self.layers)
        optim = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        best, best_state, bad = float("inf"), None, 0
        self.history_ = []
        for _epoch in range(self.epochs):
            self.net_.train()
            order = torch.from_numpy(rng.permutation(len(t)))
            for i in range(0, len(t), self.batch_size):
                idx = order[i : i + self.batch_size]
                ce = nn.functional.cross_entropy(self.net_(h[idx]), t[idx], reduction="none")
                # weight = how often the pair occurs; normalise by the whole-set mean weight
                loss = (ce * w[idx]).sum() / (w.mean() * len(idx))
                optim.zero_grad()
                loss.backward()
                optim.step()
            val_loss = self._weighted_loss(vh, vt, vw)
            self.history_.append(round(val_loss, 5))
            if val_loss < best - 1e-5:
                best, bad = val_loss, 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.epochs_run_ = len(self.history_)
        return self

    # --- scoring --------------------------------------------------------------------
    def score(self, sessions: pl.DataFrame) -> np.ndarray:
        w = make_windows(sessions, self.tokens_, self.window)
        pairs = code_frame(w)
        keys = [*code_columns(pairs), "target"]
        uniq = pairs.unique(maintain_order=False)
        codes = uniq.select(code_columns(uniq)).to_numpy()
        history = torch.from_numpy(decode(codes, self.window, self.tokens_.bits))
        target = torch.from_numpy(uniq["target"].to_numpy().copy())
        self.net_.eval()
        nll = []
        with torch.no_grad():
            for i in range(0, len(target), 8192):
                logp = torch.log_softmax(self.net_(history[i : i + 8192]), dim=1)
                nll.append(-logp.gather(1, target[i : i + 8192, None]).squeeze(1))
        uniq = uniq.with_columns(pl.Series("nll", torch.cat(nll).numpy()))
        per_position = pairs.join(uniq, on=keys, how="left", maintain_order="left")
        return np.maximum.reduceat(per_position["nll"].to_numpy(), w.session_starts)

    def params(self) -> dict:
        return {
            "window": self.window,
            "embed": self.embed,
            "hidden": self.hidden,
            "layers": self.layers,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "epochs_run": self.epochs_run_,
            "unique_train_pairs": self.n_unique_pairs_,
            "train_positions": self.n_train_pairs_,
        }
