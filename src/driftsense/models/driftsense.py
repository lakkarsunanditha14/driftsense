"""Phase 5, Step P5.3: the DriftSense Transformer (our model).

    session lines -> templates -> frozen MiniLM vectors e_i (384, cached lookup table)
    x_i = Linear(e_i -> d) + TimeGapEnc(gap_i) + PositionalEnc(i)
    H   = TransformerEncoder(x)          final (tuned) model: 1 layer, 4 heads, d=64, ff=128,
                                         dropout 0 (see configs/e1_driftsense_full.yaml)
    s   = AttentionPool(H)               weights alpha_i are kept for explanations (C4)
    p   = sigmoid(MLP(s))                anomaly probability of the whole session

Why this design:
- The model never sees template IDs, only the MEANING of each message (MiniLM vector).
  A reworded message after a software update gets a nearby vector, so the model keeps
  working (drift robustness). New templates are handled by adding rows to the lookup
  table with `set_templates`, with no retraining.
- It reads the whole session at once (unlike DeepLog), so it can notice that something
  is MISSING, e.g. a session that stops after two lines.
- Time gaps between lines are an input: a stalled or bursty session looks different.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import torch
from torch import nn

PAD_ROW, UNK_ROW = 0, 1  # rows 2.. of the lookup table are real templates


class TemplateTable:
    """Template id -> row of the frozen embedding table (unknown ids -> UNK_ROW)."""

    def __init__(self, ids: np.ndarray, vectors: np.ndarray):
        self.ids = np.asarray(ids, dtype=np.int64)
        dim = vectors.shape[1]
        self.vectors = np.vstack([np.zeros((2, dim), np.float32), vectors]).astype(np.float32)
        self.lookup = np.full(int(self.ids.max()) + 2, UNK_ROW, dtype=np.int64)
        self.lookup[self.ids + 1] = np.arange(len(self.ids)) + 2  # +1 shift so -1 fits

    def rows(self, template_ids: np.ndarray) -> np.ndarray:
        shifted = template_ids.astype(np.int64) + 1
        out = np.full(len(shifted), UNK_ROW, dtype=np.int64)
        inside = (shifted >= 0) & (shifted < len(self.lookup))
        out[inside] = self.lookup[shifted[inside]]
        return out


class SessionBatcher:
    """Keeps a split as flat arrays and builds padded, length-bucketed batches on demand."""

    def __init__(self, sessions: pl.DataFrame, table: TemplateTable, max_len: int = 128):
        self.max_len = max_len
        lengths = sessions["n_lines"].to_numpy().astype(np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        self.lengths = np.minimum(lengths, max_len)  # keep the first `max_len` lines
        self.rows = table.rows(sessions["template_ids"].explode().to_numpy())
        gaps = sessions["gaps_s"].explode().fill_null(0).to_numpy().astype(np.float32)
        self.gaps = np.log1p(np.maximum(gaps, 0))
        self.labels = sessions["label"].to_numpy().astype(np.float32)

    def __len__(self) -> int:
        return len(self.lengths)

    def batch(self, idx: np.ndarray) -> dict[str, torch.Tensor]:
        width = int(self.lengths[idx].max())
        pos = np.arange(width)[None, :]
        valid = pos < self.lengths[idx][:, None]
        flat_pos = np.where(valid, self.offsets[idx][:, None] + pos, 0)
        return {
            "rows": torch.from_numpy(np.where(valid, self.rows[flat_pos], PAD_ROW)),
            "gaps": torch.from_numpy(np.where(valid, self.gaps[flat_pos], 0).astype(np.float32)),
            "mask": torch.from_numpy(~valid),  # True = padding
            "labels": torch.from_numpy(self.labels[idx]),
        }

    def batches(self, batch_size: int, rng: np.random.Generator | None = None):
        """Sessions of similar length go together (less padding = much faster on CPU)."""
        if rng is None:
            order = np.argsort(self.lengths, kind="stable")
        else:  # shuffle, then sort by length inside chunks of 50 batches
            order = rng.permutation(len(self))
            chunk = batch_size * 50
            order = np.concatenate(
                [
                    c[np.argsort(self.lengths[c], kind="stable")]
                    for c in np.array_split(order, max(1, len(order) // chunk))
                ]
            )
        starts = list(range(0, len(order), batch_size))
        if rng is not None:
            rng.shuffle(starts)
        for s in starts:
            idx = order[s : s + batch_size]
            yield idx, self.batch(idx)


class AttentionPool(nn.Module):
    """Learned weighted average over lines; the weights say which lines mattered."""

    def __init__(self, d: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))

    def forward(self, h: torch.Tensor, mask: torch.Tensor):
        logits = self.score(h).squeeze(-1).masked_fill(mask, float("-inf"))
        alpha = torch.softmax(logits, dim=1)
        return torch.einsum("bl,bld->bd", alpha, h), alpha


class DriftSenseNet(nn.Module):
    def __init__(
        self,
        table: np.ndarray,
        d: int = 128,
        layers: int = 2,
        heads: int = 4,
        ff: int = 256,
        dropout: float = 0.1,
        max_len: int = 128,
        semantic: bool = True,
        use_gaps: bool = True,
        pool: str = "attention",
    ):
        super().__init__()
        # Ablation switches (E8): semantic=False replaces MiniLM vectors by a learned vector
        # per template ID (unseen IDs -> UNK, like DeepLog); use_gaps=False drops the time-gap
        # encoding; pool="mean" replaces attention pooling by a plain average.
        self.semantic, self.use_gaps, self.pool_kind = semantic, use_gaps, pool
        self.register_buffer("table", torch.from_numpy(table), persistent=True)
        self.n_train_rows = table.shape[0]
        self.project = nn.Linear(table.shape[1], d)
        if not semantic:
            self.id_embed = nn.Embedding(table.shape[0], d, padding_idx=PAD_ROW)
        self.unk = nn.Parameter(torch.zeros(d))  # learned vector for unparsed lines
        self.gap = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, d))
        self.position = nn.Embedding(max_len, d)
        block = nn.TransformerEncoderLayer(
            d, heads, ff, dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.pool = AttentionPool(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def set_templates(self, table: np.ndarray) -> None:
        """Swap in a bigger lookup table (e.g. new / reworded templates) - no retraining."""
        self.table = torch.from_numpy(table).to(self.table.device)

    def forward(self, rows, gaps, mask, return_attention: bool = False):
        if self.semantic:
            x = self.project(self.table[rows])
        else:  # IDs never seen in training have no learned vector: treat as UNK
            rows = torch.where(rows < self.n_train_rows, rows, torch.full_like(rows, UNK_ROW))
            x = self.id_embed(rows)
        x = x + (rows == UNK_ROW).unsqueeze(-1) * self.unk
        if self.use_gaps:
            x = x + self.gap(gaps.unsqueeze(-1))
        x = x + self.position(torch.arange(rows.shape[1], device=rows.device))[None]
        h = self.norm(self.encoder(x, src_key_padding_mask=mask))
        if self.pool_kind == "mean":
            alpha = (~mask).float() / (~mask).sum(dim=1, keepdim=True)
            pooled = torch.einsum("bl,bld->bd", alpha, h)
        else:
            pooled, alpha = self.pool(h, mask)
        logit = self.head(pooled).squeeze(-1)
        return (logit, alpha) if return_attention else logit


class DriftSense:
    """Trainer + scorer with the same fit/score interface as every other model."""

    name = "driftsense"
    deterministic = False

    def __init__(
        self,
        embeddings: tuple[np.ndarray, np.ndarray],
        d: int = 128,
        layers: int = 2,
        heads: int = 4,
        ff: int = 256,
        dropout: float = 0.1,
        max_len: int = 128,
        semantic: bool = True,
        use_gaps: bool = True,
        pool: str = "attention",
        loss: str = "bce",
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        batch_size: int = 128,
        epochs: int = 20,
        patience: int = 3,
        log=print,
        epoch_callback=None,
    ):
        self.table = TemplateTable(*embeddings)
        self.arch = dict(
            d=d,
            layers=layers,
            heads=heads,
            ff=ff,
            dropout=dropout,
            max_len=max_len,
            semantic=semantic,
            use_gaps=use_gaps,
            pool=pool,
        )
        self.loss = loss  # "bce" (class-weighted) or "focal" (E8 ablation)
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.epochs, self.patience, self.log = epochs, patience, log
        self.epoch_callback = epoch_callback  # e.g. Optuna pruning: (epoch, val_pr_auc)

    def _scores(self, data: SessionBatcher) -> np.ndarray:
        self.net_.eval()
        out = np.empty(len(data), dtype=np.float32)
        with torch.no_grad():
            for idx, b in data.batches(1024):
                out[idx] = self.net_(b["rows"], b["gaps"], b["mask"]).numpy()
        return out

    def _loss(self, logit, labels, pos_weight) -> torch.Tensor:
        if self.loss == "focal":  # Lin et al. 2017: down-weights easy examples (gamma=2)
            p = torch.sigmoid(logit)
            ce = nn.functional.binary_cross_entropy_with_logits(logit, labels, reduction="none")
            p_true = p * labels + (1 - p) * (1 - labels)
            alpha = 0.75 * labels + 0.25 * (1 - labels)
            return (alpha * (1 - p_true) ** 2 * ce).mean()
        return nn.functional.binary_cross_entropy_with_logits(logit, labels, pos_weight=pos_weight)

    def fit(self, train: pl.DataFrame, val: pl.DataFrame, seed: int = 0) -> DriftSense:
        from sklearn.metrics import average_precision_score

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        train_b = SessionBatcher(train, self.table, self.arch["max_len"])
        val_b = SessionBatcher(val, self.table, self.arch["max_len"])
        self.net_ = DriftSenseNet(self.table.vectors, **self.arch)
        n_pos = float(train_b.labels.sum())
        pos_weight = torch.tensor((len(train_b) - n_pos) / max(n_pos, 1.0))  # class weight
        optim = torch.optim.AdamW(
            self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        steps = self.epochs * -(-len(train_b) // self.batch_size)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optim, max_lr=self.lr, total_steps=steps, pct_start=0.1, anneal_strategy="cos"
        )
        best, best_state, bad = -1.0, None, 0
        self.history_ = []
        for epoch in range(self.epochs):
            self.net_.train()
            for _, b in train_b.batches(self.batch_size, rng):
                logit = self.net_(b["rows"], b["gaps"], b["mask"])
                loss = self._loss(logit, b["labels"], pos_weight)
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                optim.step()
                schedule.step()
            val_pr_auc = float(average_precision_score(val_b.labels, self._scores(val_b)))
            self.history_.append(round(val_pr_auc, 5))
            if self.log:
                self.log(f"  epoch {epoch + 1:2d}  val PR-AUC={val_pr_auc:.4f}")
            if self.epoch_callback:
                self.epoch_callback(epoch, val_pr_auc)
            if val_pr_auc > best + 1e-5:  # early stopping on validation PR-AUC
                best, bad = val_pr_auc, 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.epochs_run_ = len(self.history_)
        return self

    def score(self, sessions: pl.DataFrame) -> np.ndarray:
        return self._scores(SessionBatcher(sessions, self.table, self.arch["max_len"]))

    def attention(self, sessions: pl.DataFrame) -> list[np.ndarray]:
        """Per-line attention weights of each session (used by the explanation module)."""
        data = SessionBatcher(sessions, self.table, self.arch["max_len"])
        out: list[np.ndarray] = [np.empty(0)] * len(data)
        self.net_.eval()
        with torch.no_grad():
            for idx, b in data.batches(1024):
                _, alpha = self.net_(b["rows"], b["gaps"], b["mask"], return_attention=True)
                for i, a in zip(idx, alpha.numpy(), strict=True):
                    out[i] = a[: data.lengths[i]]
        return out

    def params(self) -> dict:
        return {
            **self.arch,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "epochs_run": self.epochs_run_,
            "n_parameters": sum(p.numel() for p in self.net_.parameters()),
        }

    # --- persistence and new templates -----------------------------------------------
    def extend_templates(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        """Add rows for new template texts (e.g. after a software update) - no retraining."""
        all_ids = np.concatenate([self.table.ids, np.asarray(ids, dtype=np.int64)])
        all_vectors = np.vstack([self.table.vectors[2:], vectors.astype(np.float32)])
        self.table = TemplateTable(all_ids, all_vectors)
        self.net_.set_templates(self.table.vectors)

    def save(self, path) -> None:
        state = {k: v for k, v in self.net_.state_dict().items() if k != "table"}
        torch.save(
            {
                "state": state,
                "arch": self.arch,
                "template_ids": torch.from_numpy(self.table.ids),
                "template_vectors": torch.from_numpy(self.table.vectors[2:]),
                "history": self.history_,
                "train_settings": {"lr": self.lr, "batch_size": self.batch_size, "loss": self.loss},
            },
            path,
        )

    @classmethod
    def load(cls, path) -> DriftSense:
        ckpt = torch.load(path, weights_only=True)  # plain tensors only: safe to load
        embeddings = (ckpt["template_ids"].numpy(), ckpt["template_vectors"].numpy())
        model = cls(embeddings, **ckpt["arch"], **ckpt["train_settings"], log=None)
        model.net_ = DriftSenseNet(model.table.vectors, **ckpt["arch"])
        model.net_.load_state_dict(ckpt["state"], strict=False)
        model.net_.eval()
        model.history_ = ckpt["history"]
        model.epochs_run_ = len(model.history_)
        return model
