"""P8.1: export DriftSense to ONNX, quantise it to INT8, and score with ONNX Runtime.

The template lookup table is kept OUTSIDE the ONNX graph: the graph takes the MiniLM
vector of every line as input. So new or reworded templates (drift) are served by
adding rows to a NumPy table, exactly like `DriftSense.extend_templates`, with no
re-export. The graph returns both the anomaly logit and the attention weights
(explanations, C4).

    inputs : vectors (B, L, 384) float32, unknown (B, L) float32 (1 = unparsed line),
             gaps (B, L) float32 (log1p seconds), mask (B, L) bool (True = padding)
    outputs: logit (B,), attention (B, L)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import polars as pl
import torch
from torch import nn

from driftsense.models.driftsense import UNK_ROW, DriftSense, SessionBatcher, TemplateTable


class VectorInputNet(nn.Module):
    """DriftSenseNet with the table lookup moved out (same maths as `DriftSenseNet.forward`)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        if not net.semantic or not net.use_gaps or net.pool_kind != "attention":
            raise ValueError("only the full DriftSense model is exported")
        self.net = net

    def forward(self, vectors, unknown, gaps, mask):
        net = self.net
        x = net.project(vectors) + unknown.unsqueeze(-1) * net.unk
        x = x + net.gap(gaps.unsqueeze(-1))
        x = x + net.position(torch.arange(vectors.shape[1], device=vectors.device))[None]
        h = net.norm(net.encoder(x, src_key_padding_mask=mask))
        pooled, alpha = net.pool(h, mask)
        return net.head(pooled).squeeze(-1), alpha


def batch_inputs(batch: dict, table: TemplateTable) -> dict[str, np.ndarray]:
    """SessionBatcher batch (template rows) -> the ONNX graph's inputs."""
    rows = batch["rows"].numpy()
    return {
        "vectors": table.vectors[rows],
        "unknown": (rows == UNK_ROW).astype(np.float32),
        "gaps": batch["gaps"].numpy(),
        "mask": batch["mask"].numpy(),
    }


def export_onnx(model: DriftSense, path: Path) -> Path:
    """Export with dynamic batch size and session length."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = VectorInputNet(model.net_).eval()
    b, length, dim = 2, 8, model.table.vectors.shape[1]
    example = (
        torch.zeros(b, length, dim),
        torch.zeros(b, length),
        torch.zeros(b, length),
        torch.zeros(b, length, dtype=torch.bool),
    )
    batch, seq = torch.export.Dim("batch"), torch.export.Dim("length", max=model.arch["max_len"])
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            example,
            str(path),
            input_names=["vectors", "unknown", "gaps", "mask"],
            output_names=["logit", "attention"],
            dynamic_shapes=(
                {0: batch, 1: seq},
                {0: batch, 1: seq},
                {0: batch, 1: seq},
                {0: batch, 1: seq},
            ),
            dynamo=True,
            external_data=False,
        )
    return path


def quantize_int8(fp32_path: Path, int8_path: Path) -> Path:
    """Dynamic INT8 quantisation: weights stored as int8, activations quantised on the fly."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prepared = int8_path.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32_path), str(prepared))
    quantize_dynamic(str(prepared), str(int8_path), weight_type=QuantType.QInt8)
    prepared.unlink()
    return int8_path


class OnnxScorer:
    """Same `score` / `attention` interface as `DriftSense`, backed by ONNX Runtime."""

    def __init__(self, path: Path, table: TemplateTable, max_len: int = 128, threads: int = 4):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.table, self.max_len = table, max_len

    @classmethod
    def from_model(cls, path: Path, model: DriftSense, threads: int = 4) -> OnnxScorer:
        return cls(path, model.table, model.arch["max_len"], threads)

    def extend_templates(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        all_ids = np.concatenate([self.table.ids, np.asarray(ids, dtype=np.int64)])
        all_vectors = np.vstack([self.table.vectors[2:], vectors.astype(np.float32)])
        self.table = TemplateTable(all_ids, all_vectors)

    def run(self, batch: dict) -> tuple[np.ndarray, np.ndarray]:
        logit, alpha = self.session.run(None, batch_inputs(batch, self.table))
        return logit, alpha

    def score(self, sessions: pl.DataFrame, batch_size: int = 1024) -> np.ndarray:
        data = SessionBatcher(sessions, self.table, self.max_len)
        out = np.empty(len(data), dtype=np.float32)
        for idx, b in data.batches(batch_size):
            out[idx] = self.run(b)[0]
        return out

    def attention(self, sessions: pl.DataFrame) -> list[np.ndarray]:
        data = SessionBatcher(sessions, self.table, self.max_len)
        out: list[np.ndarray] = [np.empty(0)] * len(data)
        for idx, b in data.batches(1024):
            alpha = self.run(b)[1]
            for i, a in zip(idx, alpha, strict=True):
                out[i] = a[: data.lengths[i]]
        return out
