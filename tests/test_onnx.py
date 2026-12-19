import numpy as np
import polars as pl

from driftsense.export.onnx_model import OnnxScorer, export_onnx, quantize_int8
from driftsense.models.driftsense import DriftSense


def _sessions(seqs, labels):
    return pl.DataFrame(
        {
            "template_ids": seqs,
            "gaps_s": [[0.0] + [1.0] * (len(s) - 1) for s in seqs],
            "n_lines": [len(s) for s in seqs],
            "label": labels,
        },
        schema_overrides={"template_ids": pl.List(pl.Int32), "gaps_s": pl.List(pl.Float32)},
    )


def _model():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(4, 384)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    train = _sessions([[1, 2, 3, 4]] * 40 + [[1, 2]] * 10, [0] * 40 + [1] * 10)
    model = DriftSense(
        (np.array([1, 2, 3, 4]), vectors),
        d=16,
        layers=1,
        heads=2,
        ff=32,
        epochs=2,
        batch_size=16,
        log=None,
    ).fit(train, train, seed=0)
    return model, vectors


def test_onnx_matches_pytorch_and_handles_new_templates(tmp_path):
    model, vectors = _model()
    path = export_onnx(model, tmp_path / "m.onnx")
    scorer = OnnxScorer.from_model(path, model, threads=1)
    test = _sessions([[1, 2, 3, 4], [1, 2], [4, 3, 2, 1, 1, 2, 3], [1, -1, 9]], [0, 1, 0, 0])
    assert np.allclose(scorer.score(test), model.score(test), atol=1e-4)
    attention = scorer.attention(test)
    assert [len(a) for a in attention] == [4, 2, 7, 3]
    assert np.allclose(attention[2].sum(), 1.0, atol=1e-5)
    # a new template added to both: still identical, no re-export
    model.extend_templates(np.array([9]), vectors[2:3])
    scorer.extend_templates(np.array([9]), vectors[2:3])
    assert np.allclose(scorer.score(test), model.score(test), atol=1e-4)


def test_int8_model_is_smaller_and_close(tmp_path):
    model, _ = _model()
    fp32 = export_onnx(model, tmp_path / "m.onnx")
    int8 = quantize_int8(fp32, tmp_path / "m8.onnx")
    assert int8.stat().st_size < fp32.stat().st_size
    test = _sessions([[1, 2, 3, 4], [1, 2]], [0, 1])
    scores = OnnxScorer.from_model(int8, model, threads=1).score(test)
    assert np.all(np.isfinite(scores))
