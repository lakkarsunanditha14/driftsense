import numpy as np
import polars as pl

from driftsense.explain.explain import attention, explain, occlusion, remove_lines, top_k
from driftsense.models.driftsense import DriftSense


def test_remove_lines_merges_time_gaps():
    s = {"template_ids": [1, 2, 3, 4], "gaps_s": [0.0, 1.0, 2.0, 3.0], "n_lines": 4}
    out = remove_lines(s, [1])
    assert out["template_ids"] == [1, 3, 4]
    assert out["gaps_s"] == [0.0, 3.0, 3.0]  # line 3 now follows line 1 after 1+2 s
    first = remove_lines(s, [0])
    assert first["template_ids"] == [2, 3, 4] and first["gaps_s"][0] == 0.0


def test_top_k_orders_by_importance():
    assert top_k(np.array([0.1, 0.9, 0.5]), 2).tolist() == [1, 2]


def _embeddings(n=5, dim=8):
    v = np.random.default_rng(0).normal(size=(n, dim)).astype(np.float32)
    return np.arange(1, n + 1), v / np.linalg.norm(v, axis=1, keepdims=True)


def test_occlusion_blames_the_line_that_makes_a_session_anomalous():
    # normal sessions: 1 2 3 4; anomalous sessions contain the error template 5
    seqs = [[1, 2, 3, 4]] * 200 + [[1, 2, 5, 4]] * 40
    train = pl.DataFrame(
        {
            "template_ids": seqs,
            "gaps_s": [[0.0, 1.0, 1.0, 1.0]] * len(seqs),
            "n_lines": [4] * len(seqs),
            "label": [0] * 200 + [1] * 40,
        },
        schema_overrides={"template_ids": pl.List(pl.Int32), "gaps_s": pl.List(pl.Float32)},
    )
    model = DriftSense(
        _embeddings(), d=16, layers=1, heads=2, ff=32, epochs=8, batch_size=32, lr=5e-3, log=None
    ).fit(train, train, seed=0)
    session = {"template_ids": [1, 2, 5, 4], "gaps_s": [0.0, 1.0, 1.0, 1.0], "n_lines": 4}
    importance = occlusion(model, [session])[0]
    assert int(np.argmax(importance)) == 2
    weights = attention(model, [session])[0]
    assert len(weights) == 4 and abs(weights.sum() - 1) < 1e-5
    top = explain(model, session, {5: "Exception in receiveBlock"}, k=1)
    assert top[0]["position"] == 2 and top[0]["template"] == "Exception in receiveBlock"
