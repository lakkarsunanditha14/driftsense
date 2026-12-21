import numpy as np
import polars as pl

from driftsense.drift.adapt import finetune_head, label_sample, recalibrate, recalibrate_shift
from driftsense.models.driftsense import DriftSense


def _embeddings(n=4, dim=8):
    v = np.random.default_rng(0).normal(size=(n, dim)).astype(np.float32)
    return np.arange(1, n + 1), v / np.linalg.norm(v, axis=1, keepdims=True)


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
    train = _sessions([[1, 2, 3]] * 60 + [[1, 2]] * 10, [0] * 60 + [1] * 10)
    return DriftSense(
        _embeddings(), d=16, layers=1, heads=2, ff=32, epochs=4, batch_size=16, log=None
    ).fit(train, train, seed=0)


def test_recalibrate_controls_alarms_on_recent_traffic():
    model = _model()
    recent = _sessions([[1, 2, 3]] * 30 + [[1, 4, 3]] * 30, [0] * 60)
    tau = recalibrate(model, recent, alpha=0.1)
    assert np.mean(model.score(recent) > tau) <= 0.1


def test_recalibrate_shift_moves_threshold_by_the_median_shift():
    model = _model()
    reference = model.score(_sessions([[1, 2, 3]] * 20, [0] * 20))
    recent = _sessions([[1, 4, 3]] * 20, [0] * 20)
    tau = recalibrate_shift(model, recent, reference, threshold=1.0)
    expected = 1.0 + np.median(model.score(recent)) - np.median(reference)
    assert np.isclose(tau, expected, atol=1e-5)
    # no drift: recent looks like the reference, so the threshold stays put
    same = recalibrate_shift(model, _sessions([[1, 2, 3]] * 20, [0] * 20), reference, 1.0)
    assert np.isclose(same, 1.0, atol=1e-5)


def test_head_finetune_changes_only_the_head_and_learns_new_normal():
    model = _model()
    before = {k: v.clone() for k, v in model.net_.state_dict().items()}
    # after "drift", sessions with template 4 are normal, but the old model may flag them
    new_normal = _sessions([[1, 4, 3]] * 40 + [[1, 2]] * 8, [0] * 40 + [1] * 8)
    adapted = finetune_head(model, new_normal, seed=0, epochs=40, lr=5e-3)
    after = adapted.net_.state_dict()
    changed = {k for k in before if not np.allclose(before[k].numpy(), after[k].numpy())}
    assert changed and all(k.startswith("head.") for k in changed)
    assert model.net_.state_dict()["head.0.weight"].equal(before["head.0.weight"])  # copy
    s = adapted.score(_sessions([[1, 4, 3], [1, 2]], [0, 1]))
    assert s[0] < s[1]


def test_label_sample_is_reproducible():
    pool = _sessions([[1, 2, 3]] * 100, [0] * 100).with_row_index("i")
    a, b = label_sample(pool, 10, seed=1), label_sample(pool, 10, seed=1)
    assert a["i"].to_list() == b["i"].to_list() and a.height == 10
