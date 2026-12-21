import numpy as np
import polars as pl
import torch

from driftsense.evaluate.metrics import evaluate
from driftsense.models.driftsense import (
    PAD_ROW,
    UNK_ROW,
    DriftSense,
    DriftSenseNet,
    SessionBatcher,
    TemplateTable,
    benign_templates,
    blended_vectors,
    insert_benign_lines,
)


def _embeddings(n=4, dim=8, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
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


def test_table_maps_known_and_unknown_ids():
    table = TemplateTable(*_embeddings())
    assert table.rows(np.array([1, 4, -1, 99])).tolist() == [2, 5, UNK_ROW, UNK_ROW]
    assert table.vectors.shape == (6, 8)


def test_batches_are_padded_and_masked():
    data = SessionBatcher(_sessions([[1, 2, 3], [4]], [0, 1]), TemplateTable(*_embeddings()))
    b = data.batch(np.array([0, 1]))
    assert b["rows"].tolist() == [[2, 3, 4], [5, PAD_ROW, PAD_ROW]]
    assert b["mask"].tolist() == [[False, False, False], [False, True, True]]
    assert b["labels"].tolist() == [0.0, 1.0]


def test_padding_does_not_change_the_score():
    table = TemplateTable(*_embeddings())
    net = DriftSenseNet(table.vectors, d=16, layers=1, heads=2, ff=32, dropout=0.0).eval()
    data = SessionBatcher(_sessions([[1, 2], [1, 2, 3, 4, 1]], [0, 0]), table)
    alone = data.batch(np.array([0]))
    padded = data.batch(np.array([0, 1]))
    with torch.no_grad():
        a = net(alone["rows"], alone["gaps"], alone["mask"])
        p = net(padded["rows"], padded["gaps"], padded["mask"])
    assert torch.allclose(a[0], p[0], atol=1e-5)


def test_driftsense_learns_missing_events():
    # normal sessions are 1-2-3-4; anomalies stop early (1-2), like HDFS truncated blocks
    normal = [[1, 2, 3, 4]] * 300
    anomalies = [[1, 2]] * 30
    train = _sessions(normal + anomalies, [0] * 300 + [1] * 30)
    test = _sessions(normal[:50] + anomalies[:10], [0] * 50 + [1] * 10)
    model = DriftSense(
        _embeddings(), d=16, layers=1, heads=2, ff=32, epochs=8, batch_size=32, lr=5e-3, log=None
    ).fit(train, train, seed=0)
    scores = model.score(test)
    assert evaluate(test["label"].to_numpy(), scores, float(np.median(scores)))["pr_auc"] > 0.9
    attention = model.attention(test.head(2))
    assert len(attention[0]) == 4 and abs(attention[0].sum() - 1) < 1e-5


def test_save_load_and_extend_templates(tmp_path):
    train = _sessions([[1, 2, 3, 4]] * 40 + [[1, 2]] * 10, [0] * 40 + [1] * 10)
    model = DriftSense(
        _embeddings(), d=16, layers=1, heads=2, ff=32, epochs=2, batch_size=16, log=None
    ).fit(train, train, seed=0)
    model.save(tmp_path / "m.pt")
    loaded = DriftSense.load(tmp_path / "m.pt")
    assert np.allclose(model.score(train), loaded.score(train), atol=1e-5)

    # a new template (id 1003) with the same vector as template 3 behaves like template 3
    loaded.extend_templates(np.array([1003]), _embeddings()[1][2:3])
    reworded = _sessions([[1, 2, 1003, 4]], [0])
    assert np.allclose(loaded.score(reworded), loaded.score(train.head(1)), atol=1e-5)


def test_ablation_variants_train_and_reload(tmp_path):
    train = _sessions([[1, 2, 3, 4]] * 40 + [[1, 2]] * 10, [0] * 40 + [1] * 10)
    for overrides in (
        {"semantic": False},
        {"use_gaps": False},
        {"pool": "mean"},
        {"loss": "focal"},
    ):
        model = DriftSense(
            _embeddings(),
            d=16,
            layers=1,
            heads=2,
            ff=32,
            epochs=2,
            batch_size=16,
            log=None,
            **overrides,
        ).fit(train, train, seed=0)
        model.save(tmp_path / "m.pt")
        loaded = DriftSense.load(tmp_path / "m.pt")
        assert np.allclose(model.score(train), loaded.score(train), atol=1e-5)


def test_benign_templates_skip_error_messages():
    # template 5 only ever appears in anomalies (an error message); 1-4 are everyday lines
    train = _sessions([[1, 2, 3, 4]] * 40 + [[1, 2, 5]] * 10, [0] * 40 + [1] * 10)
    # 1 and 2 occur in all 50 sessions, 10 of them anomalous: anomaly rate 0.2
    assert benign_templates(train, max_anomaly_rate=0.1).tolist() == [3, 4]
    assert benign_templates(train, max_anomaly_rate=0.9).tolist() == [1, 2, 3, 4]  # never 5


def test_blended_vectors_are_new_unit_vectors():
    vectors = _embeddings()[1]
    blends = blended_vectors(vectors, 20, np.random.default_rng(0))
    assert blends.shape == (20, 8)
    assert np.allclose(np.linalg.norm(blends, axis=1), 1.0, atol=1e-5)
    assert np.max(blends @ vectors.T) < 0.9999  # never an exact copy of a known message


def test_insert_benign_lines_adds_one_line_and_keeps_the_rest():
    data = SessionBatcher(_sessions([[1, 2, 3], [4]], [0, 1]), TemplateTable(*_embeddings()))
    b = data.batch(np.array([0, 1]))
    out = insert_benign_lines(b, np.random.default_rng(0), 1.0, np.array([99]), max_len=128)
    assert out["labels"].tolist() == [0.0, 1.0]  # labels never change
    assert (~out["mask"]).sum(dim=1).tolist() == [4, 2]
    for i, original in enumerate(b["rows"].tolist()):
        kept = [r for r in out["rows"][i].tolist() if r not in (99, PAD_ROW)]
        assert kept == [r for r in original if r != PAD_ROW]  # same lines, same order
        assert out["rows"][i].tolist().count(99) == 1
    same = insert_benign_lines(b, np.random.default_rng(0), 0.0, np.array([99]), max_len=128)
    assert same is b  # rate 0: untouched
    capped = insert_benign_lines(b, np.random.default_rng(0), 1.0, np.array([99]), max_len=3)
    assert capped["rows"].shape[1] == 3  # never longer than the position table


def test_augmented_model_saves_without_training_only_rows(tmp_path):
    train = _sessions([[1, 2, 3, 4]] * 40 + [[1, 2]] * 10, [0] * 40 + [1] * 10)
    model = DriftSense(
        _embeddings(),
        d=16,
        layers=1,
        heads=2,
        ff=32,
        epochs=2,
        batch_size=16,
        log=None,
        augment_rate=0.5,
    ).fit(train, train, seed=0)
    assert model.net_.table.shape[0] == model.table.vectors.shape[0]  # blends removed
    model.save(tmp_path / "m.pt")
    loaded = DriftSense.load(tmp_path / "m.pt")
    assert loaded.augment_rate == 0.5
    assert np.allclose(model.score(train), loaded.score(train), atol=1e-5)


def test_id_variant_treats_new_templates_as_unknown():
    train = _sessions([[1, 2, 3, 4]] * 40 + [[1, 2]] * 10, [0] * 40 + [1] * 10)
    model = DriftSense(
        _embeddings(),
        d=16,
        layers=1,
        heads=2,
        ff=32,
        epochs=2,
        batch_size=16,
        log=None,
        semantic=False,
    ).fit(train, train, seed=0)
    # a reworded template with the SAME meaning vector as template 3 does not help the ID model
    model.extend_templates(np.array([1003]), _embeddings()[1][2:3])
    reworded = model.score(_sessions([[1, 2, 1003, 4]], [0]))
    unknown = model.score(_sessions([[1, 2, -1, 4]], [0]))
    assert np.allclose(reworded, unknown, atol=1e-5)
