import numpy as np
import polars as pl

from driftsense.evaluate.metrics import evaluate
from driftsense.models.deeplog import PAD, UNK, DeepLog, TokenMap, decode, make_windows


def _sessions(seqs, labels):
    return pl.DataFrame(
        {
            "template_ids": seqs,
            "n_lines": [len(s) for s in seqs],
            "label": labels,
        },
        schema_overrides={"template_ids": pl.List(pl.Int32)},
    )


def test_unseen_templates_become_unk():
    tok = TokenMap(_sessions([[5, 7, 5]], [0]))
    assert tok.encode(np.array([5, 7, 9, -1])).tolist() == [2, 3, UNK, UNK]


def test_windows_are_left_padded_and_ordered():
    s = _sessions([[5, 7, 5], [7]], [0, 0])
    tok = TokenMap(s)
    w = make_windows(s, tok, window=3)
    hist = decode(w.codes, 3)
    assert hist.tolist() == [[PAD, PAD, PAD], [PAD, PAD, 2], [PAD, 2, 3], [PAD, PAD, PAD]]
    assert w.targets.tolist() == [2, 3, 2, 3]
    assert w.session_starts.tolist() == [0, 3]


def test_deeplog_flags_broken_flow():
    rng = np.random.default_rng(0)
    normal = [[1, 2, 3, 4] * int(rng.integers(2, 5)) for _ in range(300)]
    broken = [[1, 2, 3, 4, 3, 1, 4, 2] for _ in range(20)]  # wrong order
    train = _sessions(normal, [0] * len(normal))
    test = _sessions(normal[:50] + broken, [0] * 50 + [1] * 20)
    model = DeepLog(window=4, embed=8, hidden=16, layers=1, epochs=40, lr=0.02).fit(
        train, train, seed=0
    )
    scores = model.score(test)
    assert len(scores) == test.height
    assert evaluate(test["label"].to_numpy(), scores, float(np.median(scores)))["pr_auc"] > 0.9


def test_big_vocab_packs_into_several_words():
    seqs = [list(range(1, 200))]
    tok = TokenMap(_sessions(seqs, [0]))
    assert tok.bits == 8
    w = make_windows(_sessions(seqs, [0]), tok, window=10)
    assert w.codes.shape[1] == 2  # 10 tokens x 8 bits does not fit one 63-bit word
    hist = decode(w.codes, 10, tok.bits)
    assert hist[-1].tolist() == tok.encode(np.arange(189, 199)).tolist()
