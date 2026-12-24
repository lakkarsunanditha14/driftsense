import numpy as np
import polars as pl
import pytest

from driftsense.drift.driftbench import FREQUENCY, OPERATORS, mutate
from driftsense.drift.fingerprint import Fingerprinter, describe, word_diff

TEXTS = {1: "open file <PATH>", 2: "read block <BLK>", 3: "write block <BLK>", 4: "close file"}
EYE = np.eye(5, dtype=np.float32)
VECTORS = {i: EYE[i - 1] for i in TEXTS}
NORMAL = [1, 2, 3, 4]


@pytest.fixture
def fp():
    clean = [[NORMAL] * 50, [NORMAL] * 49 + [[1, 3, 2, 4]]]
    return Fingerprinter(TEXTS, VECTORS, min_similarity=0.7).fit([NORMAL] * 200, clean)


def test_clean_window_has_no_change(fp):
    out = fp.fingerprint([NORMAL] * 50, {}, {})
    assert out["types"] == [] and describe(out) == ["No change found."]


def test_rewording_is_named_and_not_reported_as_a_frequency_change(fp):
    vector = 0.9 * EYE[1] + 0.2 * EYE[4]
    window = [[1, 1000, 3, 4]] * 25 + [NORMAL] * 25
    out = fp.fingerprint(window, {1000: "read chunk <BLK>"}, {1000: vector})
    assert out["types"] == ["reworded"]
    assert out["reworded"][0]["was_id"] == 2
    assert out["reworded"][0]["diff"] == "block -> chunk"


def test_new_message_does_not_look_like_an_order_change(fp):
    window = [[1, 2, 2000, 3, 4]] * 25 + [NORMAL] * 25
    out = fp.fingerprint(window, {2000: "lease renewed"}, {2000: EYE[4]})
    assert out["types"] == ["new_message"]


def test_rare_new_text_is_ignored(fp):
    window = [[1, 2, 2000, 3, 4]] * 2 + [NORMAL] * 48
    assert fp.fingerprint(window, {2000: "x"}, {2000: EYE[4]})["types"] == []


def test_frequency_change_names_the_message(fp):
    out = fp.fingerprint([[1, 2, 2, 2, 2, 3, 4]] * 50, {}, {})
    assert out["types"] == ["frequency"]
    assert out["frequency"][0]["id"] == 2


def test_order_change(fp):
    out = fp.fingerprint([[1, 3, 2, 4]] * 25 + [NORMAL] * 25, {}, {})
    assert out["types"] == ["sequence"]


def test_word_diff():
    assert word_diff("a b c", "a x c") == "b -> x"
    assert word_diff("a b", "a new b") == "+new"
    assert word_diff("a old b", "a b") == "-old"


def test_quieter_message_is_reported_once(fp):
    out = fp.fingerprint([[1, 3, 4]] * 25 + [NORMAL] * 25, {}, {})
    assert [e["id"] for e in out["frequency"]] == [2]  # the other shares rose only because of it
    assert out["frequency"][0]["share_now"] < out["frequency"][0]["share_before"]
    assert "less often" in describe(out)[0]


def test_frequency_operator_changes_counts_only():
    seqs = [[1, 2, 3, 4]] * 40 + [[1]] * 5
    df = pl.DataFrame(
        {
            "template_ids": seqs,
            "gaps_s": [[0.0] + [1.0] * (len(s) - 1) for s in seqs],
            "n_lines": [len(s) for s in seqs],
            "label": [0] * len(seqs),
        },
        schema_overrides={"template_ids": pl.List(pl.Int32), "gaps_s": pl.List(pl.Float32)},
    )
    assert FREQUENCY not in OPERATORS  # the older experiments keep their seven cases
    for seed in range(6):
        out, texts, report = mutate(df, TEXTS, FREQUENCY, 1.0, seed=seed)
        before = [t for s in seqs for t in s]
        after = [t for s in out["template_ids"].to_list() for t in s]
        assert texts == {}
        assert after.count(report["noisier"]) == 2 * before.count(report["noisier"])
        assert after.count(report["quieter"]) < before.count(report["quieter"])
        others = set(TEXTS) - {report["noisier"], report["quieter"]}
        assert all(after.count(t) == before.count(t) for t in others)
        assert out["n_lines"].min() >= 1
        for s, g, old in zip(out["template_ids"], out["gaps_s"], df["gaps_s"], strict=True):
            assert len(s) == len(g) and g[0] == 0 and g.sum() <= old.sum()
