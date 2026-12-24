import numpy as np
import polars as pl
import pytest

from driftsense.drift.driftbench import (
    COMPOUND_ID_STEP,
    NEW_ID_BASE,
    OPERATORS,
    UNKNOWN_ID,
    UNSEEN_ID_BASE,
    delete_word,
    insert_word,
    most_similar,
    mutate,
    mutate_compound,
    rate_schedule,
    replace_synonym,
    resolve,
)

TEMPLATES = {
    1: "Receiving block <BLK> src: /<IP> dest: /<IP>",
    2: "Received block <BLK> of size <NUM> from /<IP>",
    3: "Deleting block <BLK> file <PATH><BLK>",
    4: "PacketResponder <NUM> for block <BLK> <*>",
}


def _sessions():
    seqs = [[1, 2, 4, 3], [1, 1, 2, 4], [1, 2, 3], [2, 4]]
    return pl.DataFrame(
        {
            "template_ids": seqs,
            "gaps_s": [[0.0] + [1.0] * (len(s) - 1) for s in seqs],
            "n_lines": [len(s) for s in seqs],
            "label": [0, 0, 1, 0],
        },
        schema_overrides={"template_ids": pl.List(pl.Int32), "gaps_s": pl.List(pl.Float32)},
    )


def test_text_operators():
    rng = np.random.default_rng(0)
    inserted = insert_word("Deleting block <BLK>", rng)
    assert len(inserted.split()) == 4
    assert delete_word("Deleting block <BLK>", rng) in ("block <BLK>", "Deleting <BLK>")
    assert delete_word("<BLK> <IP>", rng) is None  # nothing safe to delete
    assert replace_synonym("Served block", np.random.default_rng(1)) in (
        "Sent block",
        "Served chunk",
    )
    assert replace_synonym("<BLK> <IP>", rng) is None


@pytest.mark.parametrize("operator", OPERATORS)
def test_every_operator_is_deterministic_and_keeps_labels(operator):
    a, texts_a, rep_a = mutate(_sessions(), TEMPLATES, operator, rate=0.5, seed=7)
    b, texts_b, rep_b = mutate(_sessions(), TEMPLATES, operator, rate=0.5, seed=7)
    assert a.equals(b) and texts_a == texts_b and rep_a == rep_b
    assert a["label"].to_list() == [0, 0, 1, 0]
    assert (a["n_lines"] == a["template_ids"].list.len()).all()
    assert (a["template_ids"].list.len() == a["gaps_s"].list.len()).all()


def test_rate_zero_changes_nothing():
    for operator in OPERATORS:
        out, texts, _ = mutate(_sessions(), TEMPLATES, operator, rate=0.0, seed=0)
        assert out["template_ids"].to_list() == _sessions()["template_ids"].to_list()


def test_synonym_gives_new_ids_with_new_text():
    out, texts, report = mutate(_sessions(), TEMPLATES, "synonym", rate=1.0, seed=0)
    assert all(t >= NEW_ID_BASE for s in out["template_ids"].to_list() for t in s)
    assert texts[NEW_ID_BASE + 3] != TEMPLATES[3]


def test_unseen_inserts_one_line_into_chosen_sessions():
    out, texts, report = mutate(_sessions(), TEMPLATES, "unseen", rate=1.0, seed=0)
    assert out["n_lines"].to_list() == [5, 5, 4, 3]
    assert all(sum(t >= UNSEEN_ID_BASE for t in s) == 1 for s in out["template_ids"].to_list())


def test_merge_uses_most_similar_template():
    assert most_similar(1, TEMPLATES) == 2  # "Receiving block" ~ "Received block"


def test_resolve_matches_known_text_or_marks_unknown():
    seqs = pl.DataFrame(
        {"template_ids": [[1, NEW_ID_BASE + 1, NEW_ID_BASE + 2]]},
        schema_overrides={"template_ids": pl.List(pl.Int32)},
    )
    new_texts = {
        NEW_ID_BASE + 1: "Receiving data block <BLK> src: /<IP> dest: /<IP>",  # truly new
        NEW_ID_BASE + 2: "Received block <BLK> of size <NUM> from /<IP>",  # same as id 2
    }
    ids_view = resolve(seqs, new_texts, TEMPLATES, keep_unknown_text=False)
    assert ids_view["template_ids"].to_list() == [[1, UNKNOWN_ID, 2]]
    assert ids_view["n_unknown"].to_list() == [1]
    text_view = resolve(seqs, new_texts, TEMPLATES, keep_unknown_text=True)
    assert text_view["template_ids"].to_list() == [[1, NEW_ID_BASE + 1, 2]]


def test_rate_is_the_share_of_lines_changed():
    big = pl.concat([_sessions()] * 500)
    _, _, report = mutate(big, TEMPLATES, "insert", rate=0.2, seed=0)
    assert abs(report["share_lines_with_new_text"] - 0.2) < 0.02


def test_split_creates_two_variants():
    _, texts, report = mutate(_sessions(), TEMPLATES, "split", rate=1.0, seed=0)
    assert all(len(v) == 2 for v in report["templates_changed"].values())


def test_dev_vocab_is_disjoint_from_test_vocab():
    from driftsense.drift.driftbench import VOCABS

    dev, final = VOCABS["dev"], VOCABS["final"]
    assert not set(dev.insert_words) & set(final.insert_words)
    assert not set(dev.unseen_messages) & set(final.unseen_messages)
    assert dev.synonyms.keys() & final.synonyms.keys()  # same words get replaced ...
    for word, new in dev.synonyms.items():  # ... but never by the same replacement
        assert new != final.synonyms.get(word)
    assert not set(dev.synonyms.values()) & set(final.synonyms.values())


def test_vocab_changes_wording_but_default_is_unchanged():
    s = _sessions()
    default, texts_default, _ = mutate(s, TEMPLATES, "synonym", 1.0, seed=3)
    final, texts_final, _ = mutate(s, TEMPLATES, "synonym", 1.0, seed=3, vocab="final")
    dev, texts_dev, rep = mutate(s, TEMPLATES, "synonym", 1.0, seed=3, vocab="dev")
    assert texts_default == texts_final and default["template_ids"].to_list() == (
        final["template_ids"].to_list()
    )
    assert texts_dev != texts_final and rep["vocab"] == "dev"
    _, unseen_dev, _ = mutate(s, TEMPLATES, "unseen", 1.0, seed=3, vocab="dev")
    _, unseen_final, _ = mutate(s, TEMPLATES, "unseen", 1.0, seed=3)
    assert not set(unseen_dev.values()) & set(unseen_final.values())
    with pytest.raises(ValueError):
        mutate(s, TEMPLATES, "synonym", 0.5, vocab="nope")


def test_compound_of_one_operator_equals_mutate():
    for op in OPERATORS:
        a, ta, _ = mutate(_sessions(), TEMPLATES, op, 0.5, seed=4)
        b, tb, _ = mutate_compound(_sessions(), TEMPLATES, (op,), 0.5, seed=4)
        assert a.equals(b) and ta == tb


def test_compound_keeps_every_new_text_apart():
    out, texts, reports = mutate_compound(
        _sessions(), TEMPLATES, ("unseen", "synonym", "insert", "split"), 0.5, seed=0
    )
    assert [r["operator"] for r in reports] == ["synonym", "insert", "split", "unseen"]
    used = {t for s in out["template_ids"].to_list() for t in s if t >= NEW_ID_BASE}
    assert used <= set(texts)
    assert len({t // COMPOUND_ID_STEP for t in used}) >= 3  # several operators left a trace
    synonym = mutate(_sessions(), TEMPLATES, "synonym", 0.5, seed=0)[1]
    assert all(texts[i] == text for i, text in synonym.items())
    with pytest.raises(ValueError):
        mutate_compound(_sessions(), TEMPLATES, ("synonym", "nope"), 0.5)


def test_rate_schedules():
    step, ramp, spike = (rate_schedule(k, 100, 0.4) for k in ("step", "ramp", "spike"))
    for rates in (step, ramp, spike):
        assert len(rates) == 100 and rates[:20].max() == 0 and rates.max() == pytest.approx(0.4)
    assert step[20:].min() == pytest.approx(0.4)
    assert np.all(np.diff(ramp) >= 0) and ramp[20] == pytest.approx(0.05)
    assert np.flatnonzero(spike).tolist() == list(range(40, 60))


def test_per_session_rates_change_only_sessions_with_a_rate():
    s = _sessions()
    for op in OPERATORS:
        out, _, _ = mutate(s, TEMPLATES, op, np.array([0.0, 0.0, 1.0, 1.0]), seed=0)
        before, after = s["template_ids"].to_list(), out["template_ids"].to_list()
        assert before[:2] == after[:2] and before[2:] != after[2:]
