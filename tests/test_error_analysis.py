import polars as pl

from driftsense.evaluate.run_error_analysis import insert_line


def test_insert_line_adds_exactly_one_line():
    s = pl.DataFrame(
        {"template_ids": [[1, 2, 3], [4]], "gaps_s": [[0.0, 1.0, 1.0], [0.0]], "n_lines": [3, 1]},
        schema_overrides={"template_ids": pl.List(pl.Int32), "gaps_s": pl.List(pl.Float32)},
    )
    out = insert_line(s, 9, seed=0)
    assert out["n_lines"].to_list() == [4, 2]
    assert all(seq.count(9) == 1 for seq in out["template_ids"].to_list())
    assert (out["template_ids"].list.len() == out["gaps_s"].list.len()).all()
