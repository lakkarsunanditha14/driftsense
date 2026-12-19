import polars as pl

from driftsense.data.bgl import parse_chunk
from driftsense.evaluate.run_e5 import few_shot_sample, offset_ids

RAW = [
    "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 "
    "R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected\n",
    "KERNDTLB 1117838571 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.51.000001 "
    "R02-M1-N0-C:J12-U11 RAS KERNEL FATAL data TLB error interrupt\n",
    "garbage line\n",
]


def test_parse_chunk_labels_and_drops_malformed():
    frame = parse_chunk(RAW, first_line_id=10)
    assert frame["label"].to_list() == [0, 1]
    assert frame["line_id"].to_list() == [10, 11]
    assert frame["content"][1] == "data TLB error interrupt"


def test_few_shot_sample_is_stratified():
    train = pl.DataFrame({"label": [0] * 900 + [1] * 100, "start": list(range(1000))})
    few = few_shot_sample(train, 0.05, seed=0)
    assert few["label"].value_counts().sort("label")["count"].to_list() == [45, 5]


def test_offset_ids_keeps_unknown():
    s = pl.DataFrame({"template_ids": [[1, -1, 3]]})
    assert offset_ids(s, 100)["template_ids"].to_list() == [[101, -1, 103]]
