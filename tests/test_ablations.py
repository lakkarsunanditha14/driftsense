import polars as pl

from driftsense.evaluate.run_ablations import random_split


def test_random_split_keeps_sizes_and_mixes_time():
    sessions = pl.DataFrame({"start": list(range(1000)), "split": ["x"] * 1000})
    out = random_split(sessions, seed=0)
    counts = dict(out.group_by("split").len().iter_rows())
    assert counts == {"train": 600, "val": 100, "calib": 100, "test": 200}
    test_starts = out.filter(pl.col("split") == "test")["start"]
    assert test_starts.min() < 100 and test_starts.max() > 900  # not a time block
