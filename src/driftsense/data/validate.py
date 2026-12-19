"""Phase 3, Step P3.5a: data contracts for the session table.

Two layers of checks:
1. Column rules with Pandera (types, allowed values, unique IDs, no nulls).
2. Cross-column and cross-row rules in plain Polars, the things a column schema
   cannot express:
     * list lengths agree with n_lines
     * time gaps are never negative, start <= end
     * splits are truly chronological (every train session starts before every val one ...)

If anything is wrong, `validate_sessions` raises `DataValidationError` and the pipeline
stops, so a bad table never reaches model training.

Run:
    uv run python -m driftsense.data.validate data/processed/hdfs_sessions.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandera.polars as pa
import polars as pl

SPLIT_ORDER = ("train", "val", "calib", "test")


class DataValidationError(ValueError):
    """Raised when the session table breaks a data contract."""


class SessionSchema(pa.DataFrameModel):
    block_id: str = pa.Field(unique=True, str_matches=r"^blk_-?\d+$")
    split: str = pa.Field(isin=list(SPLIT_ORDER))
    label: pl.Int8 = pa.Field(isin=[0, 1])
    n_lines: pl.UInt32 = pa.Field(ge=1)
    n_unknown: pl.UInt32 = pa.Field(ge=0)
    duration_s: pl.Int64 = pa.Field(ge=0)

    class Config:
        strict = False  # list columns are checked below in plain Polars


class WindowSessionSchema(SessionSchema):
    """BGL: sessions are fixed time windows, named win_<unix minute>."""

    block_id: str = pa.Field(unique=True, str_matches=r"^win_\d+$")


def _consistency_problems(sessions: pl.DataFrame) -> list[str]:
    problems: list[str] = []

    for column in ("template_ids", "gaps_s", "line_ids"):
        bad = sessions.filter(pl.col(column).list.len() != pl.col("n_lines")).height
        if bad:
            problems.append(f"{bad} sessions where len({column}) != n_lines")

    bad = sessions.filter(pl.col("gaps_s").list.min() < 0).height
    if bad:
        problems.append(f"{bad} sessions with negative time gaps")

    bad = sessions.filter(pl.col("start") > pl.col("end")).height
    if bad:
        problems.append(f"{bad} sessions where start > end")

    bad = sessions.filter(pl.col("n_unknown") > pl.col("n_lines")).height
    if bad:
        problems.append(f"{bad} sessions where n_unknown > n_lines")

    bounds = sessions.group_by("split").agg(
        pl.col("start").min().alias("first"), pl.col("start").max().alias("last")
    )
    bounds_by_split = {row["split"]: row for row in bounds.iter_rows(named=True)}
    present = [s for s in SPLIT_ORDER if s in bounds_by_split]
    for earlier, later in zip(present, present[1:], strict=False):
        if bounds_by_split[earlier]["last"] >= bounds_by_split[later]["first"]:
            problems.append(f"split '{earlier}' overlaps in time with '{later}'")

    return problems


def validate_sessions(sessions: pl.DataFrame, schema=SessionSchema) -> pl.DataFrame:
    """Return the table unchanged if valid; raise DataValidationError otherwise."""
    try:
        schema.validate(sessions, lazy=True)
    except (pa.errors.SchemaError, pa.errors.SchemaErrors) as error:
        raise DataValidationError(f"schema check failed:\n{error}") from error

    problems = _consistency_problems(sessions)
    if problems:
        raise DataValidationError("consistency check failed:\n- " + "\n- ".join(problems))
    return sessions


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the HDFS session table.")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    sessions = pl.read_parquet(args.path)
    validate_sessions(sessions)
    print(f"OK: {sessions.height:,} sessions passed all data checks.")


if __name__ == "__main__":
    main()
