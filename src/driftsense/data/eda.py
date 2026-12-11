"""Phase 3, Step P3.5b: exploratory data analysis (EDA) for HDFS sessions.

Produces three charts and a Markdown summary for the report:

    fig1_anomaly_rate_over_time.png   hourly anomaly rate across all four splits
    fig2_session_length.png           session length, normal vs anomaly (TRAIN only)
    fig3_template_anomaly_rate.png    P(anomaly | template appears)      (TRAIN only)
    eda_hdfs.md                       the numbers behind the charts

Rule: anything that could influence model design (figures 2 and 3) uses the training
split only, so we never "peek" at test data. Figure 1 is descriptive (it documents the
base-rate drift over time) and is not used to tune anything.

Run:
    uv run python -m driftsense.data.eda --sessions data/processed/hdfs_sessions.parquet \
        --templates data/interim/hdfs_templates.json --out results/eda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

# Reference palette (categorical slots 1 and 2) and text inks.
NORMAL_COLOR = "#257de0"
ANOMALY_COLOR = "#f47230"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
SPLIT_SHADES = {"train": "#ffffff", "val": "#f4f4f4", "calib": "#ebebeb", "test": "#f4f4f4"}


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_MUTED)
    ax.set_ylabel(ylabel, color=TEXT_MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED)


def anomaly_rate_over_time(sessions: pl.DataFrame) -> pl.DataFrame:
    return (
        sessions.sort("start")
        .group_by_dynamic("start", every="1h")
        .agg(pl.col("label").mean().alias("anomaly_rate"), pl.len().alias("sessions"))
        # Add the missing hours, then blank out hours with < 100 sessions, so the chart
        # shows a gap instead of drawing a misleading straight line across them.
        .upsample(time_column="start", every="1h")
        .with_columns(pl.when(pl.col("sessions").fill_null(0) >= 100).then(pl.col("anomaly_rate")))
    )


def template_anomaly_rates(train: pl.DataFrame, templates: dict) -> pl.DataFrame:
    """For each template: how many train sessions contain it, and what share are anomalies."""
    rates = (
        train.select("label", pl.col("template_ids").list.unique())
        .explode("template_ids")
        .group_by(pl.col("template_ids").alias("template_id"))
        .agg(pl.len().alias("sessions"), pl.col("label").mean().alias("anomaly_rate"))
    )
    names = pl.DataFrame(
        {
            "template_id": [int(k) for k in templates],
            "template": [v["template"] for v in templates.values()],
        },
        schema={"template_id": pl.Int32, "template": pl.Utf8},
    )
    return rates.join(names, on="template_id", how="left").sort("anomaly_rate", descending=True)


def plot_rate_over_time(hourly: pl.DataFrame, sessions: pl.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    bounds = sessions.group_by("split").agg(
        pl.col("start").min().alias("a"), pl.col("start").max().alias("b")
    )
    for row in bounds.iter_rows(named=True):
        ax.axvspan(row["a"], row["b"], color=SPLIT_SHADES[row["split"]], zorder=0)
        ax.text(
            row["a"],
            1.0,
            f" {row['split']}",
            transform=ax.get_xaxis_transform(),
            va="top",
            fontsize=9,
            color=TEXT_MUTED,
        )
    rate = (hourly["anomaly_rate"] * 100).fill_null(float("nan")).to_list()
    ax.plot(
        hourly["start"].to_list(), rate, color=NORMAL_COLOR, linewidth=2, marker="o", markersize=4
    )
    _style(
        ax,
        "Anomaly rate per hour (gaps = hours with < 100 sessions)",
        "Session start time",
        "Anomalous sessions (%)",
    )
    ax.set_ylim(bottom=0)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_session_length(train: pl.DataFrame, path: Path, clip: int = 60) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = range(0, clip + 2)
    for label, name, color in ((0, "Normal", NORMAL_COLOR), (1, "Anomaly", ANOMALY_COLOR)):
        lengths = train.filter(pl.col("label") == label)["n_lines"].clip(upper_bound=clip)
        ax.hist(
            lengths.to_list(),
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2,
            color=color,
            label=name,
        )
    _style(
        ax,
        f"Session length, train split (clipped at {clip})",
        "Lines per session",
        "Share of sessions",
    )
    ax.legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_template_rates(rates: pl.DataFrame, path: Path, min_sessions: int = 50) -> None:
    shown = rates.filter(pl.col("sessions") >= min_sessions).sort("anomaly_rate")
    labels = [
        (t if len(t) <= 55 else t[:52] + "...") if t else "UNKNOWN"
        for t in shown["template"].fill_null("UNKNOWN").to_list()
    ]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.28 * len(labels))))
    ax.barh(labels, shown["anomaly_rate"] * 100, color=ANOMALY_COLOR, height=0.6)
    _style(
        ax,
        "Anomaly share when a template appears (train)",
        f"Anomalous sessions containing the template (%), templates in >= {min_sessions} sessions",
        "",
    )
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_summary(sessions, train, hourly, rates, path: Path) -> None:
    per_split = (
        sessions.group_by("split")
        .agg(pl.len().alias("n"), pl.col("label").sum().alias("anom"))
        .with_columns((pl.col("anom") / pl.col("n") * 100).round(2).alias("rate"))
    )
    order = {"train": 0, "val": 1, "calib": 2, "test": 3}
    per_split = per_split.sort(pl.col("split").replace_strict(order))
    length = (
        train.group_by("label")
        .agg(
            pl.col("n_lines").median().alias("median"),
            pl.col("n_lines").quantile(0.99).alias("p99"),
        )
        .sort("label")
    )
    always_anomalous = rates.filter((pl.col("anomaly_rate") == 1.0) & (pl.col("sessions") >= 50))
    short = train.filter(pl.col("n_lines") <= 4)
    short_share_of_anomalies = short["label"].sum() / max(train["label"].sum(), 1) * 100
    short_anomaly_rate = short["label"].mean() * 100 if short.height else 0.0

    lines = [
        "# HDFS exploratory data analysis",
        "",
        "Generated by `driftsense.data.eda`. Figures 2-3 use the **train split only**.",
        "",
        "## Sessions and anomalies per split",
        "",
        "| Split | Sessions | Anomalies | Anomaly rate |",
        "|---|---|---|---|",
        *[
            f"| {r['split']} | {r['n']:,} | {r['anom']:,} | {r['rate']}% |"
            for r in per_split.iter_rows(named=True)
        ],
        "",
        f"Hourly anomaly rate ranges from {hourly['anomaly_rate'].min() * 100:.2f}% to "
        f"{hourly['anomaly_rate'].max() * 100:.2f}% (hours with >= 100 sessions).",
        "",
        "![Anomaly rate over time](fig1_anomaly_rate_over_time.png)",
        "",
        "## Session length (train)",
        "",
        "| Label | Median lines | 99th percentile |",
        "|---|---|---|",
        *[
            f"| {'Anomaly' if r['label'] else 'Normal'} | {r['median']:.0f} | {r['p99']:.0f} |"
            for r in length.iter_rows(named=True)
        ],
        "",
        f"Very short sessions (<= 4 lines) hold {short_share_of_anomalies:.1f}% of all train "
        f"anomalies, and {short_anomaly_rate:.1f}% of such short sessions are anomalous. "
        "Session length alone is therefore a strong signal, which the baselines will use.",
        "",
        "![Session length](fig2_session_length.png)",
        "",
        "## Templates and anomalies (train)",
        "",
        f"{always_anomalous.height} templates (seen in >= 50 train sessions) appear **only** in "
        "anomalous sessions. Simple models can exploit these directly, which is why strong "
        "simple baselines (PCA, LightGBM) are mandatory.",
        "",
        "| Template | Train sessions | Anomaly rate |",
        "|---|---|---|",
        *[
            f"| `{r['template']}` | {r['sessions']:,} | {r['anomaly_rate'] * 100:.1f}% |"
            for r in rates.filter(pl.col("sessions") >= 50).head(12).iter_rows(named=True)
        ],
        "",
        "![Template anomaly rate](fig3_template_anomaly_rate.png)",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA charts for HDFS sessions.")
    parser.add_argument("--sessions", type=Path, required=True)
    parser.add_argument("--templates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sessions = pl.read_parquet(args.sessions)
    train = sessions.filter(pl.col("split") == "train")
    templates = json.loads(args.templates.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)

    hourly = anomaly_rate_over_time(sessions)
    rates = template_anomaly_rates(train, templates)
    plot_rate_over_time(hourly, sessions, args.out / "fig1_anomaly_rate_over_time.png")
    plot_session_length(train, args.out / "fig2_session_length.png")
    plot_template_rates(rates, args.out / "fig3_template_anomaly_rate.png")
    write_summary(sessions, train, hourly, rates, args.out / "eda_hdfs.md")
    print(f"Wrote 3 figures and eda_hdfs.md to {args.out}")


if __name__ == "__main__":
    main()
