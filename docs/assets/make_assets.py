"""README charts, drawn from the saved result files (plain SVG, light and dark version).

uv run python docs/assets/make_assets.py
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parents[1] / "results"
CHANGES = ("insert", "delete", "synonym", "split", "merge", "unseen", "order")
CASES = [("clean", 0.0)] + [(change, 0.2) for change in CHANGES]
THEMES = {
    "light": {"ink": "#1f2328", "muted": "#59636e", "grid": "#d1d9e0", "us": "#0969da"},
    "dark": {"ink": "#f0f6fc", "muted": "#9198a1", "grid": "#3d444d", "us": "#4493f8"},
}


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean_and_worst() -> list[tuple[str, float, float]]:
    """(model, clean F1, lowest F1 over clean and the seven changes at 20%), means over runs."""
    table = {
        (r["model"], r["operator"], r["rate"]): r["f1_mean"]
        for r in _json(RESULTS / "E2_driftbench" / "results.json")["summary"]
    }
    runs = []
    for seed in range(10):  # DriftSense v1.1
        folder = "E9_augment" if seed < 5 else "E9_augment_seeds5to9"
        rows = _json(RESULTS / folder / f"partial_seed{seed}.json")
        runs.append(
            {(r["operator"], r["rate"]): r["f1"] for r in rows if r["model"] == "driftsense_aug"}
        )
    out = [("DriftSense v1.1", [mean(run[case] for run in runs) for case in CASES])]
    for name, key in (
        ("Isolation Forest", "iforest_unsup"),
        ("DriftSense v1.0", "driftsense"),
        ("LightGBM", "lightgbm"),
        ("PCA", "pca_semi"),
        ("DeepLog", "deeplog"),
    ):
        out.append((name, [table[(key, *case)] for case in CASES]))
    return sorted(((n, f1[0], min(f1)) for n, f1 in out), key=lambda row: -row[2])


def worst_case_svg(theme: dict[str, str]) -> str:
    left, width, top, step = 170, 600, 92, 40
    rows = clean_and_worst()
    bottom = top + step * len(rows) - 12

    def x(value: float) -> float:
        return left + width * value

    summary = "; ".join(f"{n}: clean {c:.3f}, worst {w:.3f}" for n, c, w in rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 {bottom + 48}" role="img" '
        'font-family="-apple-system,\'Segoe UI\',Helvetica,Arial,sans-serif" font-size="14">',
        f"<title>F1 on clean logs and in the worst log change. {summary}</title>",
        f'<text x="20" y="26" font-size="17" font-weight="600" fill="{theme["ink"]}">'
        "How far does F1 fall when 20% of the logs change?</text>",
        f'<g fill="{theme["muted"]}">',
        f'<circle cx="26" cy="52" r="5" fill="none" stroke="{theme["muted"]}" stroke-width="2"/>',
        '<text x="38" y="57">clean logs</text>',
        '<circle cx="136" cy="52" r="6"/>',
        '<text x="148" y="57">worst of seven kinds of change</text></g>',
    ]
    for tick in (0, 0.25, 0.5, 0.75, 1):
        parts.append(
            f'<path d="M{x(tick)} {top - 14}V{bottom}" stroke="{theme["grid"]}"/>'
            f'<text x="{x(tick)}" y="{bottom + 20}" text-anchor="middle" font-size="12" '
            f'fill="{theme["muted"]}">{tick:g}</text>'
        )
    parts.append(
        f'<text x="{x(0.5)}" y="{bottom + 40}" text-anchor="middle" font-size="12" '
        f'fill="{theme["muted"]}">Test F1 on HDFS, mean over training runs</text>'
    )
    for i, (name, clean, worst) in enumerate(rows):
        y = top + i * step
        best = name == "DriftSense v1.1"
        colour = theme["us"] if best else theme["muted"]
        weight = 700 if best else 400
        parts.append(
            f'<text x="{left - 16}" y="{y + 5}" text-anchor="end" font-weight="{weight}" '
            f'fill="{theme["ink"]}">{name}</text>'
            f'<path d="M{x(worst):.1f} {y}H{x(clean) - 6:.1f}" stroke="{colour}" '
            f'stroke-width="{3 if best else 2}" opacity="{1 if best else 0.55}"/>'
            f'<circle cx="{x(clean):.1f}" cy="{y}" r="5" fill="none" stroke="{colour}" '
            'stroke-width="2"/>'
            f'<circle cx="{x(worst):.1f}" cy="{y}" r="6" fill="{colour}"/>'
            f'<text x="{x(worst):.1f}" y="{y - 11}" text-anchor="middle" font-size="12" '
            f'font-weight="{weight}" fill="{theme["ink"]}">{worst:.3f}</text>'
            f'<text x="{x(clean) + 13:.1f}" y="{y + 4}" font-size="12" '
            f'fill="{theme["muted"]}">{clean:.3f}</text>'
        )
    return "\n".join([*parts, "</svg>"]) + "\n"


def main() -> None:
    for name, theme in THEMES.items():
        path = OUT / f"worst_case_{name}.svg"
        path.write_text(worst_case_svg(theme), encoding="utf-8", newline="\n")
        print("wrote", path.name)
    for row in clean_and_worst():
        print("{}: clean {:.3f}, worst {:.3f}".format(*row))


if __name__ == "__main__":
    main()
