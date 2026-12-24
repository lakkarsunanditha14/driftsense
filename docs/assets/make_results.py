"""README result pictures, drawn from results/ (plain SVG, light and dark version).

uv run python docs/assets/make_results.py
"""

from __future__ import annotations

import json
from statistics import mean

from make_architecture import THEMES
from make_assets import OUT, RESULTS

FONT = "font-family=\"-apple-system,'Segoe UI',Helvetica,Arial,sans-serif\""
RATES = (0.0, 0.05, 0.1, 0.2, 0.3)
MODELS = [  # (name, key)
    ("DriftSense v1.1", "v1.1"),
    ("DriftSense v1.0", "driftsense"),
    ("LightGBM", "lightgbm"),
    ("Isolation Forest", "iforest_unsup"),
    ("PCA", "pca_semi"),
    ("DeepLog", "deeplog"),
]
CHANGES = [
    ("Unchanged logs", "clean"),
    ("Reworded", "synonym"),
    ("Word added", "insert"),
    ("Word removed", "delete"),
    ("Split in two", "split"),
    ("Merged", "merge"),
    ("New message", "unseen"),
    ("Reordered", "order"),
]
LINES = {  # model -> colour in the light and the dark version
    "v1.1": ("#2563eb", "#3b82f6"),
    "driftsense": ("#0a9080", "#0fa897"),
    "lightgbm": ("#c2410c", "#ea6a1f"),
    "deeplog": ("#7d8590", "#7d8590"),
}


def _json(*parts: str):
    return json.loads(RESULTS.joinpath(*parts).read_text(encoding="utf-8"))


def scores() -> tuple[dict, list[dict]]:
    """Mean F1 by (model, change, rate), and the ten single runs of v1.1."""
    f1 = {
        (r["model"], r["operator"], r["rate"]): r["f1_mean"]
        for r in _json("E2_driftbench", "results.json")["summary"]
    }
    runs = []
    for seed in range(10):
        folder = "E9_augment" if seed < 5 else "E9_augment_seeds5to9"
        rows = _json(folder, f"partial_seed{seed}.json")
        runs.append(
            {(r["operator"], r["rate"]): r["f1"] for r in rows if r["model"] == "driftsense_aug"}
        )
    for case in runs[0]:
        f1[("v1.1", *case)] = mean(run[case] for run in runs)
    return f1, runs


def value(f1: dict, model: str, change: str, rate: float) -> float:
    return f1[(model, "clean", 0.0) if rate == 0 or change == "clean" else (model, change, rate)]


def svg(height: int, title: str, body: list[str]) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" role="img" '
            f"{FONT}>",
            f"<title>{title}</title>",
            *body,
            "</svg>\n",
        ]
    )


def mix(low: str, high: str, share: float) -> str:
    pairs = [(int(low[i : i + 2], 16), int(high[i : i + 2], 16)) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a + (b - a) * share):02x}" for a, b in pairs)


def heatmap(dark: bool, t: dict[str, str]) -> str:
    """One cell per model and change: the darker (or brighter) the cell, the higher F1."""
    f1, _ = scores()
    left, top, w, h = 150, 76, 139, 42
    low, high = ("#1b2430", "#2f6fe0") if dark else ("#eaf1fc", "#1d4ed8")
    body = []
    for c, (name, key) in enumerate(MODELS):
        ours = c == 0
        cx = left + c * w + w / 2
        body.append(
            f'<text x="{cx}" y="{top - 14}" text-anchor="middle" font-size="14.5" '
            f'font-weight="{700 if ours else 400}" fill="{t["ink"]}">{name}</text>'
        )
        for r, (_, change) in enumerate(CHANGES):
            v = value(f1, key, change, 0.2)
            ink = "#ffffff" if dark or v > 0.65 else t["ink"]
            body.append(
                f'<rect x="{left + c * w + 2}" y="{top + r * h + 2}" width="{w - 4}" '
                f'height="{h - 4}" rx="6" fill="{mix(low, high, v)}"/>'
                f'<text x="{cx}" y="{top + r * h + 26.5}" text-anchor="middle" font-size="15.5" '
                f'font-weight="{700 if ours else 400}" fill="{ink}">{v:.3f}</text>'
            )
    for r, (name, _) in enumerate(CHANGES):
        body.append(
            f'<text x="{left - 14}" y="{top + r * h + 26}" text-anchor="end" font-size="14.5" '
            f'fill="{t["ink"]}">{name}</text>'
        )
    body.append(
        f'<text x="8" y="26" font-size="18" font-weight="700" fill="{t["ink"]}">'
        "Only one column stays full"
        f'<tspan dx="10" font-size="14.5" font-weight="400" fill="{t["muted"]}">'
        "test F1 with 20% of the logs changed, stronger colour is better</tspan></text>"
        f'<rect x="{left}" y="{top}" width="{w}" height="{h * len(CHANGES)}" rx="9" fill="none" '
        f'stroke="{t["blue"]}" stroke-width="2"/>'
    )
    return svg(top + h * len(CHANGES) + 8, "Test F1 of six models under seven log changes", body)


def curves(dark: bool, t: dict[str, str]) -> str:
    """F1 as more and more of the logs change."""
    f1, runs = scores()
    w, gap, left, top, height = 280, 40, 40, 106, 190
    names = dict(MODELS)
    names = {key: name for name, key in names.items()}
    body = [
        f'<text x="8" y="26" font-size="18" font-weight="700" fill="{t["ink"]}">'
        "What happens as an update spreads"
        f'<tspan dx="10" font-size="14.5" font-weight="400" fill="{t["muted"]}">'
        "test F1 against the share of logs changed</tspan></text>"
    ]
    at = 8
    for key, colours in LINES.items():
        body.append(
            f'<path d="M{at} 53h24" stroke="{colours[dark]}" stroke-width="4" '
            'stroke-linecap="round"/>'
            f'<text x="{at + 32}" y="58" font-size="14.5" fill="{t["ink"]}">{names[key]}</text>'
        )
        at += 62 + 7 * len(names[key])
    body.append(
        f'<rect x="{at}" y="45" width="24" height="16" rx="3" fill="{LINES["v1.1"][dark]}" '
        f'fill-opacity=".18"/><text x="{at + 32}" y="58" font-size="14.5" '
        f'fill="{t["muted"]}">lowest to highest v1.1 run</text>'
    )
    for p, (title, change) in enumerate(
        (("Reworded", "synonym"), ("Merged", "merge"), ("New message", "unseen"))
    ):
        x0 = left + p * (w + gap)

        def px(rate: float, x0: int = x0) -> float:
            return x0 + 6 + (w - 12) * rate / 0.3

        def py(v: float) -> float:
            return top + height * (1 - v)

        body.append(
            f'<text x="{x0}" y="{top - 14}" font-size="15.5" font-weight="700" '
            f'fill="{t["ink"]}">{title}</text>'
        )
        for tick in (0, 0.5, 1):
            body.append(
                f'<path d="M{x0} {py(tick)}h{w}" stroke="{t["line"]}"/>'
                f'<text x="{x0 - 8}" y="{py(tick) + 5}" text-anchor="end" font-size="13" '
                f'fill="{t["muted"]}">{tick:g}</text>'
            )
        for rate in (0, 0.1, 0.2, 0.3):
            body.append(
                f'<text x="{px(rate):.1f}" y="{top + height + 21}" text-anchor="middle" '
                f'font-size="13" fill="{t["muted"]}">{rate:.0%}</text>'
            )
        band = []
        for pick, rates in ((max, RATES), (min, RATES[::-1])):
            for rate in rates:
                case = ("clean", 0.0) if rate == 0 else (change, rate)
                band.append(f"{px(rate):.1f} {py(pick(run[case] for run in runs)):.1f}")
        body.append(
            f'<polygon points="{" ".join(band)}" fill="{LINES["v1.1"][dark]}" fill-opacity=".18"/>'
        )
        for key in reversed(LINES):
            colour = LINES[key][dark]
            points = [(px(rate), py(value(f1, key, change, rate))) for rate in RATES]
            body.append(
                f'<polyline points="{" ".join(f"{a:.1f} {b:.1f}" for a, b in points)}" '
                f'fill="none" stroke="{colour}" stroke-width="{3.2 if key == "v1.1" else 2.2}" '
                'stroke-linejoin="round"/>'
                + "".join(
                    f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{colour}" '
                    f'stroke="{t["card"]}" stroke-width="1.5"/>'
                    for a, b in points
                )
            )
    return svg(top + height + 32, "Test F1 as 0 to 30% of the logs change", body)


def findings() -> list[tuple[str, tuple[str, str], list[tuple[str, float]], str]]:
    """(title, two lines of text, bars, unit) of the three finding cards."""
    e8, e5 = _json("E8_ablations", "results.json"), _json("E5_bgl", "results.json")
    e12 = _json("E12_impact", "results.json")["estimates"]

    def ablation(variant: str) -> float:
        return mean(r["synonym@0.2_f1"] for r in e8 if r["variant"] == variant)

    def bgl(model: str) -> float:
        return mean(r["f1"] for r in e5 if (r["model"], r["setting"]) == (model, "full"))

    impact = next(v for k, v in e12.items() if "undo and compare" in k and "Impact" in k)
    alarm = next(v for k, v in e12.items() if k.startswith("Drift monitor alarm"))
    return [
        (
            "Meaning does the work",
            ("Swap the embeddings for plain", "IDs and rewording breaks it."),
            [("With meaning", ablation("full")), ("With IDs", ablation("no_semantic"))],
            "F1, reworded logs",
        ),
        (
            "Impact beats a plain alarm",
            ("The impact score rises and falls", "with the real F1 loss."),
            [("Impact score", impact["all"]["spearman"]), ("Alarm", alarm["all"]["spearman"])],
            "rank correlation with the loss",
        ),
        (
            "Real drift is still hard",
            ("On BGL, a second system,", "LightGBM gives better alerts."),
            [("DriftSense", bgl("driftsense")), ("LightGBM", bgl("lightgbm"))],
            "F1, BGL logs",
        ),
    ]


def finding_cards(dark: bool, t: dict[str, str]) -> str:
    w, gap = 314, 25
    body = []
    for i, (title, text, bars, unit) in enumerate(findings()):
        x0 = 4 + i * (w + gap)
        body.append(
            f'<rect x="{x0}" y="4" width="{w}" height="220" rx="12" fill="{t["card"]}" '
            f'stroke="{t["line"]}" stroke-width="1.3"/>'
            f'<text x="{x0 + 18}" y="36" font-size="17.5" font-weight="700" '
            f'fill="{t["ink"]}">{title}</text>'
            + "".join(
                f'<text x="{x0 + 18}" y="{60 + 19 * j}" font-size="14.5" '
                f'fill="{t["muted"]}">{line}</text>'
                for j, line in enumerate(text)
            )
        )
        best = max(v for _, v in bars)
        for j, (name, v) in enumerate(bars):
            y = 112 + 40 * j
            colour = t["blue"] if j == 0 else t["dot"]
            body.append(
                f'<text x="{x0 + 18}" y="{y}" font-size="14.5" fill="{t["ink"]}">{name}</text>'
                f'<text x="{x0 + w - 18}" y="{y}" text-anchor="end" font-size="15.5" '
                f'font-weight="{700 if v == best else 400}" fill="{t["ink"]}">{v:.3f}</text>'
                f'<rect x="{x0 + 18}" y="{y + 8}" width="{w - 36}" height="9" rx="4.5" '
                f'fill="{t["inset"]}"/><rect x="{x0 + 18}" y="{y + 8}" '
                f'width="{(w - 36) * v:.1f}" height="9" rx="4.5" fill="{colour}"/>'
            )
        body.append(f'<text x="{x0 + 18}" y="206" font-size="13" fill="{t["muted"]}">{unit}</text>')
    return svg(228, "Three findings", body)


def main() -> None:
    for name, theme in THEMES.items():
        dark = name == "dark"
        for stem, draw in (("heatmap", heatmap), ("curves", curves), ("findings", finding_cards)):
            path = OUT / f"{stem}_{name}.svg"
            path.write_text(draw(dark, theme), encoding="utf-8", newline="\n")
            print("wrote", path.name)
    for title, _, bars, unit in findings():
        print(title, [(n, round(v, 3)) for n, v in bars], unit)


if __name__ == "__main__":
    main()
