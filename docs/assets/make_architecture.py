"""README architecture picture with the main results (plain SVG, light and dark version).

uv run python docs/assets/make_architecture.py

The four small drawings only illustrate the steps. The result numbers are read from results/.
"""

from __future__ import annotations

import json

from make_assets import OUT, RESULTS, clean_and_worst

THEMES = {
    "light": {
        "ink": "#1f2328",
        "muted": "#59636e",
        "card": "#ffffff",
        "inset": "#f3f6fa",
        "line": "#d1d9e0",
        "dot": "#afb8c1",
        "blue": "#2563eb",
        "teal": "#0f766e",
        "amber": "#b45309",
        "red": "#dc2626",
    },
    "dark": {
        "ink": "#f0f6fc",
        "muted": "#9198a1",
        "card": "#151b23",
        "inset": "#0d1117",
        "line": "#3d444d",
        "dot": "#59636e",
        "blue": "#58a6ff",
        "teal": "#2dd4bf",
        "amber": "#fbbf24",
        "red": "#f87171",
    },
}
W, GAP, LEFT = 226, 26, 9  # card width, space between cards, first card
ROW1, ROW2, ROW3 = 44, 316, 496  # top of each row
H1, H2, H3 = 206, 108, 128
MONO = "ui-monospace,SFMono-Regular,Consolas,monospace"
DETECT = [
    ("Log lines", ("parsed by Drain and", "grouped into sessions")),
    ("Meaning", ("MiniLM turns each message", "into a vector")),
    ("Session score", ("a small Transformer with", "77k parameters")),
    ("Alert", ("shown with the log lines", "behind it")),
]
WATCH = [  # icons are 24 x 24 outlines
    (
        "Drift monitor",
        ("do the logs still look", "normal? No labels used"),
        "M3 12h4l3-8 4 16 3-8h4",
    ),
    (
        "What changed?",
        ("reworded, new, more", "frequent or reordered"),
        "M10.5 4a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zM15.5 15.5L21 21",
    ),
    (
        "Impact",
        ("do the alerts depend", "on the new wording?"),
        "M12 4v16M7 20h10M4 7h16M4 7l-2 6h5zM20 7l-3 6h5z",
    ),
    (
        "Live dashboard",
        ("ONNX, FastAPI and", "React, line by line"),
        "M3 5h18v11H3zM9 20h6M12 16v4M7 12l3-3 3 2 4-4",
    ),
]


def x(column: int) -> int:
    return LEFT + column * (W + GAP)


def _json(*parts: str):
    return json.loads(RESULTS.joinpath(*parts).read_text(encoding="utf-8"))


def results() -> list[tuple[str, str, float, str, float]]:
    """(title, note, DriftSense value, name of the other, its value) of the four tiles."""
    single = {name: (clean, worst) for name, clean, worst in clean_and_worst()}
    ours, trees = single["DriftSense v1.1"], single["LightGBM"]
    both = _json("E10_compound", "results.json")["f1_mean"]["release@0.2"]
    ms = {
        e["engine"]: e["latency_ms_p50"] for e in _json("E7_efficiency", "results.json")["engines"]
    }
    return [
        ("Worst single change", "F1", ours[1], "LightGBM", trees[1]),
        ("Reworded + new", "F1", both["driftsense_aug"], "LightGBM", both["lightgbm"]),
        ("Unchanged logs", "F1", ours[0], "LightGBM", trees[0]),
        ("Speed on a CPU", "ms", ms["onnx_fp32"], "PyTorch", ms["pytorch_fp32"]),
    ]


def draw_logs(t: dict[str, str]) -> str:
    """A terminal: the same message before and after a software update."""
    rows = (
        ("Receiving block blk_21", "#c9d1d9"),
        ("Getting block blk_35", "#fbbf24"),
        ("Served block blk_87", "#c9d1d9"),
    )
    return (
        '<rect width="202" height="100" rx="8" fill="#0d1117" '
        f'stroke="{t["line"]}"/>'
        + "".join(f'<circle cx="{14 + 12 * i}" cy="14" r="3.5" fill="#59636e"/>' for i in range(3))
        + "".join(
            f'<text x="12" y="{42 + 21 * i}" font-size="13.5" font-family="{MONO}" '
            f'fill="{colour}">{text}</text>'
            for i, (text, colour) in enumerate(rows)
        )
    )


def draw_meaning(t: dict[str, str]) -> str:
    """Two wordings of one message lie close together, other messages lie far away."""
    others = ((22, 74), (38, 86), (48, 70), (176, 80), (188, 66), (166, 90), (20, 24), (34, 36))
    return (
        f'<rect width="202" height="100" rx="8" fill="{t["inset"]}"/>'
        + "".join(f'<circle cx="{a}" cy="{b}" r="4.5" fill="{t["dot"]}"/>' for a, b in others)
        + f'<ellipse cx="108" cy="43" rx="44" ry="31" fill="{t["blue"]}" fill-opacity=".1" '
        f'stroke="{t["blue"]}" stroke-dasharray="4 4"/>'
        f'<path d="M97 34L117 52" stroke="{t["muted"]}" stroke-width="1.5"/>'
        f'<circle cx="95" cy="32" r="7" fill="{t["blue"]}"/>'
        f'<circle cx="119" cy="54" r="7" fill="{t["amber"]}"/>'
        f'<text x="108" y="91" text-anchor="middle" font-size="13" fill="{t["muted"]}">'
        "same meaning</text>"
    )


def draw_attention(t: dict[str, str]) -> str:
    """Attention: one score is read from all lines, a few lines weigh more."""
    weights = (0.2, 0.3, 1.0, 0.25, 0.6, 0.2)
    parts = [f'<rect width="202" height="100" rx="8" fill="{t["inset"]}"/>']
    for i, w in enumerate(weights):
        a = 26 + 30 * i
        parts.append(
            f'<path d="M{a} 76C{a} 48 101 52 101 26" fill="none" stroke="{t["blue"]}" '
            f'stroke-width="{1 + 4 * w}" stroke-opacity="{0.2 + 0.8 * w:.2f}"/>'
            f'<rect x="{a - 10}" y="76" width="20" height="10" rx="3" fill="{t["blue"]}" '
            f'fill-opacity="{0.25 + 0.75 * w:.2f}"/>'
        )
    return "".join(parts) + f'<circle cx="101" cy="22" r="10" fill="{t["blue"]}"/>'


def draw_alert(t: dict[str, str]) -> str:
    """Session scores with one above the alert line."""
    line = "14 76 32 72 50 78 68 73 86 77 104 72 122 22 140 76 158 72 176 77 190 74"
    numbers = line.split()
    calm = [p for p in zip(numbers[::2], numbers[1::2], strict=True) if p[1] != "22"]
    return (
        f'<rect width="202" height="100" rx="8" fill="{t["inset"]}"/>'
        f'<path d="M12 47H190" stroke="{t["red"]}" stroke-width="1.5" stroke-dasharray="5 4"/>'
        f'<text x="12" y="40" font-size="13" fill="{t["muted"]}">alert line</text>'
        f'<polyline points="{line}" fill="none" stroke="{t["dot"]}" stroke-width="2" '
        'stroke-linejoin="round"/>'
        + "".join(f'<circle cx="{a}" cy="{b}" r="3.5" fill="{t["blue"]}"/>' for a, b in calm)
        + f'<circle cx="122" cy="22" r="13" fill="{t["red"]}" fill-opacity=".2"/>'
        f'<circle cx="122" cy="22" r="6.5" fill="{t["red"]}"/>'
    )


def box(column: int, y: int, height: int, t: dict[str, str]) -> str:
    return (
        f'<rect x="{x(column)}" y="{y}" width="{W}" height="{height}" rx="12" '
        f'fill="{t["card"]}" stroke="{t["line"]}" stroke-width="1.3"/>'
    )


def words(left: float, y: float, title: str, lines: tuple[str, ...], t: dict[str, str]) -> str:
    return (
        f'<text x="{left}" y="{y}" font-size="17.5" font-weight="700" fill="{t["ink"]}">'
        f"{title}</text>"
        + "".join(
            f'<text x="{left}" y="{y + 22 + 18 * i}" font-size="14.5" fill="{t["muted"]}">'
            f"{line}</text>"
            for i, line in enumerate(lines)
        )
    )


def tile(column: int, spec: tuple, t: dict[str, str]) -> str:
    title, unit, ours, other, theirs = spec
    left, wide = x(column) + 14, W - 28
    fast = unit == "ms"
    won = ours < theirs if fast else ours > theirs
    top = max(ours, theirs) if fast else 1
    shown, against = (f"{v:.1f} ms" if fast else f"{v:.3f}" for v in (ours, theirs))
    bars = "".join(
        f'<rect x="{left}" y="{ROW3 + 98 + 11 * i}" width="{wide * value / top:.1f}" height="6" '
        f'rx="3" fill="{colour}"/>'
        for i, (value, colour) in enumerate(((ours, t["blue"]), (theirs, t["dot"])))
    )
    return (
        box(column, ROW3, H3, t)
        + f'<text x="{left}" y="{ROW3 + 28}" font-size="15" fill="{t["ink"]}">{title}</text>'
        f'<text x="{left}" y="{ROW3 + 66}" font-size="32" font-weight="700" '
        f'fill="{t["blue"] if won else t["ink"]}">{shown}</text>'
        f'<text x="{left}" y="{ROW3 + 87}" font-size="13.5" fill="{t["muted"]}">'
        f"{other}: {against}</text>{bars}"
    )


def heading(y: int, text: str, note: str, colour: str, t: dict[str, str]) -> str:
    return (
        f'<rect x="{LEFT}" y="{y - 15}" width="5" height="19" rx="2.5" fill="{colour}"/>'
        f'<text x="{LEFT + 14}" y="{y}" font-size="18" font-weight="700" fill="{t["ink"]}">{text}'
        f'<tspan dx="10" font-size="14.5" font-weight="400" fill="{t["muted"]}">{note}</tspan>'
        "</text>"
    )


def architecture_svg(t: dict[str, str]) -> str:
    below, bus, entry = ROW1 + H1, ROW1 + H1 + 20, x(0) + W - 34
    mid1, mid2 = ROW1 + 62, ROW2 + H2 / 2
    flows = [(f"M{x(c) + W + 2} {mid1}h18", "blue") for c in range(3)]
    flows += [(f"M{x(c) + W + 2} {mid2}h18", "teal") for c in range(3)]
    flows += [
        (f"M{x(2) + W / 2} {below + 2}V{bus}H{entry}V{ROW2 - 6}", "teal"),
        (f"M{x(3) + W / 2} {below + 2}V{ROW2 - 6}", "blue"),
    ]
    numbers = "; ".join(
        f"{a}: DriftSense {b:.3g}, {c} {d:.3g} ({u})" for a, u, b, c, d in results()
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {ROW3 + H3 + 8}" role="img" '
        "font-family=\"-apple-system,'Segoe UI',Helvetica,Arial,sans-serif\">",
        f"<title>How DriftSense works, with its main results. {numbers}</title>",
        "<style>.f{stroke-dasharray:6 5;animation:f 1.4s linear infinite}"
        "@keyframes f{to{stroke-dashoffset:-22}}"
        "@media (prefers-reduced-motion:reduce){.f{animation:none}}</style><defs>",
        *(
            f'<marker id="{c}" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="5" '
            f'markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="{t[c]}"/></marker>'
            for c in ("blue", "teal")
        ),
        "</defs>",
        heading(26, "Detect", "read the meaning, not the exact wording", t["blue"], t),
        heading(ROW2 - 18, "Watch for drift", "", t["teal"], t),
        heading(
            ROW3 - 18, "Results", "test F1 on HDFS logs, changes are simulated at 20%", t["blue"], t
        ),
        f'<path class="f" d="M{x(1) + W / 2} {below + 2}V{bus}" stroke="{t["teal"]}" '
        'stroke-width="2.2"/>',
        *(
            f'<path class="f" d="{d}" fill="none" stroke="{t[c]}" stroke-width="2.2" '
            f'marker-end="url(#{c})"/>'
            for d, c in flows
        ),
    ]
    drawings = (draw_logs, draw_meaning, draw_attention, draw_alert)
    for i, ((title, lines), draw) in enumerate(zip(DETECT, drawings, strict=True)):
        parts.append(
            box(i, ROW1, H1, t)
            + f'<g transform="translate({x(i) + 12} {ROW1 + 12})">{draw(t)}</g>'
            + words(x(i) + 14, ROW1 + 142, title, lines, t)
        )
    for i, (title, lines, icon) in enumerate(WATCH):
        colour = t["teal"] if i < 3 else t["blue"]
        parts.append(
            box(i, ROW2, H2, t)
            + f'<circle cx="{x(i) + 32}" cy="{mid2}" r="20" fill="{colour}" fill-opacity=".13"/>'
            f'<path d="{icon}" transform="translate({x(i) + 21.2} {mid2 - 10.8}) scale(.9)" '
            f'fill="none" stroke="{colour}" stroke-width="2.1" stroke-linecap="round" '
            'stroke-linejoin="round"/>' + words(x(i) + 62, ROW2 + 40, title, lines, t)
        )
    parts += [tile(i, spec, t) for i, spec in enumerate(results())]
    return "\n".join([*parts, "</svg>"]) + "\n"


def main() -> None:
    for name, theme in THEMES.items():
        path = OUT / f"architecture_{name}.svg"
        path.write_text(architecture_svg(theme), encoding="utf-8", newline="\n")
        print("wrote", path.name)
    for row in results():
        print(row)


if __name__ == "__main__":
    main()
