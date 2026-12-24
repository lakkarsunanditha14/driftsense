"""README title banner (plain SVG, one version for light and dark pages).

uv run python docs/assets/make_banner.py

The two scores are real answers of the deployed model (v1.1, seed 6, alert line -1.59):
the example session of the API with "Receiving/Received" reworded to "Getting/Got", and
block blk_1304146096147655717 of the replay, a labelled anomaly that ends in an I/O exception.
"""

from __future__ import annotations

from make_assets import OUT

TITLE = "DriftSense: Detecting Failures, Not Rewordings, in Evolving System Logs"
REWORDED, FAILURE, ALERT_LINE = -7.46, 10.21, -1.59
SANS = "-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Consolas,monospace"
BLUE, AMBER, RED, INK, SOFT = "#58a6ff", "#fbbf24", "#ff6b6b", "#f0f6fc", "#a9bacd"
WALL = (  # faint background texture: ordinary HDFS messages
    "PacketResponder 1 for block terminating   BLOCK* NameSystem.addStoredBlock: blockMap updated",
    "Received block of size 67108864   Served block   Verification succeeded   Deleting block file",
    "BLOCK* NameSystem.allocateBlock   Receiving block src dest   PacketResponder 0 terminating",
)


def gauge(y: int, score: float, colour: str) -> str:
    """The score on a line from -12 to 12, with the alert line."""
    left, width = 584, 356

    def at(v: float) -> float:
        return left + width * (v + 12) / 24

    line = at(ALERT_LINE)
    pulse = (
        f'<circle class="p" cx="{at(score):.1f}" cy="{y}" r="9" fill="{colour}"/>'
        if score > ALERT_LINE
        else ""
    )
    return (
        f'<path d="M{left} {y}h{width}" stroke="#33465e" stroke-width="5" stroke-linecap="round"/>'
        f'<path d="M{line:.1f} {y}H{at(score):.1f}" stroke="{colour}" stroke-opacity=".55" '
        'stroke-width="5"/>'
        f'<path d="M{line:.1f} {y - 11}v22" stroke="{INK}" stroke-width="2"/>'
        f'<text x="{line:.1f}" y="{y + 28}" text-anchor="middle" font-size="13" '
        f'fill="{SOFT}">alert line</text>'
        f'{pulse}<circle cx="{at(score):.1f}" cy="{y}" r="9" fill="{colour}"/>'
        f'<text x="{at(score):.1f}" y="{y + 28}" text-anchor="middle" font-size="14" '
        f'font-weight="700" fill="{colour}">{score:.1f}</text>'
    )


def card(y: int, colour: str, name: str, verdict: str, log: str) -> str:
    wide = 24 + 8.6 * len(verdict)
    return (
        f'<rect x="560" y="{y}" width="404" height="146" rx="14" fill="#0c1624" '
        f'fill-opacity=".88" stroke="{colour}" stroke-opacity=".65" stroke-width="1.5"/>'
        f'<text x="584" y="{y + 33}" font-size="16" font-weight="700" fill="{INK}">{name}</text>'
        f'<rect x="{944 - wide:.1f}" y="{y + 14}" width="{wide:.1f}" height="27" rx="13.5" '
        f'fill="{colour}"/><text x="{944 - wide / 2:.1f}" y="{y + 32.5}" text-anchor="middle" '
        f'font-size="14" font-weight="700" fill="#0c1624">{verdict}</text>'
        f'<text x="584" y="{y + 68}" font-family="{MONO}" font-size="14.5" fill="{SOFT}">'
        f"{log}</text>"
    )


def banner() -> str:
    wall = "".join(
        f'<text x="{-30 * (i % 3) - 10}" y="{22 + 27 * i}">{WALL[i % 3]} {WALL[(i + 1) % 3]}</text>'
        for i in range(15)
    )
    reworded = (
        f'<tspan text-decoration="line-through">Receiving</tspan> <tspan fill="{AMBER}">Getting'
        "</tspan> block blk_2197164…"
    )
    failure = f'writeBlock <tspan fill="{RED}">received exception</tspan> java.io…'
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 384" role="img">
<title>{TITLE}</title>
<style>.p{{animation:p 2.2s ease-out infinite;transform-box:fill-box;transform-origin:center}}
@keyframes p{{from{{transform:scale(1);opacity:.7}}to{{transform:scale(3);opacity:0}}}}
@media (prefers-reduced-motion:reduce){{.p{{animation:none;opacity:0}}}}</style>
<defs>
<linearGradient id="bg" x2="1" y2="1"><stop stop-color="#0a1220"/>
<stop offset="1" stop-color="#14243b"/></linearGradient>
<radialGradient id="b"><stop stop-color="#2563eb" stop-opacity=".5"/>
<stop offset="1" stop-color="#2563eb" stop-opacity="0"/></radialGradient>
<radialGradient id="g"><stop stop-color="{RED}" stop-opacity=".34"/>
<stop offset="1" stop-color="{RED}" stop-opacity="0"/></radialGradient>
<clipPath id="r"><rect width="1000" height="384" rx="18"/></clipPath>
</defs>
<g clip-path="url(#r)">
<rect id="back" width="1000" height="384" fill="url(#bg)"/>
<g font-family="{MONO}" font-size="13" fill="{INK}" fill-opacity=".045">{wall}</g>
<ellipse cx="190" cy="60" rx="430" ry="260" fill="url(#b)"/>
<ellipse cx="850" cy="350" rx="330" ry="190" fill="url(#g)"/>
<g font-family="{SANS}">
<path d="M46 74h11l6-17 8 28 6-16h13" fill="none" stroke="{BLUE}" stroke-width="4"
 stroke-linecap="round" stroke-linejoin="round"/>
<text x="104" y="84" font-size="31" font-weight="700" fill="{INK}">DriftSense</text>
<g font-size="54" font-weight="800" fill="{INK}">
<text x="43" y="178">Detecting</text>
<text x="43" y="238"><tspan fill="{RED}">failures</tspan>, not</text>
<text x="43" y="298" fill="{AMBER}">rewordings</text></g>
<text x="46" y="342" font-size="23" fill="{SOFT}">in evolving system logs</text>
{card(36, AMBER, "Reworded by an update", "no alert", reworded)}{gauge(136, REWORDED, AMBER)}
{card(202, RED, "Real failure", "ALERT", failure)}{gauge(302, FAILURE, RED)}
</g></g>
</svg>
"""


def main() -> None:
    (OUT / "banner.svg").write_text(banner(), encoding="utf-8", newline="\n")
    print("wrote banner.svg:", TITLE)


if __name__ == "__main__":
    main()
