"""README title banner (plain SVG, one version for light and dark pages).

uv run python docs/assets/make_banner.py
"""

from __future__ import annotations

from make_assets import OUT

TITLE = "DriftSense: Meaning-Aware Log Anomaly Detection for Evolving Software"
SANS = "-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Consolas,monospace"
BLUE, AMBER, INK, SOFT = "#58a6ff", "#fbbf24", "#f0f6fc", "#a9bacd"


def chip(x: int, y: int, text: str, colour: str) -> str:
    """A log message in a rounded box; x is the left edge, y the middle."""
    width = 26 + 8.3 * len(text)
    return (
        f'<rect x="{x}" y="{y - 17}" width="{width:.0f}" height="34" rx="9" fill="#0f1d2e" '
        f'stroke="{colour}" stroke-width="1.6"/>'
        f'<text x="{x + 13}" y="{y + 5}" font-family="{MONO}" font-size="15" '
        f'textLength="{width - 26:.0f}" fill="{colour}">{text}</text>'
    )


def banner() -> str:
    pulse = "M0 262H130l14-30 22 58 18-42 10 14H610l14-22 20 40 16-26 8 8H1000"
    node = (890, 112)
    links = "".join(
        f'<path class="f" d="M{x} {y}C{x + 50} {y} {node[0] - 70} {node[1]} {node[0] - 21} '
        f'{node[1]}" stroke="{colour}"/>'
        for x, y, colour in ((741, 68, BLUE), (724, 156, AMBER))
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 300" role="img">
<title>{TITLE}</title>
<style>.f{{stroke-dasharray:6 5;animation:f 1.4s linear infinite}}
@keyframes f{{to{{stroke-dashoffset:-22}}}}
@media (prefers-reduced-motion:reduce){{.f{{animation:none}}}}</style>
<defs>
<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#0d1a2b"/>
<stop offset="1" stop-color="#1b3a5f"/></linearGradient>
<radialGradient id="glow"><stop stop-color="{BLUE}" stop-opacity=".45"/>
<stop offset="1" stop-color="{BLUE}" stop-opacity="0"/></radialGradient>
<linearGradient id="fade"><stop stop-color="{BLUE}" stop-opacity="0"/>
<stop offset=".5" stop-color="{BLUE}" stop-opacity=".6"/>
<stop offset="1" stop-color="{BLUE}" stop-opacity="0"/></linearGradient>
<clipPath id="r"><rect width="1000" height="300" rx="18"/></clipPath>
</defs>
<g clip-path="url(#r)">
<rect width="1000" height="300" fill="url(#bg)"/>
<path d="{pulse}" fill="none" stroke="url(#fade)" stroke-width="2.4" stroke-linejoin="round"/>
<g font-family="{SANS}">
<text x="44" y="104" font-size="70" font-weight="800" letter-spacing="-.5" fill="{INK}">Drift<tspan
 fill="{BLUE}">Sense</tspan></text>
<g font-size="27" font-weight="600" fill="{INK}">
<text x="48" y="154">Meaning-Aware Log Anomaly</text>
<text x="48" y="188">Detection for Evolving Software</text></g>
</g>
{chip(588, 68, "Receiving block", BLUE)}
{chip(588, 156, "Getting block", AMBER)}
<g fill="none" stroke-width="2.4">{links}</g>
<circle cx="{node[0]}" cy="{node[1]}" r="62" fill="url(#glow)"/>
<circle cx="{node[0]}" cy="{node[1]}" r="17" fill="{BLUE}"/>
<path d="M{node[0] - 7} {node[1]}l5 5 9-10" fill="none" stroke="#0d1a2b" stroke-width="3"
 stroke-linecap="round" stroke-linejoin="round"/>
<text x="{node[0]}" y="{node[1] + 45}" text-anchor="middle" font-family="{SANS}" font-size="16"
 fill="{SOFT}">same meaning</text>
</g>
</svg>
"""


def main() -> None:
    (OUT / "banner.svg").write_text(banner(), encoding="utf-8", newline="\n")
    print("wrote banner.svg:", TITLE)


if __name__ == "__main__":
    main()
