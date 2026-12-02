"""Static SVG figures for the presentation: the ones that are hard to redraw by hand. Tables, the feedback-loop
diagram and the pilot's phase panels are left to the slide editor.

    dips      slide 3 (absorbing mode): a small speed-dip trace above a truck and the five cars behind it,
              growing behind an ordinary truck and shrinking behind an absorbing one (illustration: the depths
              are drawn, not model output; the direction matches paper Sec. 9)
    corridor  slide 6 (pilot): the 133-mile I-24 corridor, Nashville to Chattanooga, to scale by mile marker,
              with the I-24 MOTION testbed, the I-24 SMART Corridor and the Chattanooga bottleneck
    split     slide 5 (who gains): the corridor's CO2 saving a year, split by source (drafting / smoothing) and
              by who gains (the fleets that buy the kit / everyone else), from s11_matching.py's summary for the
              recommended design (results/tables/s11_matching_summary.csv, row cross_selfish)

Run from the repo root: python3 scripts/slides_static.py [name ...]   (split needs s11_matching.py's summary)
Outputs: results/figures/slides/static_<name>.svg. Text is set in Inter, the deck's body font; outside the deck
the viewer substitutes Arial.
"""
from __future__ import annotations

import sys

import numpy as np

from platoonwave import config

OUT = config.FIGURES / "slides"
FONT = "Inter, Arial, sans-serif"
INK, SOFT, BLUE, ORANGE, TEAL = "#14213d", "#4a5568", "#257de0", "#f47230", "#2a9d8f"
ORANGE_TEXT, VEH, ROAD = "#c4521a", "#9aa0aa", "#d3cfc3"


def write(name: str, svg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"static_{name}.svg").write_text(svg, encoding="utf-8")
    print(f"wrote static_{name}.svg")


# ---------------------------------------------------------------------------------------------------
# slide 3: speed dips behind an ordinary and an absorbing truck
DIP_ORDINARY = (12, 15, 19, 23, 27, 30)        # px, truck then cars 1-5: each deeper than the one ahead [ILLUSTRATION]
DIP_ABSORBING = (5, 4, 3.2, 2.5, 1.9, 1.4)     # px: each shallower than the one ahead [ILLUSTRATION]
WIDTH_ORDINARY, WIDTH_ABSORBING = 0.45, 0.9    # dip width; the absorber's dip is shallower and longer


def _dip_row(row_y: float, depths, width: float, truck_colour: str, line_colour: str) -> str:
    out = []
    xs = (300, 236, 182, 128, 74, 20)          # truck on the right (traffic drives right), cars to its left
    for i, (x, d) in enumerate(zip(xs, depths)):
        if i == 0:
            out.append(f'<rect x="{x}" y="{row_y + 40}" width="52" height="22" rx="3" fill="{truck_colour}"/>')
        else:
            out.append(f'<rect x="{x}" y="{row_y + 43}" width="34" height="16" rx="3" fill="{VEH}"/>')
        cx = x + (26 if i == 0 else 17)
        u = (np.arange(21) - 10) / 10
        pts = " ".join(f"{cx - 24 + 2.4 * k:.1f},{row_y + 8 + d * np.exp(-(uk / width) ** 2):.1f}"
                       for k, uk in enumerate(u))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{line_colour}" stroke-width="3"/>')
    return "\n".join(out)


def dips() -> None:
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 364 200" width="364" height="200" font-family="{FONT}" role="img" aria-label="Small speed traces above a truck and five cars behind it. Behind an ordinary truck each car's dip in speed is deeper than the one ahead; behind an absorbing truck the dips get smaller down the line.">
<text x="0" y="14" font-size="17" fill="{ORANGE_TEXT}" font-weight="700">Ordinary truck</text>
{_dip_row(14, DIP_ORDINARY, WIDTH_ORDINARY, ORANGE, ORANGE_TEXT)}
<text x="0" y="114" font-size="17" fill="{BLUE}" font-weight="700">Absorbing truck</text>
{_dip_row(114, DIP_ABSORBING, WIDTH_ABSORBING, BLUE, BLUE)}
<text x="364" y="198" font-size="15" fill="{SOFT}" text-anchor="end">line above each vehicle = its speed dip</text>
</svg>'''
    write("dips", svg)


# ---------------------------------------------------------------------------------------------------
# slide 6: the corridor, to scale by I-24 mile marker
MM_NASHVILLE = 52.0      # I-40 junction, Nashville; with MM_CHATTANOOGA gives config.MATCH.corridor_mi = 133
MM_CHATTANOOGA = 185.0   # I-75 junction, Chattanooga
MOTION = (59.0, 63.2)    # I-24 MOTION camera coverage, 4.2 mi [SRC gloudemans2023], between Bell Rd and Waldron Rd
                         #     [SRC TDOT I-24 MOTION page]; exact mile markers [APPROX]
SMART = (53.0, 81.0)     # I-24 SMART Corridor, exit 53 (I-440) to exit 81 (SR 10)  [SRC tdot_smart]
BOTTLENECK_MI = 7.4      # Chattanooga bottleneck length  [SRC tdot_bottleneck2022]; placed ending at I-75 [ASSUMED]
STRIP_W, PAD = 1664, 40


def corridor() -> None:
    assert abs((MM_CHATTANOOGA - MM_NASHVILLE) - config.MATCH.corridor_mi) < 0.5, "corridor length mismatch"

    def x(mm: float) -> float:
        return PAD + (mm - MM_NASHVILLE) / (MM_CHATTANOOGA - MM_NASHVILLE) * (STRIP_W - 2 * PAD)

    smart0, smart1 = x(SMART[0]), x(SMART[1])
    bott0, end = x(MM_CHATTANOOGA - BOTTLENECK_MI), x(MM_CHATTANOOGA)
    mo0, mo1 = x(MOTION[0]), x(MOTION[1])
    smart_mi = SMART[1] - SMART[0]
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {STRIP_W} 120" width="{STRIP_W}" height="120" font-family="{FONT}" role="img" aria-label="The {MM_CHATTANOOGA - MM_NASHVILLE:.0f}-mile I-24 corridor from Nashville to Chattanooga, to scale, with the congested I-24 SMART Corridor and the I-24 MOTION testbed near Nashville, and the Chattanooga bottleneck.">
<line x1="{PAD}" y1="60" x2="{end:.1f}" y2="60" stroke="{ROAD}" stroke-width="16" stroke-linecap="round"/>
<line x1="{smart0:.1f}" y1="60" x2="{smart1:.1f}" y2="60" stroke="{ORANGE}" stroke-width="16" stroke-linecap="round"/>
<line x1="{bott0:.1f}" y1="60" x2="{end:.1f}" y2="60" stroke="{ORANGE}" stroke-width="16" stroke-linecap="round"/>
<rect x="{mo0:.1f}" y="40" width="{mo1 - mo0:.1f}" height="40" rx="6" fill="{BLUE}"/>
<text x="{PAD}" y="104" font-size="22" fill="{INK}" font-weight="600">Nashville</text>
<text x="{end:.1f}" y="104" font-size="22" fill="{INK}" font-weight="600" text-anchor="end">Chattanooga</text>
<text x="{STRIP_W / 2:.0f}" y="104" font-size="22" fill="{SOFT}" text-anchor="middle">I-24 · {MM_CHATTANOOGA - MM_NASHVILLE:.0f} miles</text>
<text x="{PAD}" y="28" font-size="20" fill="{BLUE}" font-weight="700">I-24 MOTION ({MOTION[1] - MOTION[0]:.0f} mi): films every vehicle</text>
<text x="{smart1 + 17:.1f}" y="52" font-size="20" fill="{ORANGE_TEXT}" font-weight="600">← congested: {smart_mi:.0f} mi</text>
<text x="{bott0 - 16:.1f}" y="52" font-size="20" fill="{ORANGE_TEXT}" font-weight="600" text-anchor="end">{BOTTLENECK_MI:.0f} mi bottleneck →</text>
</svg>'''
    write("corridor", svg)


# ---------------------------------------------------------------------------------------------------
# slide 5: the corridor's CO2 saving, by source and by who gains
SPLIT_W, LABEL_W, GAP, BAR_H, ROW = 1664, 170, 16, 48, 58


def split(values: tuple | None = None) -> None:
    """values = (drafting, own smoothing, traffic behind) in kt a year; read from s11_matching's summary if None."""
    if values is None:
        import pandas as pd
        r = pd.read_csv(config.TABLES / "s11_matching_summary.csv").set_index("variant").loc["cross_selfish"]
        values = (float(r["corridor_kt_after_drafting"]), float(r["corridor_kt_after_own"]),
                  float(r["corridor_kt_after_public"]))
    draft, own, public = values
    total = draft + own + public
    bar_x, bar_w = LABEL_W + GAP, SPLIT_W - LABEL_W - GAP
    rows = (("by source", ((draft, BLUE, f"drafting {draft:.1f} kt ({100 * draft / total:.0f}%)"),
                           (own + public, TEAL, f"smoothing {own + public:.1f} kt ({100 * (own + public) / total:.0f}%)"))),
            ("by who gains", ((draft + own, INK, f"fleets that buy the kit {draft + own:.1f} kt"),
                              (public, "#8a93a3", f"everyone else, free {public:.1f} kt"))))
    parts = []
    for k, (label, segs) in enumerate(rows):
        y = k * ROW
        parts.append(f'<text x="0" y="{y + BAR_H / 2 + 8:.0f}" font-size="22" fill="{SOFT}" font-weight="600">{label}</text>')
        parts.append(f'<clipPath id="r{k}"><rect x="{bar_x}" y="{y}" width="{bar_w}" height="{BAR_H}" rx="6"/></clipPath>')
        x0 = bar_x
        for kt, colour, text in segs:
            w = bar_w * kt / total
            parts.append(f'<rect x="{x0:.1f}" y="{y}" width="{w:.1f}" height="{BAR_H}" fill="{colour}" clip-path="url(#r{k})"/>')
            parts.append(f'<text x="{x0 + 14:.1f}" y="{y + BAR_H / 2 + 8:.0f}" font-size="24" fill="#ffffff" font-weight="600">{text}</text>')
            x0 += w
    cap_y = ROW + BAR_H + 34
    parts.append(f'<text x="0" y="{cap_y}" font-size="24" fill="{SOFT}">{total:.1f} kt a year in all. Drafting is all '
                 f'the fleets’; {public:.1f} of the {own + public:.1f} kt of smoothing goes to the traffic behind.</text>')
    h = cap_y + 10
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SPLIT_W} {h}" width="{SPLIT_W}" height="{h}" '
           f'font-family="{FONT}" role="img" aria-label="The corridor\'s CO2 saving, {total:.1f} kt a year. By source: '
           f'drafting {draft:.1f} kt, smoothing {own + public:.1f} kt. By who gains: the fleets that buy the kit '
           f'{draft + own:.1f} kt, everyone else {public:.1f} kt, for free.">\n' + "\n".join(parts) + "\n</svg>")
    print(f"split: total {total:.2f} kt; smoothing to the traffic behind {public:.2f} of {own + public:.2f} kt")
    write("split", svg)


FIGS = {"dips": dips, "corridor": corridor, "split": split}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(FIGS)):
        FIGS[name]()