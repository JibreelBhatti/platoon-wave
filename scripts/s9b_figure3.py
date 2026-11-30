"""Figure 3 (Block G, Q2): who gets the absorber's fuel saving.

Reads the per-run fuel results of s9_energy.py under both fuel models and turns
them into one common unit: kilograms of CO2 avoided per mile that one platoon
(two trucks, ten cars behind) travels through congested I-24 traffic.

Four bars, each a paired difference across the same 200 virtual leaders:
    drafting   what platooning itself saves: human-driven lead, coupled vs uncoupled
    private    what the absorber saves the fleet's own two trucks (both coupled)
    public     what the absorber saves the first ten cars behind (s9_energy.py)
    reach      what it saves the first REACH_DEPTH vehicles behind, cars and trucks, from the
               base case of the reach experiment (s9c_reach.py: noisy drivers, cut-ins on)
The uptime cost of absorbing (Section 9) is already inside the private bar; it is
printed beside it, in the same unit, because it is too small to draw.

Bars are the affine fuel model (the headline); diamonds are the proportional
model (not run for the reach experiment). Whiskers are 95% intervals across leaders.

Inputs:   results/tables/s9_energy_runs_affine.csv, results/tables/s9_energy_runs.csv,
          results/tables/s9c_reach_cumulative_noise0.2.csv
Outputs:  results/figures/s9b_figure3.png
          results/tables/s9b_figure3.csv
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from platoonwave import config

N_TRUCKS, N_CARS = 2, 10                           # one platoon and the cars measured behind it
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
INK, INK_2 = "#222222", "#6b6b6b"
REACH_FILE = "s9c_reach_cumulative_noise0.2.csv"   # base case of the reach experiment
REACH_DEPTH = 100                                  # vehicles counted behind the platoon (Section 9 headline)


def paired(runs: pd.DataFrame, f) -> tuple[float, float]:
    """Mean and 95% half-width of f(per-leader means) across leaders.

    Seeds are averaged within each leader first, as in s9_energy.summarize.
    f takes the per-leader table (columns: (metric, config)) and returns a Series.
    """
    cols = ["trucks_gal100_coupled", "trucks_gal100_uncoupled", "cars_gal100"]
    per = runs.groupby(["leader_id", "config"])[cols].mean().unstack("config")
    d = f(per)
    return float(d.mean()), float(1.96 * d.std() / np.sqrt(len(d)))


def savings(runs: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """kg CO2 avoided per platoon-mile, (mean, ci), for each bar and the uptime cost."""
    tr = N_TRUCKS / 100 * config.DIESEL_KG_CO2_PER_GAL     # gal/100 truck-mi -> kg per platoon-mi
    car = N_CARS / 100 * config.GASOLINE_KG_CO2_PER_GAL    # gal/100 car-mi   -> kg per platoon-mi
    c, unc, cars = "trucks_gal100_coupled", "trucks_gal100_uncoupled", "cars_gal100"

    def drafting(p):
        return (p[unc]["idm"] - p[c]["idm"]) * tr

    def private(p):
        return (p[c]["idm"] - p[c]["absorber"]) * tr

    def public(p):
        return (p[cars]["idm"] - p[cars]["absorber"]) * car

    def uptime_cost(p):  # drafting saving lost because the absorber's platoon couples less
        return ((p[unc]["idm"] - p[c]["idm"]) - (p[unc]["absorber"] - p[c]["absorber"])) * tr

    return {name: paired(runs, fn) for name, fn in
            (("drafting", drafting), ("private", private), ("public", public), ("uptime_cost", uptime_cost))}


def reach_saving(depth: int = REACH_DEPTH) -> tuple[float, float]:
    """(mean, ci) kg CO2 per platoon-mile saved by the first `depth` vehicles, from s9c_reach.py."""
    path = config.TABLES / REACH_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python3 scripts/s9c_reach.py --noise 0.2  first")
    cum = pd.read_csv(path)
    row = cum[cum["depth"] == depth]
    if row.empty:
        raise ValueError(f"depth {depth} not in {path.name}; available: {cum['depth'].tolist()}")
    return float(row["kg_per_platoon_mi"].iloc[0]), float(row["ci"].iloc[0])


def main() -> None:
    affine = savings(pd.read_csv(config.TABLES / "s9_energy_runs_affine.csv"))
    prop = savings(pd.read_csv(config.TABLES / "s9_energy_runs.csv"))
    affine["reach"] = reach_saving()

    table = pd.DataFrame([
        {"quantity": k, "affine_kg_per_mi": affine[k][0], "affine_ci": affine[k][1],
         "proportional_kg_per_mi": prop[k][0] if k in prop else np.nan,
         "proportional_ci": prop[k][1] if k in prop else np.nan}
        for k in affine
    ])
    config.TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.TABLES / "s9b_figure3.csv", index=False)

    rows = [  # top to bottom
        ("drafting", "Platooning alone: drafting\n(human-driven lead truck)", GRAY),
        ("private", "Absorber: the fleet's own\ntwo trucks (private)", BLUE),
        ("public", "Absorber: first ten cars\nbehind (public)", ORANGE),
        ("reach", f"Absorber: first {REACH_DEPTH} vehicles\nbehind, cars and trucks (public)", ORANGE),
    ]
    def right_end(k):
        return max(affine[k][0] + affine[k][1], prop[k][0] if k in prop else 0.0)

    x_max = 1.18 * max(right_end(k) for k, _, _ in rows)
    y = np.arange(len(rows))[::-1].astype(float)
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    for yi, (key, label, col) in zip(y, rows):
        m, ci = affine[key]
        ax.barh(yi, m, height=0.5, color=col, zorder=2)
        ax.errorbar(m, yi, xerr=ci, fmt="none", ecolor=INK_2, elinewidth=1, capsize=3, zorder=3)
        if key in prop:
            ax.plot(prop[key][0], yi, marker="D", ms=7, mfc="white", mec=INK, mew=1.2, zorder=4)
        ax.text(right_end(key) + 0.03 * x_max, yi, f"{m:.2f} kg", va="center", fontsize=9.5, color=INK)

    cost = affine["uptime_cost"][0]
    y_priv = y[1]
    ax.text(0.003 * x_max, y_priv - 0.36,
            f"includes the uptime cost of absorbing: {cost:.3f} kg/mi, too small to draw",
            fontsize=8, color=INK_2, va="top")

    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in rows], fontsize=9.5, color=INK)
    ax.set_xlabel("kg CO$_2$ avoided per mile the platoon drives through congestion", color=INK)
    ax.set_xlim(0, x_max)
    ax.set_ylim(y[-1] - 0.75, y[0] + 0.5)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.tick_params(axis="x", colors=INK_2, labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    ratio_private = affine["private"][0] / affine["drafting"][0]
    ratio_public = affine["reach"][0] / affine["private"][0]
    def times(r):  # one decimal below 10, so 6.6 is not rounded up to 7
        return f"{r:.1f}x" if r < 10 else f"{r:.0f}x"

    ax.set_title(f"In congestion, the absorber saves its own fleet {times(ratio_private)} what drafting does,\n"
                 f"and the traffic behind it {times(ratio_public)} more again", fontsize=10.5, color=INK, loc="left")

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=INK_2, label="bars: affine fuel model (conservative); whiskers: 95% interval"),
                       Line2D([], [], marker="D", ls="none", ms=7, mfc="white", mec=INK,
                              label="proportional fuel model")],
              loc="upper right", fontsize=8, frameon=False)

    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / "s9b_figure3.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("kg CO2 avoided per platoon-mile in congestion (mean ± 95% CI):")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nWrote {config.FIGURES / 's9b_figure3.png'} and {config.TABLES / 's9b_figure3.csv'}")


if __name__ == "__main__":
    main()