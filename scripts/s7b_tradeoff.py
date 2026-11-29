"""Trade-off figure for Section 7: cut-ins per hour against speed variability, one point per configuration.

Run from the repo root after `python3 scripts/s7_absorber.py --integral --cutins`:
    python3 scripts/s7b_tradeoff.py

Reads results/tables/s7_absorber_runs_pi_cutins.csv. Seeds are averaged within each leader first
(their spread is simulation noise); thin bars are 95% intervals across the 200 leaders (real variation).

Outputs
    results/figures/s7_tradeoff.png
    results/tables/s7_tradeoff.csv      the plotted means and interval half-widths
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from platoonwave import config

BLUE, GRAY, INK = "#257de0", "#6b6b6b", "#222222"


def leader_means(runs: pd.DataFrame) -> pd.DataFrame:
    """Average over seeds within each leader and configuration."""
    cols = ["cong_speed_std_ratio", "cutins_per_hour"]
    return runs.groupby(["config", "leader_id"])[cols].mean().reset_index()


def summarize(per_leader: pd.DataFrame) -> pd.DataFrame:
    """Mean and 95% interval half-width across leaders, for each configuration."""
    g = per_leader.groupby("config")
    out = pd.DataFrame({
        "y": g["cong_speed_std_ratio"].mean(),
        "y_ci": 1.96 * g["cong_speed_std_ratio"].std() / np.sqrt(g["cong_speed_std_ratio"].count()),
        "x": g["cutins_per_hour"].mean(),
        "x_ci": 1.96 * g["cutins_per_hour"].std() / np.sqrt(g["cutins_per_hour"].count()),
        "n_leaders": g["cong_speed_std_ratio"].count(),
    })
    return out


def main() -> None:
    runs = pd.read_csv(config.TABLES / "s7_absorber_runs_pi_cutins.csv")
    s = summarize(leader_means(runs))
    s.to_csv(config.TABLES / "s7_tradeoff.csv")
    print(s.round(3))

    absorber = s.drop(index="idm").sort_values("x")
    idm = s.loc["idm"]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.axhline(1.0, color="0.75", lw=1, zorder=0)
    ax.text(0.99, 1.0, "amplifies above, absorbs below", fontsize=8, color=GRAY, ha="right", va="bottom",
            transform=ax.get_yaxis_transform())

    # absorber: one series, connected in order of rho
    ax.errorbar(absorber["x"], absorber["y"], xerr=absorber["x_ci"], yerr=absorber["y_ci"],
                color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2, capsize=0, zorder=3,
                elinewidth=1, ecolor="#9cc3f0")
    for name, row in absorber.iterrows():
        rho = name.split("=")[1]
        ax.annotate(f"ρ = {float(rho):.1f}", (row["x"], row["y"]), xytext=(9, 5),
                    textcoords="offset points", fontsize=9, color=INK)

    # human-driven truck
    ax.errorbar([idm["x"]], [idm["y"]], xerr=[idm["x_ci"]], yerr=[idm["y_ci"]],
                color=GRAY, marker="s", ms=8, mec="white", mew=2, capsize=0, zorder=3,
                elinewidth=1, ecolor="#c4c4c4")
    ax.annotate("human-driven truck", (idm["x"], idm["y"]), xytext=(9, 5),
                textcoords="offset points", fontsize=9, color=INK)

    ax.set_xlabel("cut-ins ahead of the lead truck (per hour)")
    ax.set_ylabel("speed variability ratio in congestion")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="0.92")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "s7_tradeoff.png", dpi=200)
    print("wrote", config.FIGURES / "s7_tradeoff.png")


if __name__ == "__main__":
    main()