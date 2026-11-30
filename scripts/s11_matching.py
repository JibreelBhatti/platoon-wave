"""Block H: partner matching and adoption on the I-24 Nashville-Chattanooga corridor (Q3-Q4).

Run from the repo root, after s9c_reach.py --noise 0.2 and s10_penetration.py:
    python3 scripts/s11_matching.py
    python3 scripts/s11_matching.py --peaked          # business-day hourly profile instead of flat

Four variants of who can platoon with whom (paper Sec. 10):
    within          only trucks of the same fleet; the lead slows down for its own fleet
    cross_follower  any equipped trucks; across fleets the lead never slows, so the follower must
                    catch up alone within its speed headroom (pessimistic bound)
    cross_selfish   any equipped trucks, no agreement and no payments; each truck acts for itself,
                    so a lead slows only when that raises its own value (matching.py, rule SELFISH)
    cross_coop      any equipped trucks, with an agreement to share the benefit

For each: where adoption settles with no policy (from none, and from everyone), whether there is a
tipping point, the smallest one-time rebate on K after which adoption stays high unaided, what it
costs, the CO2 it adds and the cost per tonne.

Inputs:  config.MATCH, config.ECON; results/tables/s10_penetration_summary.csv (Experiment B,
         deterministic) and s9c_reach_cumulative_noise0.2.csv (Experiment A base case)
Outputs: results/tables/s11_matching_tables.csv   value of an equipped truck vs equipped density
         results/tables/s11_matching_summary.csv  one row per variant
         results/figures/s11_matching.png
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from platoonwave import config
from platoonwave.adoption import VARIANTS, evaluate_variants
from platoonwave.matching import FOLLOWER_ONLY, SELFISH

COLORS = {"within": "#6b6b6b", "cross_follower": "#f47230", "cross_selfish": "#00b894", "cross_coop": "#257de0"}
RULE_NAME = {FOLLOWER_ONLY: "follower", SELFISH: "selfish"}
SHORT = {"within": "Own fleet\nonly", "cross_follower": "Any fleet,\nfollower\nalone",     # panel (c) ticks
         "cross_selfish": "Any fleet,\neach for\nitself", "cross_coop": "Any fleet,\nbenefit\nshared"}
INK, INK_2 = "#222222", "#6b6b6b"


def tables_frame(tables) -> pd.DataFrame:
    coop = pd.DataFrame({"density": tables.densities, **{f"coop_{k}": v for k, v in tables.coop.items()}})
    v2 = pd.DataFrame({"density": tables.v2_densities,
                       **{f"{RULE_NAME[r]}_{k}": tables.v2_other[r][k][:, 0]
                          for r in (FOLLOWER_ONLY, SELFISH) for k in tables.v2_other[r]}})
    return coop.merge(v2, on="density", how="outer").sort_values("density")


def figure(summary: pd.DataFrame, extras: dict, path) -> None:
    tables, models, money = extras["tables"], extras["models"], extras["money"]
    a = np.linspace(0.0, 1.0, 101)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))

    ax = axes[0]                                         # (a) coupled share vs density
    ax.plot(100 * a, [tables.coop_at("coupled", x) for x in a], color=COLORS["cross_coop"], lw=2,
            label="lead slows down (own fleet, or benefit shared)")
    ax.plot(100 * a, [tables.v2_at("other", "coupled", x, 0.0, SELFISH) for x in a], color=COLORS["cross_selfish"],
            lw=2, label="each truck acts for itself (no agreement)")
    ax.plot(100 * a, [tables.v2_at("other", "coupled", x, 0.0, FOLLOWER_ONLY) for x in a],
            color=COLORS["cross_follower"], lw=2, label="follower must catch up alone")
    ax.set_xlabel("equipped trucks it can pair with (% of corridor trucks)", color=INK)
    ax.set_ylabel("share of corridor trip coupled", color=INK)
    ax.set_title("(a) Finding a partner", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]                                         # (b) net annual benefit of a small carrier (s = 0.10)
    need = money.equipment / money.payback_yr
    for v in ("cross_follower", "cross_selfish", "cross_coop"):
        m = models[v]
        net = [money.trips_per_year * m._small_stat(x, "value")
               + 0.10 * money.annual_miles * money.price * m.c.gs(x) - money.recurring for x in a]
        ax.plot(100 * a, net, color=COLORS[v], lw=2, label=VARIANTS[v])
    ax.axhline(need, color=INK_2, lw=1, ls="--", label=f"needed for a {money.payback_yr:g}-year payback")
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xlabel("corridor trucks equipped (%)", color=INK)
    ax.set_ylabel("net benefit, $ per truck per year", color=INK)
    ax.set_title("(b) Is it worth it? (a carrier with s = 10%)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]                                         # (c) adoption without and after the incentive
    x = np.arange(len(summary))
    ax.bar(x - 0.2, 100 * summary["a_low"], 0.38, color="#c9c9c9", label="no policy")
    ax.bar(x + 0.2, 100 * summary["a_after"], 0.38, color=[COLORS[v] for v in summary["variant"]],
           label="after a one-time rebate")
    tipping = summary["tipping"].to_numpy(bool)
    rebate = summary["rebate_share_of_K"].to_numpy(float)
    after = summary["a_after"].to_numpy(float)
    for xi, tip, r, af in zip(x, tipping, rebate, after):
        lab = ("no tipping" if not tip else "not enough" if not np.isfinite(r)
               else f"{100 * r:.1f}% of K" if r < 0.1 else f"{100 * r:.0f}% of K")
        ax.annotate(lab, (xi + 0.2, 100 * af), textcoords="offset points", xytext=(0, 3),
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[v] for v in summary["variant"]], fontsize=8)
    ax.set_ylabel("corridor trucks equipped (%)", color=INK)
    ax.set_ylim(0, 128)                                  # room above the bars for one row of legend
    ax.set_yticks(range(0, 101, 20))
    ax.set_title("(c) Where adoption settles", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, handlelength=1.2, columnspacing=1.2)

    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK_2, labelsize=8.5)
        ax.grid(color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("Partner matching and adoption, I-24 Nashville-Chattanooga", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Partner matching and adoption (Block H)")
    ap.add_argument("--peaked", action="store_true", help="business-day hourly profile instead of flat")
    args = ap.parse_args()
    sfx = "_peaked" if args.peaked else ""
    summary, extras = evaluate_variants(peaked=args.peaked)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    tables_frame(extras["tables"]).to_csv(config.TABLES / f"s11_matching_tables{sfx}.csv", index=False)
    summary.to_csv(config.TABLES / f"s11_matching_summary{sfx}.csv", index=False)
    figure(summary, extras, config.FIGURES / f"s11_matching{sfx}.png")
    show = summary[["variant", "a_low", "a_high", "tipping", "rebate_share_of_K", "a_after",
                    "cost_per_corridor_truck", "co2_t_per_truck_yr_after", "extra_t_per_truck_life", "usd_per_tonne",
                    "large_fleets_equipped_low", "large_fleets_equipped_after"]]
    with pd.option_context("display.width", 220):
        print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    t = extras["tables"]
    print("\nper equipped truck and corridor trip, everyone may pair (cooperative):")
    for rho in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
        print(f"  {100 * rho:5.1f}% equipped: paired {t.coop_at('paired', rho):.2f}, coupled share "
              f"{t.coop_at('coupled', rho):.2f}, value ${t.coop_at('value', rho):.2f}")


if __name__ == "__main__":
    main()