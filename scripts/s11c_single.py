"""Each technology on its own: does combining wave absorption with platooning make adoption more robust than
either alone? (paper Sec. 11, "Each technology on its own")

Runs the adoption model of s11_matching.py for four designs, all with any-fleet, self-interested pairing
(variant cross_selfish) where pairing applies:
    combined          the recommended design: platooning kit with an absorbing mode (the s11 base case)
    platooning_only   the same kit without the absorbing mode: no smoothing saving for the truck, no saving for the
                      traffic behind, and the platoon's coupled uptime in congestion behind a human-driven lead truck
    absorbing_only    absorbing in software on trucks with adaptive cruise, no platooning: no drafting, no platooning
                      subscription; priced like the platooning kit, a pessimistic case for the software
    absorbing_free    the same, with the software free ($1): the most absorbing alone could do
An older truck still needs collision avoidance and adaptive cruise in every design (config.MATCH.adas_cost).
For each design: adoption today, later and in the long run, whether a tipping point exists, the one-time rebate,
the corridor CO2 saved by source, and the price at which half the corridor's trucks would equip (to start unaided,
and to stay equipped): for the absorbing-only designs that is the most the software could cost.

Price sweep: absorbing alone at SWEEP_POINTS software prices from free to the kit's price. For each, the CO2 the
traffic behind saves (the pure externality) and the total, against the combined design. The break-even price is the
highest software price at which absorbing alone still delivers at least the combined design's saving to the traffic
behind (linear interpolation between sweep points): a standalone smoothing product would have to cost less than that
to do as much for the traffic behind as the bundle.

Run from the repo root, after s11_matching.py's inputs exist (s9c_reach.py --noise 0.2, s10_penetration.py):
    python3 scripts/s11c_single.py
    python3 scripts/s11c_single.py --peaked      # business-day hourly profile
    python3 scripts/s11c_single.py --no-sweep    # the four designs only
Outputs: results/tables/s11c_single{_peaked}.csv, s11c_single_sweep{_peaked}.csv
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from platoonwave import config
from platoonwave.adoption import evaluate_variants

U_CONG_HUMAN_LEAD = 0.282   # effective uptime in congestion behind a human-driven lead truck  [SIM s9, paper Tab. uptime]
VARIANT = "cross_selfish"   # the recommended pairing rule
FREE = 1.0                  # $: software free in effect (zero would make the rebate's share of the kit cost undefined)
SWEEP_POINTS = 8            # software prices from FREE to the kit's price, evenly spaced
COLUMNS = ["a_low", "a_low_later", "a_high", "a_after", "tipping", "rebate_usd", "usd_per_tonne",
           "corridor_kt_after", "corridor_kt_after_drafting", "corridor_kt_after_own", "corridor_kt_after_public",
           "kit_threshold_start", "kit_threshold_sustain"]


def designs(match=None, econ=None) -> dict[str, dict]:
    """Inputs of evaluate_variants for each design: match, econ, gs_scale, public_scale."""
    m = match if match is not None else config.MATCH
    e = econ if econ is not None else config.ECON
    software = replace(e, savings_coupled=0.0, coordination_cost_per_yr=0.0, coupled_mile_cost=0.0)
    return {
        "combined": dict(match=m, econ=e, gs_scale=1.0, public_scale=1.0),
        "platooning_only": dict(match=replace(m, u_cong=U_CONG_HUMAN_LEAD), econ=e, gs_scale=0.0, public_scale=0.0),
        "absorbing_only": dict(match=m, econ=software, gs_scale=1.0, public_scale=1.0),
        "absorbing_free": dict(match=m, econ=replace(software, equipment_cost=FREE), gs_scale=1.0, public_scale=1.0),
    }


def run(peaked: bool) -> pd.DataFrame:
    rows = []
    for name, kw in designs().items():
        t0 = time.time()
        summary, _ = evaluate_variants(kw["match"], kw["econ"], peaked=peaked, verbose=False,
                                       gs_scale=kw["gs_scale"], public_scale=kw["public_scale"])
        r = summary.set_index("variant").loc[VARIANT]
        rows.append({"design": name, "kit_cost": kw["econ"].equipment_cost, **{c: r[c] for c in COLUMNS}})
        print(f"  {name}: {time.time() - t0:.0f} s")
    return pd.DataFrame(rows)


def sweep_prices(kit_cost: float, n: int = SWEEP_POINTS) -> np.ndarray:
    """n software prices, evenly spaced from free (FREE) to the platooning kit's price."""
    p = np.linspace(0.0, kit_cost, n)
    p[0] = FREE
    return p


def break_even(prices, saving, target: float) -> float:
    """Highest price at which `saving` (falling with price) is still at least `target`, by linear interpolation.
    NaN if even the lowest price falls short; +inf if the highest price still reaches it."""
    prices, saving = np.asarray(prices, float), np.asarray(saving, float)
    if saving[0] < target:
        return float("nan")
    for i in range(1, len(prices)):
        if saving[i] < target:
            f = (saving[i - 1] - target) / (saving[i - 1] - saving[i])
            return float(prices[i - 1] + f * (prices[i] - prices[i - 1]))
    return float("inf")


def sweep(peaked: bool, combined: pd.Series) -> tuple[pd.DataFrame, dict]:
    base = designs()["absorbing_only"]
    rows = []
    for price in sweep_prices(config.ECON.equipment_cost):
        summary, _ = evaluate_variants(base["match"], replace(base["econ"], equipment_cost=float(price)),
                                       peaked=peaked, verbose=False, gs_scale=1.0, public_scale=1.0)
        r = summary.set_index("variant").loc[VARIANT]
        rows.append({"software_price": float(price), "a_after": r["a_after"],
                     "corridor_kt_after_public": r["corridor_kt_after_public"],
                     "corridor_kt_after": r["corridor_kt_after"]})
        print(f"  software at ${price:,.0f}: {100 * r['a_after']:.0f}% equipped")
    sw = pd.DataFrame(rows)
    even = {"public": break_even(sw["software_price"], sw["corridor_kt_after_public"],
                                 float(combined["corridor_kt_after_public"])),
            "total": break_even(sw["software_price"], sw["corridor_kt_after"], float(combined["corridor_kt_after"]))}
    return sw, even


def describe(price: float) -> str:
    if np.isnan(price):
        return "at no price, not even free"
    if np.isinf(price):
        return "at every price up to the kit's"
    return f"only below ${price:,.0f} a truck"


def main() -> None:
    ap = argparse.ArgumentParser(description="Each technology on its own (Sec. 11)")
    ap.add_argument("--peaked", action="store_true", help="business-day hourly profile instead of flat")
    ap.add_argument("--no-sweep", action="store_true", help="skip the software price sweep")
    args = ap.parse_args()
    sfx = "_peaked" if args.peaked else ""
    print(f"traffic profile: {'business-day' if args.peaked else 'flat'}")
    out = run(args.peaked)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.TABLES / f"s11c_single{sfx}.csv", index=False)
    show = out[["design", "kit_cost", "a_low", "a_low_later", "a_after", "tipping", "rebate_usd",
                "corridor_kt_after", "kit_threshold_start", "kit_threshold_sustain"]]
    with pd.option_context("display.width", 220):
        print("\nadoption (share of corridor trucks equipped) and corridor CO2 (kt a year), long run:")
        print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print("\ncorridor CO2 by source, long run (kt a year):")
        print(out[["design", "corridor_kt_after_drafting", "corridor_kt_after_own", "corridor_kt_after_public"]]
              .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    if args.no_sweep:
        return
    print("\nprice sweep, absorbing alone:")
    combined = out.set_index("design").loc["combined"]
    sw, even = sweep(args.peaked, combined)
    sw.to_csv(config.TABLES / f"s11c_single_sweep{sfx}.csv", index=False)
    with pd.option_context("display.width", 220):
        print(sw.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\ncombined design: {combined['corridor_kt_after_public']:.2f} kt a year saved by the traffic behind, "
          f"{combined['corridor_kt_after']:.2f} kt in all")
    print(f"absorbing alone matches the traffic-behind saving {describe(even['public'])}, "
          f"and the total saving {describe(even['total'])}")


if __name__ == "__main__":
    main()