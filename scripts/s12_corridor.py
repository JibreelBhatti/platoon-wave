"""Block I (paper Sec. 12): what the intervention is worth for the climate, and what it costs.

Reads saved outputs only (no simulation; a few seconds):
    results/tables/s11_matching_summary{sfx}.csv   base case, one row per pairing rule (s11_matching.py)
    results/tables/s11b_lhs_runs{sfx}.csv          10,000 draws of every input (s11b_sensitivity.py)

Run from the repo root:
    python3 scripts/s12_corridor.py              # flat traffic profile (base case)
    python3 scripts/s12_corridor.py --peaked     # business-day profile

Four parts, each for the base case and across the draws (median and 5th-95th percentile):
  1. Corridor CO2 saved a year in the long run, by source, as a share of the corridor's truck CO2,
     and in passenger-car equivalents (EPA: a typical passenger vehicle emits 4.6 t CO2 a year).
  2. Programme cost of the one-time rebate per eligible corridor truck and per tonne, against EPA's
     social cost of carbon ($190/t, 2020 dollars, 2% discount rate, 2020 emissions). As a less
     important illustration, the same cost if every US combination truck (FHWA: 3,482,896 in 2024)
     were eligible: the model cannot count how many distinct trucks use I-24.
  3. Learning curve: how far the kit cost must fall for adoption to start with no rebate
     (K -> kit_threshold_start), and how many doublings of cumulative kit production that takes at
     EPA's mobile-source progress ratio of 0.843 (cost falls to 84.3% per doubling).
  4. National order of magnitude (rough): the corridor's saving as a share of its truck CO2, applied
     to US combination-truck miles on Interstates (FHWA VM-1 2024: 59,367 M rural + 49,968 M urban),
     at the corridor's own fuel per truck-mile. This assumes every Interstate truck-mile looks like
     I-24 (truck density, share congested): rural Interstates are less congested, urban ones more.

Outputs: results/tables/s12_corridor{sfx}.csv (one row per pairing rule and quantity)
         results/figures/s12_co2_distribution{sfx}.png (recommended design: CO2 saved across the draws)
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from platoonwave import config

CAR_T_PER_YR = 4.6                 # [SRC epa_car] typical passenger vehicle, t CO2 a year
SCC_USD_PER_T = 190.0              # [SRC epa_scc2023] 2020 emissions, 2% near-term discount rate, 2020 dollars
US_COMBINATION_TRUCKS = 3_482_896  # [SRC fhwa_vm1_2024] registered in 2024 (illustration only)
PROGRESS_RATIO = 0.843             # [SRC epa_learning2016] mobile-source central estimate, cost per doubling
INTERSTATE_COMBO_MI = (59_367 + 49_968) * 1e6   # [SRC fhwa_vm1_2024] combination trucks, rural + urban Interstate
RULES = ("within", "cross_follower", "cross_selfish", "cross_coop")
GREEN, INK, INK_2, GRID = "#00b894", "#222222", "#6b6b6b", "#ececec"   # as s11_matching.py


def q(x: pd.Series) -> tuple[float, float, float]:
    """5th percentile, median and 95th percentile (NaN if empty)."""
    x = x.dropna()
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    return tuple(float(v) for v in np.percentile(x, [5, 50, 95]))   # type: ignore[return-value]


def learning(kit: pd.Series, k_start: pd.Series) -> pd.DataFrame:
    """Fall in kit cost needed for adoption to start unaided, and doublings of cumulative production.

    Draws where adoption already starts (K <= K*) need no fall (0 doublings). Where no kit cost starts
    adoption (K* <= 0), the fall is not reachable by price alone (NaN).
    """
    ratio = (k_start / kit).where(k_start > 0)
    fall = (1 - ratio).clip(lower=0)
    doublings = (np.log(ratio) / np.log(PROGRESS_RATIO)).clip(lower=0)
    return pd.DataFrame({"fall": fall, "doublings": doublings, "multiple": 2.0 ** doublings})


def kg_per_truck_mi(runs: pd.DataFrame) -> pd.Series:
    """The corridor's truck CO2 per truck-mile, from its own totals (corridor_totals in adoption.py)."""
    mt = config.MATCH
    truck_mi_yr = 365 * mt.vehicles_per_day * runs["truck_share"] * runs["corridor_mi"]
    return runs["corridor_truck_co2_kt"] * 1e6 / truck_mi_yr


def summarize(base: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(rule: str, name: str, base_value: float, draws: pd.Series | None, note: str = "") -> None:
        p05, med, p95 = q(draws) if draws is not None else (np.nan, np.nan, np.nan)
        rows.append({"variant": rule, "quantity": name, "base": base_value, "p05": p05, "median": med,
                     "p95": p95, "note": note})

    mt = config.MATCH
    for rule in RULES:
        b = base[base["variant"] == rule].iloc[0]
        r = runs[runs["variant"] == rule]
        b_kg_mi = float(b["corridor_truck_co2_kt"]) * 1e6 / (365 * mt.vehicles_per_day * mt.truck_share
                                                             * mt.corridor_mi)
        # 1. corridor CO2
        add(rule, "equipped share, long run", b["a_after"], r["a_after"])
        add(rule, "P(ends >= 50% equipped)", np.nan, None, f"{(r['a_after'] >= 0.5).mean():.3f}")
        for c in ("corridor_kt_after", "corridor_kt_after_drafting", "corridor_kt_after_own",
                  "corridor_kt_after_public", "corridor_kt_today"):
            add(rule, c.replace("corridor_kt_", "corridor kt/yr, "), b[c], r[c])
        add(rule, "share of corridor truck CO2", b["corridor_share_of_truck_co2_after"],
            r["corridor_share_of_truck_co2_after"])
        add(rule, "passenger cars equivalent", b["corridor_kt_after"] * 1000 / CAR_T_PER_YR,
            r["corridor_kt_after"] * 1000 / CAR_T_PER_YR)
        # 2. programme cost (draws with a rebate only, plus how often one is needed)
        need = (r["rebate_usd"] > 0) & np.isfinite(r["rebate_usd"])      # as s11b: a finite rebate tips it
        add(rule, "P(rebate needed)", np.nan, None, f"{need.mean():.3f}")
        add(rule, "P(no rebate is enough)", np.nan, None, f"{np.isinf(r['rebate_usd']).mean():.3f}")
        add(rule, "rebate $ per equipping truck", b["rebate_usd"], r.loc[need, "rebate_usd"], "draws with a rebate")
        add(rule, "cost $ per eligible corridor truck", b["cost_per_corridor_truck"],
            r.loc[need, "cost_per_corridor_truck"], "draws with a rebate")
        add(rule, "$ per tonne", b["usd_per_tonne"], r.loc[need, "usd_per_tonne"], "draws with a rebate")
        below = (r.loc[need, "usd_per_tonne"] < SCC_USD_PER_T).mean() if need.any() else np.nan
        add(rule, "P($/t below social cost of carbon | rebate)", np.nan, None, f"{below:.3f}")
        add(rule, "US-wide cost $M if every combination truck eligible", b["cost_per_corridor_truck"]
            * US_COMBINATION_TRUCKS / 1e6, r.loc[need, "cost_per_corridor_truck"] * US_COMBINATION_TRUCKS / 1e6,
            "illustration; draws with a rebate")
        # 3. learning curve
        lb = learning(pd.Series([config.ECON.equipment_cost]), pd.Series([float(b["kit_threshold_start"])]))
        lr = learning(r["kit_cost"], r["kit_threshold_start"])
        short = r["a_low"] < 0.5                                     # draws where adoption does not start high today
        add(rule, "kit threshold to start unaided $", b["kit_threshold_start"], r["kit_threshold_start"])
        add(rule, "kit cost fall needed", lb["fall"].iloc[0], lr.loc[short, "fall"], "draws not high today")
        add(rule, "doublings of cumulative production", lb["doublings"].iloc[0], lr.loc[short, "doublings"],
            "draws not high today")
        add(rule, "cumulative production multiple", lb["multiple"].iloc[0], lr.loc[short, "multiple"],
            "draws not high today")
        add(rule, "P(within one doubling | not high today)", np.nan, None,
            f"{(lr.loc[short, 'doublings'] <= 1).mean():.3f}")
        # 4. national order of magnitude
        add(rule, "US Interstate Mt/yr (rough)", b["corridor_share_of_truck_co2_after"] * INTERSTATE_COMBO_MI
            * b_kg_mi / 1e9, r["corridor_share_of_truck_co2_after"] * INTERSTATE_COMBO_MI * kg_per_truck_mi(r) / 1e9)
    return pd.DataFrame(rows)


def figure(base: pd.DataFrame, runs: pd.DataFrame, profile: str, path) -> None:
    """Histogram of the corridor CO2 the recommended design saves, across the draws.

    Draws where no truck equips get their own bar left of zero, so the spike neither hides nor merges with
    draws that save a little.
    """
    r = runs[runs["variant"] == "cross_selfish"]
    kt = r["corridor_kt_after"].to_numpy(float)
    none = r["a_after"].to_numpy(float) < 1e-3
    n = len(kt)
    b = float(base.loc[base["variant"] == "cross_selfish", "corridor_kt_after"].iloc[0])
    med = float(np.median(kt))
    bins = np.arange(0.0, np.ceil(kt.max()) + 1.0, 1.0).tolist()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.hist(kt[~none], bins=bins, weights=np.full((~none).sum(), 100.0 / n), color=GREEN,
            edgecolor="white", linewidth=0.6)
    ax.bar(-1.5, 100.0 * none.mean(), width=1.0, color=INK_2, edgecolor="white", linewidth=0.6)
    ax.annotate(f"no truck equips:\n{100 * none.mean():.0f}% of draws", (-1.0, 50.0 * none.mean()),
                xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    ax.set_xlim(-2.5, float(np.quantile(kt, 0.999)) + 1.0)
    top = ax.get_ylim()[1]
    # the left line is labelled on its left, the right line on its right, so close lines never collide
    lines = sorted(((b, f"base case {b:.1f} kt", "--"), (med, f"median {med:.1f} kt", "-")))
    for (x, label, ls), side in zip(lines, ("left", "right")):
        ax.axvline(x, color=INK, lw=1, ls=ls)
        ax.annotate(label, (x, top * 0.97), xytext=(-4 if side == "left" else 4, 0), textcoords="offset points",
                    fontsize=8, color=INK, va="top", ha="right" if side == "left" else "left")
    ax.set_xlabel("CO$_2$ saved on the corridor in the long run (kt a year)", color=INK)
    ax.set_ylabel("share of draws (%)", color=INK)
    ax.set_title(f"Recommended design (any fleet, each truck acts for itself), {profile} profile, "
                 f"{n:,} draws", fontsize=10, color=INK, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_2, labelsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Climate value and programme cost (Block I)")
    ap.add_argument("--peaked", action="store_true", help="business-day profile instead of flat")
    args = ap.parse_args()
    sfx = "_peaked" if args.peaked else ""
    base = pd.read_csv(config.TABLES / f"s11_matching_summary{sfx}.csv")
    runs = pd.read_csv(config.TABLES / f"s11b_lhs_runs{sfx}.csv")
    missing = [c for c in ("corridor_kt_after", "kit_threshold_start", "cost_per_corridor_truck")
               if c not in base.columns]
    if missing:
        raise SystemExit(f"s11_matching_summary{sfx}.csv lacks {missing}; rerun s11_matching.py")
    out = summarize(base, runs)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.TABLES / f"s12_corridor{sfx}.csv", index=False)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    figure(base, runs, "business-day" if args.peaked else "flat", config.FIGURES / f"s12_co2_distribution{sfx}.png")
    print(f"traffic profile: {'business-day' if args.peaked else 'flat'}; {runs['draw'].nunique()} draws; "
          f"base from s11_matching_summary{sfx}.csv")
    with pd.option_context("display.width", 220, "display.max_rows", None, "display.max_colwidth", 60):
        for rule in RULES:
            print(f"\n{rule}")
            print(out[out["variant"] == rule].drop(columns="variant").to_string(
                index=False, float_format=lambda v: f"{v:,.3f}" if abs(v) < 10 else f"{v:,.1f}"))


if __name__ == "__main__":
    main()