"""Experiment E1: ring-road validation of the driver model and simulator.

Three parts, each producing one figure and printed numbers:
  A. Phantom jam    one brief brake tap on an equilibrium ring; does a stop-and-go
                    wave form, and what does it look like?
  B. Growth check   a tiny tap; does it grow at the rate linear theory predicts?
  C. Density sweep  repeat for different numbers of cars on the same ring; does
                    theory correctly predict which densities form waves?

Run from the repo root:
    python scripts/s1a_ring_road.py              # literature IDM parameters
    python scripts/s1a_ring_road.py --T 1.2 --a 1.0
    python scripts/s1a_ring_road.py --quick      # shorter runs while debugging

Outputs: results/figures/s1a_*.png and results/tables/s1a_*.csv
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from platoonwave.idm import IDMParams, equilibrium_speed
from platoonwave.microsim import Perturbation, simulate_ring, speed_spread
from platoonwave.stability import ring_mode_growth_rates, string_stability_margin

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"
STOPPED = 0.1       # m/s; below this a vehicle counts as stopped
WAVE_THRESHOLD = 0.1  # m/s; above this the *simulation* is called "a wave formed"
LOG_FLOOR = 1e-10    # m/s; display floor so truly-zero spreads are visible on a log axis


def wave_stats(res, t_from: float) -> dict:
    """Summary of the settled traffic state after t_from (s)."""
    late = res.t >= t_from
    v = res.v[late]
    return {
        "speed_spread_mps": speed_spread(res, t_from),
        "min_speed_mps": float(v.min()),
        "max_speed_mps": float(v.max()),
        "share_time_stopped": float((v < STOPPED).mean()),
    }


def part_a_phantom_jam(p: IDMParams, n: int, length: float, t_end: float, dt: float) -> dict:
    v_e = equilibrium_speed(length / n - p.length, p)
    tap = Perturbation(vehicle=0, t_start=10.0, duration=2.0, decel=1.0)
    res = simulate_ring([p] * n, length, t_end, dt=dt, perturb=tap, record_every=int(round(1 / dt)))
    stats = {"equilibrium_speed_mps": v_e,
             "stability_margin": string_stability_margin(v_e, p),
             "max_ring_growth_rate": float(ring_mode_growth_rates(n, length, p).max()),
             **wave_stats(res, t_from=0.75 * t_end)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    sc = ax1.scatter(np.repeat(res.t, n), np.mod(res.x, length).ravel(), c=res.v.ravel(),
                     s=0.6, cmap="RdYlGn", vmin=0, rasterized=True)
    fig.colorbar(sc, ax=ax1, label="speed (m/s)")
    ax1.set(xlabel="time (s)", ylabel="position on ring (m)",
            title=f"{n} cars on a {length:.0f} m ring: one brake tap at t = 10 s")
    ax2.plot(res.t, res.v[:, n // 2], lw=0.8)
    ax2.set(xlabel="time (s)", ylabel="speed (m/s)", title=f"Speed of car {n // 2}")
    fig.tight_layout()
    fig.savefig(FIGS / "s1a_phantom_jam.png", dpi=150)
    plt.close(fig)
    return stats


def part_b_growth_check(p: IDMParams, n: int, length: float, dt: float, quick: bool) -> dict:
    """A tiny tap stays in the linear regime long enough to measure its growth rate."""
    predicted = float(ring_mode_growth_rates(n, length, p).max())
    t_end = 250.0 if quick else 400.0
    tap = Perturbation(vehicle=0, t_start=5.0, duration=1.0, decel=0.02)
    res = simulate_ring([p] * n, length, t_end, dt=dt, perturb=tap, record_every=int(round(1 / dt)))
    sd = res.v.std(axis=1)
    window = (res.t >= 100) & (res.t <= t_end - 50) & (sd > 0)
    slope, intercept = np.polyfit(res.t[window], np.log(sd[window]), 1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(res.t, sd, lw=1, label="simulation")
    ax.semilogy(res.t[window], np.exp(intercept + predicted * res.t[window]), "--",
                label=f"theory: growth rate {predicted:.4f}/s")
    ax.set(xlabel="time (s)", ylabel="spread of speeds (m/s, log scale)",
           title="Early growth of a tiny disturbance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "s1a_growth_check.png", dpi=150)
    plt.close(fig)
    return {"predicted_growth_rate": predicted, "measured_growth_rate": float(slope),
            "relative_error": float(abs(slope - predicted) / abs(predicted)) if predicted else np.nan}


def find_critical_density(df: pd.DataFrame) -> float:
    """Density where the predicted growth rate first crosses from negative to
    positive, found by linear interpolation between the two bracketing rows.

    Returns NaN if the growth rate is never negative, or never crosses upward,
    in the range tested.
    """
    rate = df.max_ring_growth_rate.to_numpy()
    dens = df.density_veh_per_km.to_numpy()
    crossings = np.where((rate[:-1] <= 0) & (rate[1:] > 0))[0]
    if len(crossings) == 0:
        return float("nan")
    i = crossings[0]
    x0, x1 = dens[i], dens[i + 1]
    y0, y1 = rate[i], rate[i + 1]
    return float(x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0))


def part_c_density_sweep(p: IDMParams, length: float, dt: float, quick: bool) -> pd.DataFrame:
    """Theory vs simulation across densities. Waves need time to grow, so near
    the stability boundary a slowly growing wave may still be small at t_end.

    The figure is split into two stacked panels sharing the density axis, so
    that "theory predicts a wave" and "a wave actually formed" can be read off
    at the same x-position, instead of two independently-scaled curves on a
    shared twin axis.
    """
    t_end = 600.0 if quick else 1500.0
    n_max = int(length // (p.length + p.s0))           # beyond this the ring is jammed solid
    counts = range(8, n_max, 1 if not quick else 3)
    rows = []
    for n in counts:
        v_e = equilibrium_speed(length / n - p.length, p)
        tap = Perturbation(vehicle=0, t_start=10.0, duration=2.0, decel=1.0)
        res = simulate_ring([p] * n, length, t_end, dt=dt, perturb=tap, record_every=int(round(1 / dt)))
        rows.append({"n_vehicles": n, "density_veh_per_km": 1000 * n / length,
                     "equilibrium_speed_mps": v_e,
                     "max_ring_growth_rate": float(ring_mode_growth_rates(n, length, p).max()),
                     **wave_stats(res, t_from=0.75 * t_end)})
    df = pd.DataFrame(rows)

    rate = df.max_ring_growth_rate.to_numpy()
    spread = df.speed_spread_mps.to_numpy()
    theory_unstable = rate > 0
    sim_unstable = spread > WAVE_THRESHOLD
    agree = float((theory_unstable == sim_unstable).mean())
    density_c = find_critical_density(df)

    fig, (ax_th, ax_sim) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})

    # --- top panel: theory only ---------------------------------------------------
    ax_th.plot(df.density_veh_per_km, rate, "k.-", lw=1)
    ax_th.axhline(0, color="k", lw=0.6)
    ax_th.fill_between(df.density_veh_per_km, rate, 0, where=theory_unstable,
                        color="tab:red", alpha=0.15, interpolate=True)
    ax_th.fill_between(df.density_veh_per_km, rate, 0, where=~theory_unstable,
                        color="tab:green", alpha=0.15, interpolate=True)
    ax_th.set_ylabel("predicted growth rate (1/s)")
    ax_th.set_title("Theory: does a tiny brake tap grow or decay?")

    # --- bottom panel: simulation, log scale, colored by theory's verdict ---------
    colors = np.where(theory_unstable, "tab:red", "tab:green")
    ax_sim.bar(df.density_veh_per_km, np.clip(spread, LOG_FLOOR, None), width=2.5,
               color=colors, alpha=0.7, edgecolor="black", linewidth=0.4)
    ax_sim.set_yscale("log")
    ax_sim.set_xlabel("density (vehicles/km)")
    ax_sim.set_ylabel(f"simulated speed spread at t={t_end:.0f}s\n"
                      f"(m/s, log scale; floored at {LOG_FLOOR:.0e})")
    ax_sim.set_title("Simulation: how strong is the settled wave?")
    ax_sim.legend(handles=[
        Patch(facecolor="tab:red", edgecolor="black", alpha=0.7, label="theory: unstable"),
        Patch(facecolor="tab:green", edgecolor="black", alpha=0.7, label="theory: stable"),
    ], loc="upper right", fontsize=8)

    if np.isfinite(density_c):
        for ax in (ax_th, ax_sim):
            ax.axvline(density_c, color="tab:blue", ls="--", lw=1)
        ax_th.text(density_c, ax_th.get_ylim()[1] * 0.92,
                   f" theory's critical\n density: {density_c:.0f} veh/km",
                   color="tab:blue", fontsize=8, va="top")

    fig.suptitle(f"Which densities form waves?  Theory and simulation agree at "
                 f"{agree:.0%} of {len(df)} densities tested")
    fig.tight_layout()
    fig.savefig(FIGS / "s1a_density_sweep.png", dpi=150)
    plt.close(fig)

    print(f"   critical density (theory)  {density_c:.1f} veh/km")
    print(f"   agreement with simulation  {agree:.0%}  (wave threshold: spread > {WAVE_THRESHOLD} m/s)")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=22, help="vehicles on the ring (parts A, B)")
    ap.add_argument("--length", type=float, default=260.0, help="ring length (m)")
    ap.add_argument("--T", type=float, help="override IDM time headway (s)")
    ap.add_argument("--a", type=float, help="override IDM max acceleration (m/s^2)")
    ap.add_argument("--t-end", type=float, default=1200.0, help="duration of part A (s)")
    ap.add_argument("--dt", type=float, default=0.1, help="time step (s)")
    ap.add_argument("--quick", action="store_true", help="shorter runs for debugging")
    args = ap.parse_args()

    overrides = {k: v for k, v in (("T", args.T), ("a", args.a)) if v is not None}
    p = replace(IDMParams(), **overrides)
    FIGS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    print(f"IDM parameters: {p}\n")

    a = part_a_phantom_jam(p, args.n, args.length, 600.0 if args.quick else args.t_end, args.dt)
    print("A. Phantom jam")
    for k, v in a.items():
        print(f"   {k:24s} {v: .4f}")

    b = part_b_growth_check(p, args.n, args.length, args.dt, args.quick)
    print("\nB. Growth check (tiny tap)")
    for k, v in b.items():
        print(f"   {k:24s} {v: .4f}")

    print("\nC. Density sweep")
    c = part_c_density_sweep(p, args.length, args.dt, args.quick)
    print(c[["density_veh_per_km", "equilibrium_speed_mps", "max_ring_growth_rate",
             "speed_spread_mps", "share_time_stopped"]].round(4).to_string(index=False))

    pd.DataFrame([{**vars(p), **a, **b}]).to_csv(TABLES / "s1a_summary.csv", index=False)
    c.to_csv(TABLES / "s1a_density_sweep.csv", index=False)
    print(f"\nFigures in {FIGS.relative_to(ROOT)}, tables in {TABLES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()