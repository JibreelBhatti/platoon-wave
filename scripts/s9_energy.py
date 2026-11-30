"""Block E/I experiment: private and public fuel effects of the absorbing lead truck.

Run from the repo root (needs s0c_wavex.py outputs):
    python3 scripts/s9_energy.py                     # 200 leaders x 3 seeds (about 15-25 min)
    python3 scripts/s9_energy.py --seeds 1 --n-leaders 50     # quick look
    python3 scripts/s9_energy.py --fuel affine       # conservative fuel model with idle fuel; outputs end in _affine

For each virtual leader and seed, and each lead-truck configuration ("idm" human-driven, "absorber" always on,
"switched" absorbing only above ABSORBER.v_switch_mph):
  1. lead truck behind the traffic, with lead-gap cut-ins (controller.simulate_absorber);
  2. follower truck behind it, with coupling and inter-truck cut-ins (platoon.simulate_platoon);
  3. a string of N_CARS human-driven cars behind the follower (microsim.simulate_string).
Fuel comes from the road-load model (energy.py). Coupled trucks get drag reduction beta, calibrated so that
full-time coupling at 65 mph saves delta_ref.

PRIVATE: fuel of the two trucks per 100 truck-miles, with coupling (the fleet's actual bill) and without it.
    The absorber is privately worthwhile on these miles if the absorber-led platoon uses less fuel than the
    human-led platoon. The share of a fleet's miles in such traffic scales both equally, so the sign does
    not depend on it.
PUBLIC: fuel and CO2 of the cars behind, per 100 car-miles and per crossing.
FACTORIAL (trucks, fixed trajectories): A = human lead without coupling, B = with, C = absorber without, D = with.

Outputs
    results/tables/s9_energy_runs.csv       one row per leader x configuration x seed
    results/tables/s9_energy_summary.csv    paired means and 95% intervals across leaders
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from platoonwave import config
from platoonwave.controller import AbsorberParams, CutinParams, pi_gains, safe_swing, simulate_absorber
from platoonwave.energy import (
    CAR_ENERGY, CAR_ENERGY_AFFINE, TRUCK_ENERGY, TRUCK_ENERGY_AFFINE, VehicleEnergy, calibrate_beta, trip_energy,
)
from platoonwave.microsim import simulate_string
from platoonwave.platoon import CouplingRules, FollowerParams, InterCutinParams, simulate_platoon
from platoonwave.wavex import build_field, mean_speed_lookup

DT = 0.2
N_CARS = 10          # [DECIDE] cars behind the platoon in which spillover is measured
MPH = config.MPH_TO_MS


def absorber_params(amp: float, omega: float, switched: bool) -> AbsorberParams:
    ab = config.ABSORBER
    k_g, k_i = pi_gains(ab.omega_n_over_omega * omega, ab.zeta) if ab.integral else (ab.k_g_over_omega * omega, 0.0)
    return AbsorberParams(rho=ab.rho_design, k_g=k_g, k_i=k_i, t_min=ab.t_min, tau_v=ab.tau_v,
                          swing_budget=float(safe_swing(amp, omega, ab.rho_design, k_g, ab.t_min, k_i)),
                          vbar_window_s=ab.vbar_window_s,
                          v_switch=ab.v_switch_mph * MPH if switched else None,
                          switch_band=ab.switch_band_mph * MPH)


def design_wave() -> tuple[float, float]:
    sw = pd.read_csv(config.TABLES / "s0c_wavex_sweep.csv")
    wk = sw[sw["dow"].isin(["Tue", "Wed", "Thu"]) & ~sw["holiday"]]
    return float(np.sqrt(2) * wk["amplitude_ms"].median()), float(2 * np.pi / wk["period_s"].median())


def one_run(lt, lx, lead_cfg, follower, rules, lead_cut, inter_cut, rng, vbar_fn, beta,
            truck_e: VehicleEnergy = TRUCK_ENERGY, car_e: VehicleEnergy = CAR_ENERGY) -> dict:
    lead = simulate_absorber(lt, lx, config.TRUCK, lead_cfg, lead_cut, rng=rng, dt=DT, record_every=1, vbar_fn=vbar_fn)
    p = simulate_platoon(lead.t, lead.x, lead.v, lead.a, config.TRUCK, follower, rules, inter_cut, rng=rng, dt=DT)
    b = beta * p.chi.astype(float)
    e = {
        "lead_off": trip_energy(p.v_lead, lead.a[: len(p.t)], DT, truck_e),
        "lead_on": trip_energy(p.v_lead, lead.a[: len(p.t)], DT, truck_e, b),
        "fol_off": trip_energy(p.v, p.a, DT, truck_e),
        "fol_on": trip_energy(p.v, p.a, DT, truck_e, b),
    }
    cars = simulate_string(p.t, p.x, [config.CAR] * N_CARS, lead_length=config.TRUCK.length, dt=DT)
    car_gal = car_mi = 0.0
    for j in range(1, N_CARS + 1):
        ce = trip_energy(cars.v[:, j], cars.a[:, j], DT, car_e)
        car_gal += ce["gallons"]
        car_mi += ce["miles"]
    truck_mi = e["lead_on"]["miles"] + e["fol_on"]["miles"]
    return {
        "truck_miles": truck_mi,
        "trucks_gal100_coupled": 100 * (e["lead_on"]["gallons"] + e["fol_on"]["gallons"]) / truck_mi,
        "trucks_gal100_uncoupled": 100 * (e["lead_off"]["gallons"] + e["fol_off"]["gallons"]) / truck_mi,
        "lead_gal100": 100 * e["lead_off"]["gallons"] / e["lead_off"]["miles"],
        "cars_gal100": 100 * car_gal / car_mi,
        "cars_gallons": car_gal,
        "cars_co2_kg": car_gal * car_e.kg_co2_per_gal,
        "car_miles": car_mi,
        "u_time": float(p.chi.mean()),
    }


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Per-leader means over seeds, then paired differences vs the human-led platoon, 95% across leaders."""
    cols = ["trucks_gal100_coupled", "trucks_gal100_uncoupled", "lead_gal100", "cars_gal100", "cars_co2_kg"]
    per = runs.groupby(["leader_id", "config"])[cols].mean().unstack("config")
    rows = []
    for col in cols:
        base = per[(col, "idm")]
        row = {"metric": col, "idm": base.mean()}
        for cfg in [c for c in per[col].columns if c != "idm"]:
            d = per[(col, cfg)] - base
            row[cfg] = per[(col, cfg)].mean()
            row[f"d_{cfg}"] = d.mean()
            row[f"d_{cfg}_ci"] = 1.96 * d.std() / np.sqrt(len(d))
            row[f"d_{cfg}_pct"] = 100 * d.mean() / base.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def factorial_table(runs: pd.DataFrame) -> pd.DataFrame:
    m = runs.groupby("config")[["trucks_gal100_uncoupled", "trucks_gal100_coupled"]].mean()
    unc = dict(zip(m.index, m["trucks_gal100_uncoupled"].to_numpy(dtype=float)))
    cpl = dict(zip(m.index, m["trucks_gal100_coupled"].to_numpy(dtype=float)))
    out = []
    for cfg in [c for c in m.index if c != "idm"]:
        y_a, y_b = float(unc["idm"]), float(cpl["idm"])
        y_c, y_d = float(unc[cfg]), float(cpl[cfg])
        out.append({"absorber": cfg, "A": y_a, "B": y_b, "C": y_c, "D": y_d,
                    "coupling": y_a - y_b, "smoothing": y_a - y_c, "interaction": y_b + y_c - y_a - y_d,
                    "total": y_a - y_d, "private_D_vs_B": y_b - y_d})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Private and public fuel effects of the absorbing lead truck")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-leaders", type=int, default=None)
    ap.add_argument("--fuel", choices=["proportional", "affine"], default="proportional",
                    help="fuel model: proportional to positive wheel work, or affine with idle fuel (conservative)")
    args = ap.parse_args()
    truck_e, car_e = (TRUCK_ENERGY_AFFINE, CAR_ENERGY_AFFINE) if args.fuel == "affine" else (TRUCK_ENERGY, CAR_ENERGY)
    suffix = "_affine" if args.fuel == "affine" else ""
    config.TABLES.mkdir(parents=True, exist_ok=True)

    amp, omega = design_wave()
    pl, ab = config.PLATOON, config.ABSORBER
    cfgs = {"idm": None, "absorber": absorber_params(amp, omega, False), "switched": absorber_params(amp, omega, True)}
    follower = FollowerParams(h=pl.h, k_s=pl.k_s, k_v=pl.k_v, k_a=pl.k_a)
    rules = CouplingRules(v_off=pl.v_off, v_on=pl.v_on, t_form=pl.t_form, h_aero=pl.h_aero)
    lead_cut = CutinParams(rate_safe=ab.cutin_rate_safe, ell=ab.cutin_ell, t_ref=ab.t_min, s_ref=config.TRUCK.s0)
    inter_cut = InterCutinParams(rate_safe=ab.cutin_rate_safe, ell=ab.cutin_ell, t_ref=ab.t_min, s_ref=config.TRUCK.s0,
                                 stay_mean_s=pl.cutter_stay_mean_s, exit_ell=pl.cutter_exit_ell)
    vbar_fn = mean_speed_lookup(build_field(config.WAVEX.date), ab.vbar_window_s)
    beta = calibrate_beta()
    print(f"beta = {beta:.3f}; {N_CARS} cars behind the platoon; switch at {ab.v_switch_mph} mph; fuel model: {args.fuel}")

    leaders = pd.read_parquet(config.DATA_PROCESSED / "virtual_leaders.parquet")
    ids = sorted(leaders["leader_id"].unique())[: args.n_leaders]
    rows, t0 = [], time.time()
    for n, lid in enumerate(ids):
        L = leaders[leaders["leader_id"] == lid]
        lt, lx = L["t"].to_numpy(), L["x"].to_numpy()
        for s in range(args.seeds):
            for name, cfg in cfgs.items():
                rng = np.random.default_rng([config.SIM.base_seed, int(lid), s])
                rows.append({"leader_id": lid, "seed": s, "config": name,
                             **one_run(lt, lx, cfg, follower, rules, lead_cut, inter_cut, rng, vbar_fn, beta,
                                       truck_e, car_e)})
        if n == 0:
            per = time.time() - t0
            print(f"first leader took {per:.1f} s; estimated total {per * len(ids) / 60:.1f} min")

    runs = pd.DataFrame(rows)
    runs.to_csv(config.TABLES / f"s9_energy_runs{suffix}.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(config.TABLES / f"s9_energy_summary{suffix}.csv", index=False)
    fact = factorial_table(runs)
    fact.to_csv(config.TABLES / f"s9_energy_factorial{suffix}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", None, "display.precision", 3):
        print("\npaired differences vs the human-led platoon (negative = less fuel):")
        print(summary)
        print("\nfactorial, two trucks, gallons per 100 truck-miles (savings positive):")
        print(fact)


if __name__ == "__main__":
    main()