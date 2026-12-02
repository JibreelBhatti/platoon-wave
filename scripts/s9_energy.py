"""Block E/I experiment: private and public fuel effects of the absorbing lead truck.

Run from the repo root (needs s0c_wavex.py outputs):
    python3 scripts/s9_energy.py                     # 200 leaders x 3 seeds (about 15-25 min)
    python3 scripts/s9_energy.py --seeds 1 --n-leaders 50     # quick look
    python3 scripts/s9_energy.py --fuel affine       # conservative fuel model with idle fuel; outputs end in _affine

Sensitivity (paper Sec. 13), each run against the same leaders and seeds, outputs suffixed accordingly:
    --vbar posted        mean speed as a posted VSL sign would show it: rounded to 10 mph, clipped to 30-70
    --vbar own           no feed: the truck's own trailing average of the traffic ahead (self-contained)
    --vbar rds           the corridor's detector stations, interpolated to the truck (wavex.station_lookup);
                         the WaveX grid is located in mile markers by matching station speeds (printed)
    --cutin-rate 2       cut-ins per hour at the safe gap (base: ABSORBER.cutin_rate_safe, 1 per hour)
    --cutin-ell 100      metres of excess gap per e-fold increase in cut-in risk (base: ABSORBER.cutin_ell, 50)
    --configs idm,absorber   skip the switched absorber (not carried forward) to save a third of the time
    --date 2024-06-12    another day: its virtual leaders (s0c_wavex.py --date) AND its speed field for the
                         mean-speed feed; outputs end in _<date> (checks/check_days.py)
    --dt 0.1             time step of the simulation in seconds (base DT = 0.2); outputs end in _dt0.1
    --tag daycheck       extra output suffix, so a check run never overwrites the base tables
    --ev                 also summarize wheel energy as an electric drivetrain would draw it (outputs end in _ev):
                         positive wheel work minus a share r of the braking energy that regenerative braking
                         returns to the wheels (round trip: wheels -> battery -> wheels), for r in REGEN.
                         Energy at the wheels, so the percentage saving does not depend on drivetrain
                         efficiency. Same mass and drag as the diesel vehicles (a battery truck is heavier;
                         see paper Sec. 14). r = 0 reproduces the proportional diesel model (a check).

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
from platoonwave.controller import (
    AbsorberParams, CutinParams, pi_gains, posted_speed, safe_swing, simulate_absorber,
)
from platoonwave.energy import (
    CAR_ENERGY, CAR_ENERGY_AFFINE, TRUCK_ENERGY, TRUCK_ENERGY_AFFINE, VehicleEnergy, calibrate_beta, trip_energy,
)
from platoonwave.microsim import simulate_string
from platoonwave.platoon import CouplingRules, FollowerParams, InterCutinParams, simulate_platoon
from platoonwave.wavex import align_stations, build_field, load_rds, mean_speed_lookup, station_lookup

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


def make_vbar(source: str, field, window_s: float):
    """Mean-speed source for the absorber.

    ideal   trailing mean of the measured speed field at the truck's position (a detector everywhere)
    posted  the same, rounded to 10 mph and clipped to 30-70 mph, as a variable speed limit sign shows it
    own     None: simulate_absorber then uses the truck's own trailing average of the traffic ahead
    rds     the detector stations' trailing mean, interpolated between stations to the truck's position
    """
    if source == "rds":
        st = load_rds(field.date)
        fit = align_stations(field, st)
        print(f"detectors: {len(st.mm)} stations (mile {st.mm.min():.1f}-{st.mm.max():.1f}), "
              f"{len(st.t_s)} updates; grid x = 0 at mile {fit['mm_x0']:.2f}, "
              f"mean correlation {fit['score']:.2f}")
        return station_lookup(st, fit["mm_x0"], fit["downstream_sign"], window_s)
    field_lookup = mean_speed_lookup(field, window_s)
    if source == "ideal":
        return field_lookup
    if source == "posted":
        def vbar(t: float, x: float) -> float:
            return float(posted_speed(np.array([field_lookup(t, x)]), 10.0, (30.0, 70.0))[0])
        return vbar
    if source == "own":
        return None
    raise ValueError(source)


# Share of braking energy an electric drivetrain returns to the wheels, round trip (r):
#   0.15  low: real-world regeneration recovers 15-60% of braking energy to the battery [SRC ev_review2025],
#         times ~0.88 battery-to-wheels [SRC boretti2013 via wvu], rounded up from 0.13
#   0.5   typical: a BMW i3's regenerative braking system averaged 60.1% [SRC kers2023], times ~0.88 -> 0.53
#   0.7   best: round-trip regenerative braking efficiency of a current EV reaches 70% [SRC boretti2013]
#   0     no regeneration: equals the proportional diesel model (check)
REGEN = (0.0, 0.15, 0.5, 0.7)
EV_COLS = [f"{who}_wheel_kwh100_r{r:g}" for who in ("lead", "cars") for r in REGEN]


def ev_kwh100(pos_j: float, brake_j: float, miles: float) -> dict[str, float]:
    """Net wheel energy per 100 miles (kWh) for each regeneration share r: positive work minus r x braking."""
    return {f"r{r:g}": 100 * (pos_j - r * brake_j) / 3.6e6 / miles for r in REGEN}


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
    car_gal = car_mi = car_pos = car_brake = 0.0
    for j in range(1, N_CARS + 1):
        ce = trip_energy(cars.v[:, j], cars.a[:, j], DT, car_e)
        car_gal += ce["gallons"]
        car_mi += ce["miles"]
        car_pos += ce["wheel_pos_J"]
        car_brake += ce["brake_J"]
    lo = e["lead_off"]
    ev = {f"lead_wheel_kwh100_{k}": v for k, v in ev_kwh100(lo["wheel_pos_J"], lo["brake_J"], lo["miles"]).items()}
    ev.update({f"cars_wheel_kwh100_{k}": v for k, v in ev_kwh100(car_pos, car_brake, car_mi).items()})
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
        "lead_fallback_share": float(np.mean(lead.fallback)),
        **ev,
    }


def summarize(runs: pd.DataFrame, extra: tuple[str, ...] = ()) -> pd.DataFrame:
    """Per-leader means over seeds, then paired differences vs the human-led platoon, 95% across leaders."""
    cols = ["trucks_gal100_coupled", "trucks_gal100_uncoupled", "lead_gal100", "cars_gal100", "cars_co2_kg",
            "u_time", *extra]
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
    global DT
    ap = argparse.ArgumentParser(description="Private and public fuel effects of the absorbing lead truck")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-leaders", type=int, default=None)
    ap.add_argument("--fuel", choices=["proportional", "affine"], default="proportional",
                    help="fuel model: proportional to positive wheel work, or affine with idle fuel (conservative)")
    ap.add_argument("--vbar", choices=["ideal", "posted", "own", "rds"], default="ideal",
                    help="mean-speed source for the absorber (sensitivity)")
    ap.add_argument("--cutin-rate", type=float, default=None, help="cut-ins per hour at the safe gap (sensitivity)")
    ap.add_argument("--cutin-ell", type=float, default=None, help="m of excess gap per e-fold in cut-in risk")
    ap.add_argument("--configs", default="idm,absorber,switched", help="comma-separated lead-truck configurations")
    ap.add_argument("--ev", action="store_true", help="also summarize electric-drivetrain wheel energy (suffix _ev)")
    ap.add_argument("--date", default=None, help="day of leaders and speed field (default: config.WAVEX.date)")
    ap.add_argument("--dt", type=float, default=DT, help=f"simulation time step, s (default {DT})")
    ap.add_argument("--tag", default="", help="extra output suffix, so a check run never overwrites a base table")
    args = ap.parse_args()
    dt_base, DT = DT, args.dt            # one_run reads the module-level DT
    truck_e, car_e = (TRUCK_ENERGY_AFFINE, CAR_ENERGY_AFFINE) if args.fuel == "affine" else (TRUCK_ENERGY, CAR_ENERGY)
    suffix = "_affine" if args.fuel == "affine" else ""
    if args.vbar != "ideal":
        suffix += f"_vbar-{args.vbar}"
    if args.cutin_rate is not None:
        suffix += f"_rate{args.cutin_rate:g}"
    if args.cutin_ell is not None:
        suffix += f"_ell{args.cutin_ell:g}"
    if args.ev:
        suffix += "_ev"
    suffix += config.day_suffix(args.date)
    if DT != dt_base:
        suffix += f"_dt{DT:g}"
    suffix += f"_{args.tag}" if args.tag else ""
    config.TABLES.mkdir(parents=True, exist_ok=True)

    amp, omega = design_wave()
    pl, ab = config.PLATOON, config.ABSORBER
    all_cfgs = {"idm": None, "absorber": absorber_params(amp, omega, False),
                "switched": absorber_params(amp, omega, True)}
    wanted = args.configs.split(",")
    if "idm" not in wanted or any(c not in all_cfgs for c in wanted):
        raise SystemExit(f"--configs must include idm and use only {list(all_cfgs)}")
    cfgs = {k: v for k, v in all_cfgs.items() if k in wanted}
    rate_safe = args.cutin_rate / 3600.0 if args.cutin_rate is not None else ab.cutin_rate_safe
    ell = args.cutin_ell if args.cutin_ell is not None else ab.cutin_ell
    follower = FollowerParams(h=pl.h, k_s=pl.k_s, k_v=pl.k_v, k_a=pl.k_a)
    rules = CouplingRules(v_off=pl.v_off, v_on=pl.v_on, t_form=pl.t_form, h_aero=pl.h_aero)
    lead_cut = CutinParams(rate_safe=rate_safe, ell=ell, t_ref=ab.t_min, s_ref=config.TRUCK.s0)
    inter_cut = InterCutinParams(rate_safe=rate_safe, ell=ell, t_ref=ab.t_min, s_ref=config.TRUCK.s0,
                                 stay_mean_s=pl.cutter_stay_mean_s, exit_ell=pl.cutter_exit_ell)
    date = args.date or config.WAVEX.date
    vbar_fn = make_vbar(args.vbar, build_field(date), ab.vbar_window_s)     # the same day as the leaders
    beta = calibrate_beta()
    print(f"beta = {beta:.3f}; {N_CARS} cars behind the platoon; switch at {ab.v_switch_mph} mph; "
          f"fuel model: {args.fuel}; "
          f"mean speed: {args.vbar}; cut-ins {rate_safe * 3600:g}/h at the safe gap, ell {ell:g} m; "
          f"configurations: {', '.join(cfgs)}; day {date}; dt {DT:g} s")

    leaders = pd.read_parquet(config.leaders_path(date))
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
    summary = summarize(runs, tuple(EV_COLS) if args.ev else ())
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