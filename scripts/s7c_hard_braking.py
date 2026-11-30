"""Hard-braking events of the lead truck: human-driven IDM truck vs the absorber (insurance aside).

Run from the repo root (needs s0c_wavex.py outputs):
    python3 scripts/s7c_hard_braking.py                  # cut-ins on, 5 seeds per leader (about 2 min)
    python3 scripts/s7c_hard_braking.py --seeds 20       # tighter intervals

A hard-braking event is one episode in which the truck's deceleration exceeds a threshold; an episode
that stays beyond the threshold for several steps counts once. Telematics vendors use different
thresholds, so the script reports several (2, 3 and 4 m/s^2, roughly 0.2, 0.3 and 0.4 g).
Rates are per 100 miles driven. Both trucks see the same leaders and random streams (paired).

Outputs
    results/tables/s7c_hard_braking_runs.csv      one row per leader x configuration x seed
    results/tables/s7c_hard_braking_summary.csv   rate per 100 miles and paired change, per threshold
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from platoonwave import config
from platoonwave.controller import AbsorberParams, CutinParams, pi_gains, safe_swing, simulate_absorber
from platoonwave.wavex import build_field, mean_speed_lookup

DT = 0.2
THRESHOLDS = (2.0, 3.0, 4.0)       # m/s^2
MILE = 1609.344


def count_events(a: np.ndarray, threshold: float) -> int:
    """Number of separate episodes with a < -threshold (onsets of runs below the threshold)."""
    below = a < -threshold
    return int(np.sum(below[1:] & ~below[:-1]) + below[0])


def design_absorber() -> AbsorberParams:
    sw = pd.read_csv(config.TABLES / "s0c_wavex_sweep.csv")
    wk = sw[sw["dow"].isin(["Tue", "Wed", "Thu"]) & ~sw["holiday"]]
    amp, omega = float(np.sqrt(2) * wk["amplitude_ms"].median()), float(2 * np.pi / wk["period_s"].median())
    ab = config.ABSORBER
    k_g, k_i = pi_gains(ab.omega_n_over_omega * omega, ab.zeta)
    return AbsorberParams(rho=ab.rho_design, k_g=k_g, k_i=k_i, t_min=ab.t_min, tau_v=ab.tau_v,
                          swing_budget=float(safe_swing(amp, omega, ab.rho_design, k_g, ab.t_min, k_i)),
                          vbar_window_s=ab.vbar_window_s)


def main() -> None:
    ap = argparse.ArgumentParser(description="Hard-braking events: IDM truck vs absorber")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-leaders", type=int, default=None)
    args = ap.parse_args()
    print("Process initiated...")

    ab = config.ABSORBER
    cfgs = {"idm": None, "absorber": design_absorber()}
    cut = CutinParams(rate_safe=ab.cutin_rate_safe, ell=ab.cutin_ell, t_ref=ab.t_min, s_ref=config.TRUCK.s0)
    vbar_fn = mean_speed_lookup(build_field(config.WAVEX.date), ab.vbar_window_s)
    leaders = pd.read_parquet(config.DATA_PROCESSED / "virtual_leaders.parquet")
    ids = sorted(leaders["leader_id"].unique())[: args.n_leaders]

    rows = []
    for lid in ids:
        L = leaders[leaders["leader_id"] == lid]
        lt, lx = L["t"].to_numpy(), L["x"].to_numpy()
        for s in range(args.seeds):
            for name, p in cfgs.items():
                rng = np.random.default_rng([config.SIM.base_seed, int(lid), s])
                r = simulate_absorber(lt, lx, config.TRUCK, p, cut, rng=rng, dt=DT, record_every=1, vbar_fn=vbar_fn)
                row = {"leader_id": lid, "seed": s, "config": name, "miles": float(np.sum(r.v) * DT / MILE)}
                for th in THRESHOLDS:
                    row[f"events_{th:g}"] = count_events(r.a, th)
                rows.append(row)

    runs = pd.DataFrame(rows)
    runs.to_csv(config.TABLES / "s7c_hard_braking_runs.csv", index=False)

    # per leader: events and miles summed over seeds, then rate per 100 miles; paired change across leaders
    per = runs.groupby(["leader_id", "config"]).sum(numeric_only=True).drop(columns="seed")
    out = []
    for th in THRESHOLDS:
        col = f"events_{th:g}"
        tot = per.groupby("config")[[col, "miles"]].sum()
        rate = 100 * tot[col] / tot["miles"]
        w = per[[col, "miles"]].unstack("config")
        d = 100 * (w[(col, "absorber")] / w[("miles", "absorber")] - w[(col, "idm")] / w[("miles", "idm")])
        out.append({"threshold_ms2": th, "rate_idm_per100mi": rate["idm"], "rate_absorber_per100mi": rate["absorber"],
                    "change_pct": 100 * (rate["absorber"] / rate["idm"] - 1) if rate["idm"] > 0 else np.nan,
                    "paired_diff_per100mi": d.mean(), "paired_diff_ci": 1.96 * d.std() / np.sqrt(len(d))})
    summary = pd.DataFrame(out)
    summary.to_csv(config.TABLES / "s7c_hard_braking_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 3):
        print(summary)


if __name__ == "__main__":
    main()