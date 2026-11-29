"""Block D experiment: one lead truck behind the WaveX virtual leaders.

Run from the repo root (needs s0c_wavex.py outputs):
    python3 scripts/s7_absorber.py                 # deterministic, no cut-ins (about 3 min)
    python3 scripts/s7_absorber.py --cutins        # cut-ins on, SIM.n_seeds seeds per leader (about 30 min at 10 seeds)
    python3 scripts/s7_absorber.py --cutins --seeds 3 --n-leaders 50    # quick look
    python3 scripts/s7_absorber.py --vbar leader   # mean speed from the leader's own history instead
    python3 scripts/s7_absorber.py --integral      # PI gap loop (k_i > 0); outputs get the suffix _pi

Configurations: the human-driven IDM truck, then the absorber at each rho in ABSORBER.rho_levels.
Design inputs come from the 21-day median wave (s0c sweep): A = sqrt(2) * median std, omega = 2 pi / median period.
Each rho gets k_g = k_g_over_omega * omega and the swing budget that keeps the D4 safety margin above zero.
The mean-speed estimate v_bar is, by default, the trailing mean of the measured field at the truck's position,
what a roadside detector there would report (the VSL system's own input).

Metrics: whole-crossing (after a 1-minute warm-up) and congested-only (traffic ahead below 50 mph),
the second free of the truck's 65 mph cap.

Outputs (suffix _cutins when --cutins):
    results/tables/s7_absorber_runs.csv        one row per leader x configuration x seed
    results/tables/s7_absorber_summary.csv     means per configuration, with the D-section predictions
    results/figures/s7_absorber_example.png    one leader: speeds and gaps (deterministic run only)
    data/processed/s7_truck_trajectories.parquet   truck t, x, v per leader and configuration (deterministic run only; Block E input)
"""
from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from platoonwave import config
from platoonwave.wavex import build_field, mean_speed_lookup
from platoonwave.controller import (
    AbsorberParams, CutinParams, expected_cutins_per_period, gap_swing, pi_gains, safe_swing,
    simulate_absorber, transfer,
)

DT = 0.2            # s; waves are minutes long, so 0.2 s is ample (tests use 0.1-0.2)
REC = 5             # record every 5 steps = 1 s
WARMUP_S = 60.0     # ignore the first minute of each crossing when computing metrics
CONGESTED_MPH = 50.0   # congested-only metrics use samples where the traffic ahead is below this speed.
                       # Well below the truck's 65 mph cap, so the cap cannot affect them.
MIN_CONGESTED_S = 60.0  # a crossing needs at least this much congested time to get congested metrics
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"


def design_wave() -> tuple[float, float]:
    """Median wave of the 21 mid-week days: (sine amplitude A in m/s, omega in rad/s)."""
    sw = pd.read_csv(config.TABLES / "s0c_wavex_sweep.csv")
    wk = sw[sw["dow"].isin(["Tue", "Wed", "Thu"]) & ~sw["holiday"]]
    return float(np.sqrt(2) * wk["amplitude_ms"].median()), float(2 * np.pi / wk["period_s"].median())


def configurations(amp: float, omega: float, integral: bool) -> dict[str, AbsorberParams | None]:
    ab = config.ABSORBER
    out: dict[str, AbsorberParams | None] = {"idm": None}
    if integral:
        k_g, k_i = pi_gains(ab.omega_n_over_omega * omega, ab.zeta)
    else:
        k_g, k_i = ab.k_g_over_omega * omega, 0.0
    for rho in ab.rho_levels:
        out[f"rho={rho:.2f}"] = AbsorberParams(
            rho=rho, k_g=k_g, k_i=k_i, t_min=ab.t_min, tau_v=ab.tau_v,
            swing_budget=float(safe_swing(amp, omega, rho, k_g, ab.t_min, k_i)),
            vbar_window_s=ab.vbar_window_s, vbar_round_mph=ab.vbar_round_mph,
        )
    return out


def metrics(r, absorber: AbsorberParams | None) -> dict:
    keep = r.t >= r.t[0] + WARMUP_S
    v, vl, gap, a = r.v[keep], r.v_lead[keep], r.gap[keep], r.a[keep]
    hours = (r.t[-1] - r.t[0]) / 3600
    margin = gap - config.TRUCK.s0 - config.ABSORBER.t_min * v
    cong = vl < CONGESTED_MPH * config.MPH_TO_MS
    enough = cong.sum() * (r.t[1] - r.t[0]) >= MIN_CONGESTED_S
    a_lead = np.gradient(vl, r.t[keep])
    return {
        "duration_s": r.t[-1] - r.t[0],
        "speed_std_ratio": np.std(v) / np.std(vl),          # residual wave, crude: truck vs traffic
        "accel_rms": float(np.sqrt(np.mean(a**2))),          # smoothness; energy proxy
        "accel_rms_lead": float(np.sqrt(np.mean(a_lead**2))),
        "congested_s": float(cong.sum() * (r.t[1] - r.t[0])),
        "cong_speed_std_ratio": np.std(v[cong]) / np.std(vl[cong]) if enough else np.nan,
        "cong_accel_rms": float(np.sqrt(np.mean(a[cong] ** 2))) if enough else np.nan,
        "cong_accel_rms_lead": float(np.sqrt(np.mean(a_lead[cong] ** 2))) if enough else np.nan,
        "gap_min": gap.min(), "gap_max": gap.max(), "gap_swing": (gap.max() - gap.min()) / 2,
        "margin_min": margin.min(),
        "fallback_share": float(np.mean(r.fallback[keep])) if absorber else np.nan,
        "n_cutins": len(r.cutin_times),
        "cutins_per_hour": len(r.cutin_times) / hours,
    }


def example_figure(leader: pd.DataFrame, cfgs: dict, rho_show: str, vbar_fn, tag: str = "") -> None:
    lt, lx = leader["t"].to_numpy(), leader["x"].to_numpy()
    r_idm = simulate_absorber(lt, lx, config.TRUCK, None, dt=DT, record_every=REC)
    r_abs = simulate_absorber(lt, lx, config.TRUCK, cfgs[rho_show], dt=DT, record_every=REC, vbar_fn=vbar_fn)
    t0 = lt[0]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    ax1.plot((r_idm.t - t0) / 60, r_idm.v_lead / config.MPH_TO_MS, color=GRAY, lw=1.2, label="traffic ahead (virtual leader)")
    ax1.plot((r_idm.t - t0) / 60, r_idm.v / config.MPH_TO_MS, color=BLUE, lw=1.6, label="human-driven truck (IDM)")
    ax1.plot((r_abs.t - t0) / 60, r_abs.v / config.MPH_TO_MS, color=ORANGE, lw=1.8, label=f"absorbing truck ({rho_show.replace('rho', 'ρ')})")
    ax1.set_ylabel("speed (mph)")
    ax1.legend(loc="lower right", frameon=False, fontsize=8)
    ax2.plot((r_idm.t - t0) / 60, r_idm.gap, color=BLUE, lw=1.6)
    ax2.plot((r_abs.t - t0) / 60, r_abs.gap, color=ORANGE, lw=1.8)
    ax2.set_ylabel("gap ahead (m)")
    ax2.set_xlabel("time since entering the segment (min)")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.9")
    fig.tight_layout()
    fig.savefig(config.FIGURES / f"s7_absorber_example{tag}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Block D: lead truck behind the WaveX virtual leaders")
    ap.add_argument("--cutins", action="store_true", help="random cut-ins on, several seeds per leader")
    ap.add_argument("--seeds", type=int, default=config.SIM.n_seeds)
    ap.add_argument("--n-leaders", type=int, default=None, help="use only the first N leaders")
    ap.add_argument("--integral", action="store_true", help="add integral action to the gap loop (PI)")
    ap.add_argument("--vbar", choices=["field", "leader"], default="field",
                    help="mean-speed source: field = detector-style trailing mean at the truck's position "
                         "(default); leader = trailing mean of the leader's own speed")
    args = ap.parse_args()
    for d in (config.TABLES, config.FIGURES, config.DATA_PROCESSED):
        d.mkdir(parents=True, exist_ok=True)

    amp, omega = design_wave()
    cfgs = configurations(amp, omega, args.integral)
    print(f"design wave: A = {amp:.2f} m/s, period = {2 * np.pi / omega / 60:.1f} min")
    for name, p in cfgs.items():
        if p is not None:
            print(f"  {name}: k_g = {p.k_g:.4f} 1/s, k_i = {p.k_i:.2e} 1/s^2, swing budget = {p.swing_budget:.0f} m")

    leaders = pd.read_parquet(config.DATA_PROCESSED / "virtual_leaders.parquet")
    ids = sorted(leaders["leader_id"].unique())[: args.n_leaders]
    ab = config.ABSORBER
    cut = CutinParams(rate_safe=ab.cutin_rate_safe, ell=ab.cutin_ell, t_ref=ab.t_min, s_ref=config.TRUCK.s0) if args.cutins else None
    seeds = range(args.seeds) if args.cutins else [0]

    vbar_fn = mean_speed_lookup(build_field(config.WAVEX.date), ab.vbar_window_s) if args.vbar == "field" else None
    print(f"mean-speed source: {args.vbar}")

    rows, trajs = [], []
    t_start = time.time()
    for n, lid in enumerate(ids):
        L = leaders[leaders["leader_id"] == lid]
        lt, lx = L["t"].to_numpy(), L["x"].to_numpy()
        for name, p in cfgs.items():
            for s in seeds:
                rng = np.random.default_rng([config.SIM.base_seed, int(lid), s]) if args.cutins else None
                r = simulate_absorber(lt, lx, config.TRUCK, p, cut, rng=rng, dt=DT, record_every=REC, vbar_fn=vbar_fn)
                rows.append({"leader_id": lid, "config": name, "seed": s, **metrics(r, p)})
                if not args.cutins:
                    trajs.append(pd.DataFrame({"leader_id": lid, "config": name, "t": r.t, "x": r.x, "v": r.v}))
        if n == 0:
            per = time.time() - t_start
            print(f"first leader took {per:.1f} s; estimated total {per * len(ids) / 60:.1f} min")

    suffix = ("_pi" if args.integral else "") + ("_cutins" if args.cutins else "")
    runs = pd.DataFrame(rows)
    runs.to_csv(config.TABLES / f"s7_absorber_runs{suffix}.csv", index=False)

    summary = runs.groupby("config", sort=False).agg(
        speed_std_ratio=("speed_std_ratio", "mean"), accel_rms=("accel_rms", "mean"),
        cong_speed_std_ratio=("cong_speed_std_ratio", "mean"), cong_accel_rms=("cong_accel_rms", "mean"),
        n_congested=("cong_speed_std_ratio", "count"),
        gap_swing=("gap_swing", "mean"), margin_min=("margin_min", "min"),
        fallback_share=("fallback_share", "mean"), cutins_per_hour=("cutins_per_hour", "mean"),
        n_runs=("leader_id", "size"),
    )
    # D-section predictions for the design wave
    for name, p in cfgs.items():
        if p is None:
            continue
        summary.loc[name, "pred_residual"] = abs(transfer(omega, p.rho, p.k_g, p.k_i))
        summary.loc[name, "pred_gap_swing"] = float(gap_swing(amp, omega, p.rho, p.k_g, p.k_i))
        if args.cutins:
            n_per = float(expected_cutins_per_period(omega, p.swing_budget, ab.cutin_rate_safe, ab.cutin_ell))
            summary.loc[name, "pred_cutins_per_hour"] = n_per * 3600 * omega / (2 * np.pi)
    summary.to_csv(config.TABLES / f"s7_absorber_summary{suffix}.csv")
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 3):
        print(summary)

    if not args.cutins:
        tag = "_pi" if args.integral else ""
        pd.concat(trajs, ignore_index=True).to_parquet(config.DATA_PROCESSED / f"s7_truck_trajectories{tag}.parquet", index=False)
        # example: the leader whose traffic speed varies most, so the absorption is visible
        spread = leaders.groupby("leader_id")["v"].std()
        example_figure(leaders[leaders["leader_id"] == spread.idxmax()], cfgs, "rho=0.80", vbar_fn, tag)
        print("wrote runs, summary, trajectories and example figure")
    else:
        print("wrote runs and summary")


if __name__ == "__main__":
    main()