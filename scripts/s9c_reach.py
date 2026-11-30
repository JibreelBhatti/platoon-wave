"""Experiment A (public benefit): how far back behind the platoon does the absorber's fuel saving reach?

Run from the repo root (needs s0c_wavex.py outputs):
    python3 scripts/s9c_reach.py                          # deterministic drivers: upper bound on reach
    python3 scripts/s9c_reach.py --noise 0.2              # noisy drivers regenerate waves: lower bound
    python3 scripts/s9c_reach.py --n-leaders 20           # quick look
    python3 scripts/s9c_reach.py --truck-share 0 --n-behind 10   # check against Figure 3's public bar

Same chain as s9_energy.py (lead truck with cut-ins, follower truck with coupling), but behind the
platoon drives a long string of N_BEHIND human-driven vehicles, a random mix of cars and trucks in the
I-24 truck share. Composition and driver noise use their own random streams, so the human-led and
absorber-led runs of one leader and seed see the same vehicles and the same noise (paired comparison).

After its crossing the virtual leader speeds up gently to V_CLEAR, above the critical speed of both
vehicle types, and the run continues until every wave has passed the last vehicle and the whole queue
is driving steadily again. (Extending it at a crawl instead would let the long, string-unstable queue
manufacture new waves out of tiny differences, which is not the absorber's doing.) Each vehicle's fuel
is then counted over the whole run, so the saving it gets from the waves of this crossing is counted
wherever and whenever it reaches it. Behind
the absorber the queue ends the run slightly further back (the absorber keeps a larger gap), so the
absorber-led vehicle is charged steady-speed fuel for the distance it has not yet covered. The total
is expressed per mile of the leader's crossing, the platoon-mile.

Outputs (suffixes: _proportional, _noise<sigma>, _trucks<share>, _n<N>, _nocut, matching the flags)
    results/tables/s9c_reach_runs.csv         one row per leader x seed x config x position
    results/tables/s9c_reach_position.csv     paired saving by position, cars and trucks separately
    results/tables/s9c_reach_cumulative.csv   kg CO2 saved per platoon-mile by the first N vehicles
    results/figures/s9c_reach.png
"""
from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from platoonwave import config
from platoonwave.controller import AbsorberParams, CutinParams, pi_gains, safe_swing, simulate_absorber
from platoonwave.energy import (
    CAR_ENERGY, CAR_ENERGY_AFFINE, MILE, TRUCK_ENERGY, TRUCK_ENERGY_AFFINE, VehicleEnergy, steady_gal_per_mile,
    trip_energy,
)
from platoonwave.microsim import simulate_string
from platoonwave.platoon import CouplingRules, FollowerParams, InterCutinParams, simulate_platoon
from platoonwave.wavex import build_field, mean_speed_lookup

DT = 0.2
MPH = config.MPH_TO_MS
N_BEHIND = 200                  # [DECIDE] vehicles behind the platoon
DEPTHS = (10, 25, 50, 100, 200)
NOISE_TAU = 2.0                 # [ASSUMED] s, correlation time of driver acceleration noise
V_CLEAR = 25.0                  # m/s, leader's speed after its crossing (above both critical speeds)
A_CLEAR = 0.3                   # m/s^2, gentle acceleration to V_CLEAR
BIN = 10                        # positions per bin in the per-position figure
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#6b6b6b"
INK, INK_2 = "#222222", "#6b6b6b"


# ---------------------------------------------------------------------------
# 1. Set-up (same absorber and wave as s9_energy.py)
# ---------------------------------------------------------------------------
def absorber_params(amp: float, omega: float) -> AbsorberParams:
    ab = config.ABSORBER
    k_g, k_i = pi_gains(ab.omega_n_over_omega * omega, ab.zeta) if ab.integral else (ab.k_g_over_omega * omega, 0.0)
    return AbsorberParams(rho=ab.rho_design, k_g=k_g, k_i=k_i, t_min=ab.t_min, tau_v=ab.tau_v,
                          swing_budget=float(safe_swing(amp, omega, ab.rho_design, k_g, ab.t_min, k_i)),
                          vbar_window_s=ab.vbar_window_s)


def design_wave() -> tuple[float, float]:
    sw = pd.read_csv(config.TABLES / "s0c_wavex_sweep.csv")
    wk = sw[sw["dow"].isin(["Tue", "Wed", "Thu"]) & ~sw["holiday"]]
    return float(np.sqrt(2) * wk["amplitude_ms"].median()), float(2 * np.pi / wk["period_s"].median())


def composition(n: int, truck_share: float, rng: np.random.Generator) -> list:
    """Random sequence of CAR and TRUCK parameter sets behind the platoon."""
    return [config.TRUCK if r < truck_share else config.CAR for r in rng.random(n)]


def extend_leader(lt: np.ndarray, lx: np.ndarray, n_behind: int) -> tuple[np.ndarray, np.ndarray]:
    """Continue the virtual leader after its crossing: accelerate at A_CLEAR to V_CLEAR, then cruise.

    The extension lasts long enough for the speed-up to travel back through the whole queue
    (about 3 s per vehicle) and for the queue to settle.
    """
    v_last = (lx[-1] - lx[-2]) / (lt[-1] - lt[-2])
    t_ramp = abs(V_CLEAR - v_last) / A_CLEAR
    t_pad = t_ramp + 3.0 * n_behind + 600.0
    tau = np.arange(1.0, t_pad + 1.0, 1.0)
    v = np.where(tau < t_ramp, v_last + np.sign(V_CLEAR - v_last) * A_CLEAR * tau, V_CLEAR)
    x = lx[-1] + np.cumsum(np.r_[0.5 * (v_last + v[0]), 0.5 * (v[1:] + v[:-1])])
    return np.r_[lt, lt[-1] + tau], np.r_[lx, x]


def vbar_with_extension(vbar_fn, et: np.ndarray, ex: np.ndarray, t_data_end: float, window_s: float):
    """The absorber's mean-speed estimate, which after the data ends blends into the leader's own trailing mean.

    Inside the data window this is the detector-style estimate from the WaveX field. Beyond it the field
    has nothing to say, so over one window length the estimate moves to the trailing mean of the
    (extended) leader's speed, which is what a detector would read once traffic clears.
    """
    grid = np.arange(et[0], et[-1] + 1e-9, 1.0)
    v = np.gradient(np.interp(grid, et, ex), 1.0)
    c = np.r_[0.0, np.cumsum(v)]
    k = np.arange(1, len(v) + 1)
    n = int(window_s)
    trailing = (c[k] - c[np.maximum(k - n, 0)]) / np.minimum(k, n)

    def vbar(t: float, x: float) -> float:
        if t <= t_data_end:
            return vbar_fn(t, x)
        w = min((t - t_data_end) / window_s, 1.0)
        return (1.0 - w) * vbar_fn(t_data_end, x) + w * float(np.interp(t, grid, trailing))

    return vbar


# ---------------------------------------------------------------------------
# 2. One run: lead truck, follower, long string; fuel per vehicle over [x0, x1]
# ---------------------------------------------------------------------------
def one_run(lt, lx, x0, x1, lead_cfg, follower, rules, lead_cut, inter_cut, rng, noise_rng, vbar_fn,
            params, sigma, truck_e: VehicleEnergy, car_e: VehicleEnergy) -> list[dict]:
    """Fuel of every vehicle behind the platoon over the whole run, plus diagnostics."""
    lead = simulate_absorber(lt, lx, config.TRUCK, lead_cfg, lead_cut, rng=rng, dt=DT, record_every=1, vbar_fn=vbar_fn)
    p = simulate_platoon(lead.t, lead.x, lead.v, lead.a, config.TRUCK, follower, rules, inter_cut, rng=rng, dt=DT)
    s = simulate_string(p.t, p.x, params, lead_length=config.TRUCK.length, dt=DT,
                        accel_noise=sigma, noise_tau=NOISE_TAU, rng=noise_rng)
    rows = []
    for j, prm in enumerate(params, start=1):
        is_truck = prm is config.TRUCK
        veh = truck_e if is_truck else car_e
        xj, vj, aj = s.x[:, j], s.v[:, j], s.a[:, j]
        e = trip_energy(vj, aj, DT, veh)
        inside = (xj >= x0) & (xj < x1)
        length_ahead = config.TRUCK.length if j == 1 else params[j - 2].length
        rows.append({"pos": j, "is_truck": is_truck, "gallons": e["gallons"], "co2_kg": e["co2_kg"],
                     "miles": e["miles"], "x_end": float(xj[-1]), "v_end": float(vj[-1]),
                     "a_end": float(np.abs(aj[-50:]).max()),
                     "ss_gal_per_mi": steady_gal_per_mile(veh, max(float(vj[-1]), 0.5)),
                     "kg_per_gal": veh.kg_co2_per_gal,
                     "v_std": float(vj[inside].std()) if inside.any() else np.nan,
                     "min_gap_m": float(np.min(s.x[:, j - 1] - xj - length_ahead))})
    return rows


# ---------------------------------------------------------------------------
# 3. Summaries: paired by leader, seed and position (same vehicle, same noise)
# ---------------------------------------------------------------------------
def paired(runs: pd.DataFrame, seg_miles: dict[int, float]) -> pd.DataFrame:
    """One row per leader x seed x position: the absorber's saving for that vehicle.

    The absorber-led vehicle ends the run d_x metres further back; it is charged steady-speed fuel for
    that distance, so both are compared over the same distance. pct is the saving as a share of the
    fuel the vehicle would use over one platoon-mile at its own average rate.
    """
    key = ["leader_id", "seed", "pos"]
    w = runs.pivot_table(index=key, columns="config",
                         values=["gallons", "miles", "x_end", "ss_gal_per_mi", "v_std", "kg_per_gal"])
    out = pd.DataFrame(index=w.index)
    out["is_truck"] = runs[runs.config == "idm"].set_index(key)["is_truck"]
    d_x_mi = (w[("x_end", "idm")] - w[("x_end", "absorber")]) / MILE
    gal_abs = w[("gallons", "absorber")] + d_x_mi * w[("ss_gal_per_mi", "absorber")]
    out["d_x_m"] = d_x_mi * MILE
    out["d_gal"] = w[("gallons", "idm")] - gal_abs
    out["d_kg"] = out["d_gal"] * w[("kg_per_gal", "idm")]
    seg = out.index.get_level_values("leader_id").map(seg_miles).to_numpy()
    rate = w[("gallons", "idm")] / w[("miles", "idm")]
    out["d_pct"] = 100 * out["d_gal"] / (rate * seg)
    out["v_std_idm"] = w[("v_std", "idm")]
    out["v_std_abs"] = w[("v_std", "absorber")]
    return out.reset_index()


def ci95(x: pd.Series) -> float:
    return float(1.96 * x.std() / np.sqrt(x.count())) if x.count() > 1 else np.nan


def by_position(pr: pd.DataFrame, v_std_lead: dict[int, float]) -> pd.DataFrame:
    """Per bin of BIN positions and vehicle type: mean % saving and wave amplitude, 95% across leaders."""
    pr = pr.assign(bin=(pr["pos"] - 1) // BIN * BIN + BIN // 2,
                   amp_idm=pr["v_std_idm"] / pr["leader_id"].map(v_std_lead),
                   amp_abs=pr["v_std_abs"] / pr["leader_id"].map(v_std_lead))
    per = pr.groupby(["leader_id", "bin", "is_truck"])[["d_pct", "amp_idm", "amp_abs"]].mean().reset_index()
    g = per.groupby(["bin", "is_truck"])
    out = g[["d_pct", "amp_idm", "amp_abs"]].mean()
    out["d_pct_ci"] = g["d_pct"].apply(ci95)
    out["n_leaders"] = g["d_pct"].count()
    return out.reset_index()


def cumulative(pr: pd.DataFrame, seg_miles: dict[int, float]) -> pd.DataFrame:
    """kg CO2 saved per platoon-mile by the first N vehicles behind the platoon, 95% across leaders."""
    rows = []
    for n in DEPTHS:
        sub = pr[pr["pos"] <= n]
        per_seed = sub.groupby(["leader_id", "seed"])["d_kg"].sum().reset_index()
        per_seed["kg_per_mi"] = per_seed["d_kg"] / per_seed["leader_id"].map(seg_miles)
        per_leader = per_seed.groupby("leader_id")["kg_per_mi"].mean()
        rows.append({"depth": n, "kg_per_platoon_mi": per_leader.mean(), "ci": ci95(per_leader),
                     "per_vehicle": per_leader.mean() / n})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Figure
# ---------------------------------------------------------------------------
def figure(pos: pd.DataFrame, cum: pd.DataFrame, title_note: str, path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))

    ax = axes[0]                                         # (a) saving per vehicle by position
    for is_truck, col, lab in ((False, ORANGE, "cars"), (True, GRAY, "trucks of other fleets")):
        d = pos[pos["is_truck"] == is_truck]
        ax.fill_between(d["bin"], d["d_pct"] - d["d_pct_ci"], d["d_pct"] + d["d_pct_ci"], color=col, alpha=0.18, lw=0)
        ax.plot(d["bin"], d["d_pct"], color=col, lw=2, label=lab)
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xlabel("position behind the platoon", color=INK)
    ax.set_ylabel("fuel saved by each vehicle (%)", color=INK)
    ax.set_title("(a) Saving per vehicle", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]                                         # (b) cumulative saving
    ax.fill_between(cum["depth"], cum["kg_per_platoon_mi"] - cum["ci"], cum["kg_per_platoon_mi"] + cum["ci"],
                    color=ORANGE, alpha=0.18, lw=0)
    ax.plot(cum["depth"], cum["kg_per_platoon_mi"], color=ORANGE, lw=2, marker="o", ms=5)
    for _, r in cum.iterrows():
        ax.annotate(f"{r.kg_per_platoon_mi:.2f}", (r.depth, r.kg_per_platoon_mi), textcoords="offset points",
                    xytext=(-6, 6), ha="right", fontsize=8, color=INK,
                    bbox={"fc": "white", "ec": "none", "pad": 0.5})
    ax.set_xlabel("vehicles counted behind the platoon, N", color=INK)
    ax.set_ylabel("kg CO$_2$ saved per platoon-mile", color=INK)
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_ylim(bottom=min(0.0, 1.1 * float((cum["kg_per_platoon_mi"] - cum["ci"]).min())))   # show losses too
    ax.set_title("(b) Public saving, first N vehicles", fontsize=10, color=INK, loc="left")

    ax = axes[2]                                         # (c) wave amplitude along the string
    both = pos.groupby("bin")[["amp_idm", "amp_abs"]].mean().reset_index()
    ax.plot(both["bin"], both["amp_idm"], color=GRAY, lw=2, label="behind human-driven lead truck")
    ax.plot(both["bin"], both["amp_abs"], color=BLUE, lw=2, label="behind absorbing lead truck")
    ax.axhline(1.0, color=INK_2, lw=0.8, ls="--")
    ax.set_xlabel("position behind the platoon", color=INK)
    ax.set_ylabel("wave size, relative to the observed leader", color=INK)
    ax.set_title("(c) Wave size along the queue", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)

    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK_2, labelsize=8.5)
        ax.grid(color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle(f"How far back the absorber's fuel saving reaches ({title_note})", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Reach of the absorber's public fuel saving (Experiment A)")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--n-leaders", type=int, default=None)
    ap.add_argument("--n-behind", type=int, default=N_BEHIND)
    ap.add_argument("--noise", type=float, default=0.0, help="driver acceleration noise, m/s^2 (0 = deterministic)")
    ap.add_argument("--truck-share", type=float, default=config.TRUCK_SHARE)
    ap.add_argument("--fuel", choices=["proportional", "affine"], default="affine")
    ap.add_argument("--no-cutins", action="store_true",
                    help="switch off cut-ins ahead of both trucks (bounds how much they cost the queue behind)")
    args = ap.parse_args()
    truck_e, car_e = (TRUCK_ENERGY_AFFINE, CAR_ENERGY_AFFINE) if args.fuel == "affine" else (TRUCK_ENERGY, CAR_ENERGY)

    sfx = "" if args.fuel == "affine" else "_proportional"
    sfx += f"_noise{args.noise:g}" if args.noise > 0 else ""
    sfx += "" if abs(args.truck_share - config.TRUCK_SHARE) < 1e-9 else f"_trucks{args.truck_share:g}"
    sfx += "" if args.n_behind == N_BEHIND else f"_n{args.n_behind}"
    sfx += "_nocut" if args.no_cutins else ""
    global DEPTHS
    DEPTHS = tuple(d for d in DEPTHS if d < args.n_behind) + (args.n_behind,)

    amp, omega = design_wave()
    pl, ab = config.PLATOON, config.ABSORBER
    cfgs = {"idm": None, "absorber": absorber_params(amp, omega)}
    follower = FollowerParams(h=pl.h, k_s=pl.k_s, k_v=pl.k_v, k_a=pl.k_a)
    rules = CouplingRules(v_off=pl.v_off, v_on=pl.v_on, t_form=pl.t_form, h_aero=pl.h_aero)
    rate = 0.0 if args.no_cutins else ab.cutin_rate_safe
    lead_cut = CutinParams(rate_safe=rate, ell=ab.cutin_ell, t_ref=ab.t_min, s_ref=config.TRUCK.s0)
    inter_cut = InterCutinParams(rate_safe=rate, ell=ab.cutin_ell, t_ref=ab.t_min, s_ref=config.TRUCK.s0,
                                 stay_mean_s=pl.cutter_stay_mean_s, exit_ell=pl.cutter_exit_ell)
    vbar_fn = mean_speed_lookup(build_field(config.WAVEX.date), ab.vbar_window_s)
    print(f"{args.n_behind} vehicles behind, truck share {args.truck_share:.2f}, noise {args.noise:g} m/s^2, "
          f"fuel model {args.fuel}, cut-ins {'off' if args.no_cutins else 'on'}")

    leaders = pd.read_parquet(config.DATA_PROCESSED / "virtual_leaders.parquet")
    ids = sorted(leaders["leader_id"].unique())[: args.n_leaders]
    rows, t0 = [], time.time()
    seg_miles: dict[int, float] = {}     # leader -> miles of its crossing (the platoon-mile denominator)
    v_std_lead: dict[int, float] = {}    # leader -> std of its observed speed
    for n, lid in enumerate(ids):
        L = leaders[leaders["leader_id"] == lid]
        lt, lx = L["t"].to_numpy(), L["x"].to_numpy()
        x0, x1 = float(lx[0]), float(lx[-1])
        seg_miles[lid] = (x1 - x0) / MILE
        v_std_lead[lid] = float(np.std(np.gradient(lx, lt)))
        for s in range(args.seeds):
            params = composition(args.n_behind, args.truck_share,
                                 np.random.default_rng([config.SIM.base_seed, int(lid), s, 7]))
            et, ex = extend_leader(lt, lx, args.n_behind)
            vbar_ext = vbar_with_extension(vbar_fn, et, ex, float(lt[-1]), ab.vbar_window_s)
            for name, cfg in cfgs.items():
                rng = np.random.default_rng([config.SIM.base_seed, int(lid), s])
                noise_rng = np.random.default_rng([config.SIM.base_seed, int(lid), s, 11])  # same for both configs
                for r in one_run(et, ex, x0, x1, cfg, follower, rules, lead_cut, inter_cut, rng, noise_rng, vbar_ext,
                                 params, args.noise, truck_e, car_e):
                    rows.append({"leader_id": lid, "seed": s, "config": name, **r})
        if n == 0:
            per = time.time() - t0
            print(f"first leader took {per:.1f} s; estimated total {per * len(ids) / 60:.1f} min")

    runs = pd.DataFrame(rows)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    runs.to_csv(config.TABLES / f"s9c_reach_runs{sfx}.csv", index=False)
    unsteady = int((runs["a_end"] > 0.05).sum())
    if unsteady and args.noise == 0:
        print(f"WARNING: {unsteady} vehicle-runs still accelerating at the end; extend the leader further")
    pr = paired(runs, seg_miles)
    pos = by_position(pr, v_std_lead)
    cum = cumulative(pr, seg_miles)
    pos.to_csv(config.TABLES / f"s9c_reach_position{sfx}.csv", index=False)
    cum.to_csv(config.TABLES / f"s9c_reach_cumulative{sfx}.csv", index=False)
    note = (f"{'deterministic' if args.noise == 0 else f'noise {args.noise:g} m/s²'}, "
            f"{args.truck_share:.0%} trucks, {args.fuel} fuel model{', no cut-ins' if args.no_cutins else ''}")
    figure(pos, cum, note, config.FIGURES / f"s9c_reach{sfx}.png")

    print(f"\nclosest approach in any run: {runs['min_gap_m'].min():.2f} m (negative = collision)")
    print("\nkg CO2 saved per platoon-mile by the first N vehicles (mean, 95% across leaders):")
    print(cum.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nsaving per vehicle by position (% of its fuel) and wave size relative to the observed leader:")
    show = pos.pivot_table(index="bin", columns="is_truck", values="d_pct").rename(columns={False: "cars_%",
                                                                                        True: "trucks_%"})
    show["amp_idm"] = pos.groupby("bin")["amp_idm"].mean()
    show["amp_abs"] = pos.groupby("bin")["amp_abs"].mean()
    print(show.to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()