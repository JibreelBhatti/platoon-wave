"""Block E/F experiment: platoon uptime behind a human-driven lead truck vs the wave-absorbing lead truck.

Run from the repo root (needs s0c_wavex.py outputs):
    python3 scripts/s8_uptime.py                       # 200 leaders x SIM.n_seeds seeds (about 10-15 min)
    python3 scripts/s8_uptime.py --seeds 3 --n-leaders 50    # quick look
    python3 scripts/s8_uptime.py --no-cutins           # deterministic, no cut-ins anywhere

For each virtual leader and seed:
  1. simulate the lead truck behind the traffic (controller.simulate_absorber), with lead-gap cut-ins:
     "idm" = human-driven truck, "absorber" = PI absorber at ABSORBER.rho_design (always on),
     "switched" = the same absorber, active only while the local mean speed is above ABSORBER.v_switch_mph;
  2. simulate the follower behind that lead truck (platoon.simulate_platoon), with inter-truck cut-ins;
  3. compute uptime u, speed factor kappa and effective uptime u_eff = u kappa for the pair.
Both lead configurations see the same leaders and seeds, so their difference is a paired comparison.

Results are reported overall and stratified by the traffic's mean speed over the crossing, where the
Block E closed forms predict the absorber's effect to change sign and size.

Outputs (suffix _nocutins with --no-cutins)
    results/tables/s8_uptime_runs.csv          one row per leader x configuration x seed
    results/tables/s8_uptime_summary.csv       means per configuration, with paired differences
    results/tables/s8_uptime_by_speed.csv      the same by traffic mean-speed band
    results/figures/s8_uptime_by_speed.png     u_eff by band for both lead trucks
"""
from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from platoonwave import config
from platoonwave.controller import AbsorberParams, CutinParams, pi_gains, safe_swing, simulate_absorber
from platoonwave.platoon import (
    CouplingRules, FollowerParams, InterCutinParams, simulate_platoon, uptime_metrics,
)
from platoonwave.wavex import build_field, mean_speed_lookup

DT = 0.2
MPH = config.MPH_TO_MS
BANDS_MPH = [0, 30, 40, 45, 50, 55, 100]          # traffic mean-speed bands for stratification
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#6b6b6b"


def design_wave() -> tuple[float, float]:
    sw = pd.read_csv(config.TABLES / "s0c_wavex_sweep.csv")
    wk = sw[sw["dow"].isin(["Tue", "Wed", "Thu"]) & ~sw["holiday"]]
    return float(np.sqrt(2) * wk["amplitude_ms"].median()), float(2 * np.pi / wk["period_s"].median())


def absorber_params(amp: float, omega: float, switched: bool = False) -> AbsorberParams:
    ab = config.ABSORBER
    if ab.integral:
        k_g, k_i = pi_gains(ab.omega_n_over_omega * omega, ab.zeta)
    else:
        k_g, k_i = ab.k_g_over_omega * omega, 0.0
    rho = ab.rho_design
    return AbsorberParams(rho=rho, k_g=k_g, k_i=k_i, t_min=ab.t_min, tau_v=ab.tau_v,
                          swing_budget=float(safe_swing(amp, omega, rho, k_g, ab.t_min, k_i)),
                          vbar_window_s=ab.vbar_window_s, vbar_round_mph=ab.vbar_round_mph,
                          v_switch=ab.v_switch_mph * MPH if switched else None,
                          switch_band=ab.switch_band_mph * MPH)


def run_pair(lt, lx, lead_cfg, follower, rules, lead_cut, inter_cut, rng, vbar_fn) -> dict:
    lead = simulate_absorber(lt, lx, config.TRUCK, lead_cfg, lead_cut, rng=rng, dt=DT, record_every=1, vbar_fn=vbar_fn)
    p = simulate_platoon(lead.t, lead.x, lead.v, lead.a, config.TRUCK, follower, rules, inter_cut, rng=rng, dt=DT)
    m_f = uptime_metrics(p.v, p.chi, config.V_REF)
    m_l = uptime_metrics(p.v_lead, p.chi, config.V_REF)
    kinds = [e[1] for e in p.events]
    return {
        "traffic_mean_mph": float(np.mean(lead.v_lead)) / MPH,
        "traffic_std_ms": float(np.std(lead.v_lead)),
        "lead_mean_mph": float(np.mean(p.v_lead)) / MPH,
        "lead_std_ms": float(np.std(p.v_lead)),
        "u": 0.5 * (m_f["u"] + m_l["u"]),                 # pair: average of the two trucks
        "u_eff": 0.5 * (m_f["u_eff"] + m_l["u_eff"]),
        "u_time": m_f["u_time"],
        "time_below_off": float(np.mean(p.v_lead < rules.v_off)),
        "n_dissolve_speed": kinds.count("dissolve:speed"),
        "n_dissolve_cutin": kinds.count("dissolve:cutin"),
        "n_form": kinds.count("form"),
        "n_lead_cutins": len(lead.cutin_times),
        "min_gap_follower": float(p.gap.min()),
    }


def paired(runs: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Per-leader means (over seeds), then mean and 95% interval across leaders, with paired differences."""
    per = runs.groupby(by + ["leader_id", "config"], observed=True)[["u", "u_eff", "time_below_off"]].mean().reset_index()
    wide = per.pivot_table(index=by + ["leader_id"], columns="config", values=["u", "u_eff"], observed=True).dropna()
    rows = []
    groups = wide.groupby(level=by, observed=True) if by else [((), wide)]
    for key, g in groups:
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        n = len(g)
        row["n_leaders"] = n
        cfgs = [c for c in g["u"].columns if c != "idm"]
        for metric in ("u", "u_eff"):
            row[f"{metric}_idm"] = g[(metric, "idm")].mean()
            for cfg in cfgs:
                row[f"{metric}_{cfg}"] = g[(metric, cfg)].mean()
                d = g[(metric, cfg)] - g[(metric, "idm")]
                row[f"d_{metric}_{cfg}"] = d.mean()
                row[f"d_{metric}_{cfg}_ci"] = 1.96 * d.std() / np.sqrt(n) if n > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def figure(by_speed: pd.DataFrame, suffix: str) -> None:
    labels = by_speed["band"].astype(str).tolist()
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(x, by_speed["u_eff_idm"], color=GRAY, lw=2, marker="s", ms=7, mec="white", mew=1.5,
            label="behind a human-driven lead truck")
    ax.plot(x, by_speed["u_eff_absorber"], color=ORANGE, lw=2, marker="o", ms=7, mec="white", mew=1.5,
            label="behind the absorbing lead truck (always on)")
    if "u_eff_switched" in by_speed:
        ax.plot(x, by_speed["u_eff_switched"], color=BLUE, lw=2, marker="^", ms=7, mec="white", mew=1.5,
                label="behind the absorbing lead truck (switched)")
    for xi, n in zip(x, by_speed["n_leaders"]):
        ax.text(float(xi), ax.get_ylim()[0], f"n={n}", ha="center", va="bottom", fontsize=7, color=GRAY)
    ax.set_xticks(x, labels)
    ax.set_xlabel("mean traffic speed over the crossing (mph)")
    ax.set_ylabel("effective uptime $u_{\\mathrm{eff}}$")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.92")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(config.FIGURES / f"s8_uptime_by_speed{suffix}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Platoon uptime behind human-driven vs absorbing lead trucks")
    ap.add_argument("--seeds", type=int, default=config.SIM.n_seeds)
    ap.add_argument("--n-leaders", type=int, default=None)
    ap.add_argument("--no-cutins", action="store_true", help="no cut-ins anywhere (deterministic, one seed)")
    args = ap.parse_args()
    for d in (config.TABLES, config.FIGURES):
        d.mkdir(parents=True, exist_ok=True)

    amp, omega = design_wave()
    pl, ab = config.PLATOON, config.ABSORBER
    lead_cfgs = {"idm": None, "absorber": absorber_params(amp, omega),
                 "switched": absorber_params(amp, omega, switched=True)}
    follower = FollowerParams(h=pl.h, k_s=pl.k_s, k_v=pl.k_v, k_a=pl.k_a)
    rules = CouplingRules(v_off=pl.v_off, v_on=pl.v_on, t_form=pl.t_form, h_aero=pl.h_aero)
    if args.no_cutins:
        lead_cut = inter_cut = None
        seeds = [0]
    else:
        lead_cut = CutinParams(rate_safe=ab.cutin_rate_safe, ell=ab.cutin_ell, t_ref=ab.t_min, s_ref=config.TRUCK.s0)
        inter_cut = InterCutinParams(rate_safe=ab.cutin_rate_safe, ell=ab.cutin_ell, t_ref=ab.t_min,
                                     s_ref=config.TRUCK.s0, stay_mean_s=pl.cutter_stay_mean_s,
                                     exit_ell=pl.cutter_exit_ell)
        seeds = range(args.seeds)
    vbar_fn = mean_speed_lookup(build_field(config.WAVEX.date), ab.vbar_window_s)
    print(f"absorber: rho = {ab.rho_design}, {'PI' if ab.integral else 'P'}; "
          f"v_off = {pl.v_off / MPH:.0f} mph, v_on = {pl.v_on / MPH:.0f} mph, t_form = {pl.t_form:.0f} s")

    leaders = pd.read_parquet(config.DATA_PROCESSED / "virtual_leaders.parquet")
    ids = sorted(leaders["leader_id"].unique())[: args.n_leaders]
    rows, t0 = [], time.time()
    for n, lid in enumerate(ids):
        L = leaders[leaders["leader_id"] == lid]
        lt, lx = L["t"].to_numpy(), L["x"].to_numpy()
        for s in seeds:
            for name, cfg in lead_cfgs.items():
                # same random stream for both lead trucks (common random numbers)
                rng = None if args.no_cutins else np.random.default_rng([config.SIM.base_seed, int(lid), s])
                rows.append({"leader_id": lid, "seed": s, "config": name,
                             **run_pair(lt, lx, cfg, follower, rules, lead_cut, inter_cut, rng, vbar_fn)})
        if n == 0:
            per = time.time() - t0
            print(f"first leader took {per:.1f} s; estimated total {per * len(ids) / 60:.1f} min")

    suffix = "_nocutins" if args.no_cutins else ""
    runs = pd.DataFrame(rows)
    runs.to_csv(config.TABLES / f"s8_uptime_runs{suffix}.csv", index=False)

    # traffic mean speed is the same for both configurations (same leader), so it is a fair stratifier
    band_of = runs.groupby("leader_id")["traffic_mean_mph"].first()
    runs["band"] = runs["leader_id"].map(pd.cut(band_of, BANDS_MPH, right=False,
                                                 labels=[f"{a}-{b}" if b < 100 else f"{a}+" for a, b in zip(BANDS_MPH[:-1], BANDS_MPH[1:])]))

    overall = paired(runs, [])
    by_speed = paired(runs, ["band"])
    extra = runs.groupby("config")[["time_below_off", "n_dissolve_speed", "n_dissolve_cutin", "n_form",
                                    "n_lead_cutins", "min_gap_follower"]].agg(
        {"time_below_off": "mean", "n_dissolve_speed": "mean", "n_dissolve_cutin": "mean", "n_form": "mean",
         "n_lead_cutins": "mean", "min_gap_follower": "min"})
    overall.to_csv(config.TABLES / f"s8_uptime_summary{suffix}.csv", index=False)
    by_speed.to_csv(config.TABLES / f"s8_uptime_by_speed{suffix}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 3):
        print("\noverall (paired across leaders):")
        print(overall)
        print("\nby traffic mean speed:")
        print(by_speed)
        print("\nevents per crossing (means) and minimum follower gap:")
        print(extra)
    figure(by_speed, suffix)
    print("wrote runs, summaries and figure")


if __name__ == "__main__":
    main()