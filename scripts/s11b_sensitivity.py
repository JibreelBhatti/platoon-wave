"""Block H sensitivity: how robust are the adoption results? (paper Sec. 12)

Run from the repo root (needs the same inputs as s11_matching.py):
    python3 scripts/s11b_sensitivity.py                   # tornado + 1,000 Latin hypercube draws
    python3 scripts/s11b_sensitivity.py --n 200           # quicker
    python3 scripts/s11b_sensitivity.py --tornado-only
    python3 scripts/s11b_sensitivity.py --from-runs       # re-summarize the saved runs, no simulation
    python3 scripts/s11b_sensitivity.py --peaked          # business-day hourly profile (outputs end in _peaked)

1. Tornado: each uncertain input set to the low and then the high end of its range, the others at base.
2. Global: N Latin hypercube draws over all inputs at once. For every variant: how often adoption
   ends high (at least half of corridor trucks) and how often a rebate is needed; the median and 5-95%
   range of adoption today and in the long run; the rebate and cost per tonne where one is needed;
   partial rank correlations (PRCC) between each input and each output; and, for each input, the
   chance that a draw ending high has a higher value of it than a draw that does not (AUC: 0.5 means
   the input does not separate success from failure). AUC is robust to the many draws at zero.
Every draw uses the same simulation seed (common random numbers), so differences between draws come
from the inputs, not from simulation noise.

Precision. Shares of draws carry a 95% Wilson interval. Medians and 95th percentiles carry an exact
95% interval from order statistics (distribution-free); an end is NaN when there are too few draws to
bound it, which is the signal to run more draws (--n). Rebate size and cost per tonne are summarized
only over the draws that need a rebate, so their precision depends on how many there are.

Inputs varied (ranges in config.MATCH_RANGES, config.ECON_RANGES, and below):
    matching   corridor_mi, truck_share, platoonable_share, lead_slow_max_mph, p_no_headroom,
               time_cost_per_h, follower_share, large_share_scale, u_cong
    carriers   owner_operator_share, oo_older_share, fleet_older_share, payback_oo_yr
    accounting congestion_days_per_yr (corridor totals only)
    economics  kit_cost, payback_fleet_yr (uncertainty in the kit and the fleet rule; carrier
               differences are modelled, not drawn), savings_coupled, congested_share, fuel_cost_per_mi
    results    gs_scale (the penetration experiment's private advantage, fuel counted to the end of the
               section: x0.68 with every leader weighted equally, x1.62 counted over the whole run
               with driver noise 0.1; the posted-limit and own-estimate speed sources, x0.70 and
               x1.45, fall inside), public_scale (the reach experiment's saving at N = 100: x0.74
               for the cars' saving under the steepest cut-in setting, x1.65 counted over the whole
               run; the deterministic and no-cut-in variants, x1.24-1.60, fall inside; accounting only)
Outputs: results/tables/s11b_tornado.csv, s11b_lhs_runs.csv, s11b_lhs_summary.csv, s11b_prcc.csv
         results/figures/s11b_sensitivity.png          (with --peaked, each name ends in _peaked)
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom, rankdata

from platoonwave import config
from platoonwave.adoption import VARIANTS, evaluate_variants

RANGES = {
    **{k: v for k, v in config.MATCH_RANGES.items()},
    **{k: config.ECON_RANGES[k] for k in ("savings_coupled", "congested_share", "fuel_cost_per_mi")},
    "gs_scale": (0.0082 / 0.0120, 0.0194 / 0.0120),   # [SIM s10] at 5%: per-leader mean .. whole run, noise 0.1
    "public_scale": (4.47 / 6.02, 2.65 / 1.61),       # [SIM s9, s9c] cars at ell = 25 m .. whole run, N = 100
}
LABELS = {"corridor_mi": "shared corridor distance", "truck_share": "truck share of traffic",
          "platoonable_share": "share of miles platoonable", "lead_slow_max_mph": "lead truck's max slow-down",
          "p_no_headroom": "followers that cannot speed up", "time_cost_per_h": "cost of a truck-hour",
          "follower_share": "follower's share of the saving", "large_share_scale": "size of the largest fleets",
          "u_cong": "coupling uptime in congestion", "savings_coupled": "drafting saving per coupled mile",
          "kit_cost": "platooning kit cost K", "payback_fleet_yr": "payback fleets require",
          "owner_operator_share": "owner-operators' share of trucks", "oo_older_share": "owner-operators' older trucks",
          "fleet_older_share": "fleets' older trucks", "payback_oo_yr": "payback owner-operators require",
          "fuel_cost_per_mi": "fuel price", "congestion_days_per_yr": "days a year with the peak",
          "congested_share": "large fleets' congested share s", "gs_scale": "own smoothing saving (penetration expt.)",
          "public_scale": "public saving (reach expt.)"}
OUTPUTS = ("a_low", "a_low_later", "a_after", "rebate_usd", "usd_per_tonne", "extra_t_per_truck_life",
           "corridor_kt_after", "kit_threshold_sustain")
HIGH = 0.5                                         # adoption counted as "ends high"
INK, INK_2, BLUE, ORANGE = "#222222", "#6b6b6b", "#257de0", "#f47230"


def base_values() -> dict:
    m, e = config.MATCH, config.ECON
    return {"corridor_mi": m.corridor_mi, "truck_share": m.truck_share, "platoonable_share": m.platoonable_share,
            "lead_slow_max_mph": m.lead_slow_max_mph, "p_no_headroom": m.headroom_probs[0],
            "time_cost_per_h": m.time_cost_per_h, "follower_share": m.follower_share, "large_share_scale": 1.0,
            "u_cong": m.u_cong, "owner_operator_share": m.owner_operator_share, "oo_older_share": m.oo_older_share,
            "fleet_older_share": m.fleet_older_share, "payback_oo_yr": m.payback_oo_yr,
            "kit_cost": e.equipment_cost, "payback_fleet_yr": e.payback_required_yr,
            "savings_coupled": e.savings_coupled, "congested_share": e.congested_share,
            "fuel_cost_per_mi": e.fuel_cost_per_mi, "congestion_days_per_yr": m.congestion_days_per_yr,
            "gs_scale": 1.0, "public_scale": 1.0}


def configs(x: dict):
    """config.MATCH and config.ECON with the values in x."""
    m0 = config.MATCH
    p0 = x["p_no_headroom"]
    rest = np.asarray(m0.headroom_probs[1:]) / sum(m0.headroom_probs[1:])
    lo, hi = m0.large_share_range
    scale = x["large_share_scale"]
    match = replace(m0, corridor_mi=x["corridor_mi"], truck_share=x["truck_share"],
                    platoonable_share=x["platoonable_share"], lead_slow_max_mph=x["lead_slow_max_mph"],
                    headroom_probs=(p0, *((1 - p0) * rest)), time_cost_per_h=x["time_cost_per_h"],
                    follower_share=x["follower_share"], large_share_range=(lo * scale, hi * scale),
                    u_cong=x["u_cong"], owner_operator_share=x["owner_operator_share"],
                    oo_older_share=x["oo_older_share"], fleet_older_share=x["fleet_older_share"],
                    payback_oo_yr=x["payback_oo_yr"], congestion_days_per_yr=x["congestion_days_per_yr"])
    econ = replace(config.ECON, savings_coupled=x["savings_coupled"], equipment_cost=x["kit_cost"],
                   payback_required_yr=x["payback_fleet_yr"], congested_share=x["congested_share"],
                   fuel_cost_per_mi=x["fuel_cost_per_mi"])
    return match, econ


_PEAKED = [False]       # traffic profile; set in every worker by _init (spawned workers do not inherit globals)


def _init(peaked: bool) -> None:
    _PEAKED[0] = peaked


def evaluate(x: dict) -> pd.DataFrame:
    match, econ = configs(x)
    summary, _ = evaluate_variants(match, econ, peaked=_PEAKED[0], verbose=False, gs_scale=x["gs_scale"],
                                   public_scale=x["public_scale"])
    return summary


def _job(args):
    k, x = args
    return k, x, evaluate(x)


def tornado(workers: int, peaked: bool = False) -> pd.DataFrame:
    base = base_values()
    cases = [("base", "", base[next(iter(RANGES))], base)]
    cases += [(name, end, val, {**base, name: val})
              for name, (lo, hi) in RANGES.items() for end, val in (("low", lo), ("high", hi))]
    results = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(peaked,)) as pool:
        for k, _, summary in pool.map(_job, enumerate(c[3] for c in cases)):
            results[k] = summary.set_index("variant")
    ref = results[0]
    rows = []
    for k, (name, end, val, _) in enumerate(cases[1:], start=1):
        for v in VARIANTS:
            rows.append({"input": name, "end": end, "value": val, "variant": v,
                         **{o: results[k].at[v, o] for o in OUTPUTS},
                         **{f"base_{o}": ref.at[v, o] for o in OUTPUTS}})
    return pd.DataFrame(rows)


def prcc(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Partial rank correlation of y with each column of x, controlling for the other columns."""
    ok = np.isfinite(y)
    rx = np.column_stack([rankdata(c) for c in x[ok].T])
    ry = rankdata(y[ok])
    out = np.full(x.shape[1], np.nan)
    if ok.sum() < x.shape[1] + 3 or np.ptp(ry) == 0:
        return out
    for j in range(x.shape[1]):
        others = np.column_stack([np.ones(len(ry)), np.delete(rx, j, axis=1)])
        res_x = rx[:, j] - others @ np.linalg.lstsq(others, rx[:, j], rcond=None)[0]
        res_y = ry - others @ np.linalg.lstsq(others, ry, rcond=None)[0]
        den = np.sqrt((res_x ** 2).sum() * (res_y ** 2).sum())
        out[j] = (res_x * res_y).sum() / den if den > 0 else np.nan
    return out


def auc(x: np.ndarray, success: np.ndarray) -> np.ndarray:
    """Per column of x: chance that a successful draw has a higher value than an unsuccessful one."""
    n1, n0 = int(success.sum()), int((~success).sum())
    if n1 == 0 or n0 == 0:
        return np.full(x.shape[1], np.nan)
    out = np.empty(x.shape[1])
    for j, col in enumerate(x.T):
        r = rankdata(col)
        out[j] = (r[success].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)       # Mann-Whitney U / (n1 n0)
    return out


def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """n points in [0, 1)^d with exactly one point in each of the n equal slices of every axis."""
    return (np.column_stack([rng.permutation(n) for _ in range(d)]) + rng.random((n, d))) / n


def lhs(n: int, workers: int, peaked: bool = False) -> pd.DataFrame:
    names = list(RANGES)
    u = latin_hypercube(n, len(names), np.random.default_rng([config.SIM.base_seed, 51]))
    lo = np.array([RANGES[k][0] for k in names])
    hi = np.array([RANGES[k][1] for k in names])
    draws = lo + u * (hi - lo)
    jobs = [(k, dict(zip(names, map(float, row)))) for k, row in enumerate(draws)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(peaked,)) as pool:
        futures = [pool.submit(_job, j) for j in jobs]
        for done, f in enumerate(as_completed(futures), 1):
            k, x, summary = f.result()
            for r in summary.to_dict("records"):
                rows.append({"draw": k, **x, **r})
            if done in (workers, 2 * workers) or done % 100 == 0:
                print(f"  {done}/{n} draws, about {(time.time() - t0) / done * (n - done) / 60:.0f} min left")
    return pd.DataFrame(rows).sort_values(["draw", "variant"])


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a share k / n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def quantile_ci(vals: np.ndarray, q: float, conf: float = 0.95) -> tuple[float, float]:
    """Distribution-free interval for the q-quantile: order statistics whose ranks bracket it with
    probability >= conf. An end is NaN if the sample is too small to reach it."""
    x = np.sort(np.asarray(vals, float))
    n = len(x)
    if n == 0:
        return np.nan, np.nan
    a = (1 - conf) / 2
    lo_rank = int(binom.ppf(a, n, q))                 # 1-based rank of the lower end
    hi_rank = int(binom.ppf(1 - a, n, q)) + 1
    lo = x[lo_rank - 1] if lo_rank >= 1 else np.nan
    hi = x[hi_rank - 1] if hi_rank <= n else np.nan
    return float(lo), float(hi)


def summarize(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = list(RANGES)
    rows, pr = [], []
    for v, d in runs.groupby("variant"):
        reb = d["rebate_usd"].to_numpy(float)
        needs = (reb > 0) & np.isfinite(reb)
        high = d["a_after"].to_numpy(float) >= HIGH
        n = len(d)
        row = {"variant": v, "n": n}
        for name, hits in (("p_ends_high", high), ("p_high_today", d["a_low"].to_numpy(float) >= HIGH),
                           ("p_tipping", d["tipping"].to_numpy(bool)), ("p_rebate_needed", needs),
                           ("p_rebate_not_enough", np.isinf(reb))):
            k = int(np.sum(hits))
            row[name] = k / n
            row[f"{name}_lo"], row[f"{name}_hi"] = wilson(k, n)
        row["n_rebate_draws"] = int(needs.sum())
        for o in ("a_low", "a_after", "rebate_usd", "usd_per_tonne"):
            vals = d[o] if o in ("a_low", "a_after") else d.loc[needs, o]
            vals = vals[np.isfinite(vals)].to_numpy(float)
            for q, lab in ((0.05, "p05"), (0.5, "median"), (0.95, "p95")):
                row[f"{o}_{lab}"] = float(np.quantile(vals, q)) if len(vals) else np.nan
            if o in ("rebate_usd", "usd_per_tonne"):
                for q, lab in ((0.5, "median"), (0.95, "p95")):
                    row[f"{o}_{lab}_lo"], row[f"{o}_{lab}_hi"] = quantile_ci(vals, q)
        rows.append(row)
        x = d[names].to_numpy(float)
        for o in ("a_low", "a_after", "usd_per_tonne"):
            for name, c in zip(names, prcc(x, d[o].to_numpy(float))):
                pr.append({"variant": v, "output": o, "input": name, "prcc": c})
        for name, c in zip(names, auc(x, high)):
            pr.append({"variant": v, "output": "ends_high_auc", "input": name, "prcc": c})
    return pd.DataFrame(rows), pd.DataFrame(pr)


def figure(torn: pd.DataFrame, pr: pd.DataFrame | None, path) -> None:
    v = "cross_selfish"
    d = torn[torn["variant"] == v].pivot_table(index="input", columns="end", values="a_after")
    base = torn[torn["variant"] == v]["base_a_after"].iloc[0]
    d["span"] = (d["high"] - d["low"]).abs()
    d = d.sort_values("span")
    ncols = 2 if pr is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 0.32 * len(d) + 1.6), squeeze=False)
    ax = axes[0, 0]
    y = np.arange(len(d))
    for yi, (lo_v, hi_v) in enumerate(zip(d["low"].to_numpy(float), d["high"].to_numpy(float))):
        ax.barh(yi, 100 * (lo_v - base), left=100 * base, height=0.38, color=INK_2, align="edge")
        ax.barh(yi - 0.38, 100 * (hi_v - base), left=100 * base, height=0.38, color=ORANGE, align="edge")
    ax.axvline(100 * base, color=INK, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS.get(k, k) for k in d.index], fontsize=8)
    ax.set_xlabel("corridor trucks equipped in the long run (%)", color=INK)
    ax.set_title("(a) One input at a time (any fleet, each truck acts for itself)\ngray: low end, orange: high end",
                 fontsize=9.5, color=INK, loc="left")
    if pr is not None:
        ax = axes[0, 1]
        p = pr[(pr["variant"] == v) & (pr["output"] == "ends_high_auc")].set_index("input").reindex(d.index)
        ax.barh(y, p["prcc"].to_numpy(float) - 0.5, left=0.5, color=BLUE, height=0.6)
        ax.axvline(0.5, color=INK, lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS.get(k, k) for k in d.index], fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_xlabel(f"chance a draw ending with \u2265{HIGH:.0%} equipped has the higher value (0.5: no effect)",
                      color=INK)
        ax.set_title("(b) All inputs varied together (Latin hypercube)", fontsize=9.5, color=INK, loc="left")
    for a in axes.ravel():
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.tick_params(colors=INK_2, labelsize=8.5)
        a.grid(axis="x", color="#ececec", lw=0.8)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def report(summ: pd.DataFrame, pr: pd.DataFrame) -> None:
    """Readable summary with 95% intervals."""
    def pct(r, k):
        return f"{100 * r[k]:.1f}% ({100 * r[k + '_lo']:.1f}-{100 * r[k + '_hi']:.1f})"

    def money(r, k, fmt):
        lo, hi = r[k + "_lo"], r[k + "_hi"]
        ends = "too few draws" if not (np.isfinite(lo) and np.isfinite(hi)) else f"{fmt(lo)}-{fmt(hi)}"
        return f"{fmt(r[k])} ({ends})" if np.isfinite(r[k]) else "n/a"

    def usd(x):
        return f"${x:,.0f}"

    def per_t(x):
        return f"${x:,.2f}"

    print("\nshares of draws and, where a rebate is needed, its size (95% intervals in brackets):")
    for r in summ.to_dict("records"):
        k = r["n_rebate_draws"]
        print(f"  {r['variant']:14s} ends >= {HIGH:.0%}: {pct(r, 'p_ends_high')}; "
              f"rebate needed: {pct(r, 'p_rebate_needed')} [{k} draw{'' if k == 1 else 's'}]")
        if r["n_rebate_draws"]:
            print(f"  {'':14s} rebate median {money(r, 'rebate_usd_median', usd)}, "
                  f"p95 {money(r, 'rebate_usd_p95', usd)}; $/t median {money(r, 'usd_per_tonne_median', per_t)}, "
                  f"p95 {money(r, 'usd_per_tonne_p95', per_t)}")
    top = pr[pr["output"] == "ends_high_auc"].assign(abs=lambda d: (d["prcc"] - 0.5).abs())
    print(f"\ninputs that best separate draws ending with >= {HIGH:.0%} equipped (AUC; 0.5 = no effect):")
    for v, d in top.groupby("variant"):
        best = d.nlargest(5, "abs")
        print(f"  {v:14s} " + ", ".join(f"{r.input} {r.prcc:.2f}" for r in best.itertuples()))


def main() -> None:
    ap = argparse.ArgumentParser(description="Block H sensitivity")
    ap.add_argument("--n", type=int, default=1000, help="Latin hypercube draws")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--tornado-only", action="store_true")
    ap.add_argument("--from-runs", action="store_true", help="re-summarize saved tornado and runs; no simulation")
    ap.add_argument("--peaked", action="store_true", help="business-day hourly profile instead of flat")
    args = ap.parse_args()
    sfx = "_peaked" if args.peaked else ""
    print(f"traffic profile: {'business-day peaks' if args.peaked else 'flat'}")
    config.TABLES.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)

    if args.from_runs:
        torn = pd.read_csv(config.TABLES / f"s11b_tornado{sfx}.csv")
        runs = pd.read_csv(config.TABLES / f"s11b_lhs_runs{sfx}.csv")
    else:
        t0 = time.time()
        torn = tornado(args.workers, args.peaked)
        torn.to_csv(config.TABLES / f"s11b_tornado{sfx}.csv", index=False)
        print(f"tornado: {len(RANGES)} inputs x 2 ends in {(time.time() - t0) / 60:.1f} min")
        runs = None
        if not args.tornado_only:
            runs = lhs(args.n, args.workers, args.peaked)
            runs.to_csv(config.TABLES / f"s11b_lhs_runs{sfx}.csv", index=False)
    pr = None
    if runs is not None:
        summ, pr = summarize(runs)
        summ.to_csv(config.TABLES / f"s11b_lhs_summary{sfx}.csv", index=False)
        pr.to_csv(config.TABLES / f"s11b_prcc{sfx}.csv", index=False)
        print(f"{runs['draw'].nunique()} draws")
        report(summ, pr)
    figure(torn, pr, config.FIGURES / f"s11b_sensitivity{sfx}.png")


if __name__ == "__main__":
    main()