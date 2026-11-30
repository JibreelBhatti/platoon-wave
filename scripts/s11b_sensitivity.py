"""Block H sensitivity: how robust are the adoption results? (paper Sec. 12)

Run from the repo root (needs the same inputs as s11_matching.py):
    python3 scripts/s11b_sensitivity.py                   # tornado + 1,000 Latin hypercube draws
    python3 scripts/s11b_sensitivity.py --n 200           # quicker
    python3 scripts/s11b_sensitivity.py --tornado-only

1. Tornado: each uncertain input set to the low and then the high end of its range, the others at base.
2. Global: N Latin hypercube draws over all inputs at once. For every variant: the share of draws
   with a tipping point, the median and 5-95% range of adoption without policy and after the
   incentive, of the rebate and of the cost per tonne; and partial rank correlations (PRCC) between
   each input and each output, i.e. which inputs drive the result once the others are held fixed.
Every draw uses the same simulation seed (common random numbers), so differences between draws come
from the inputs, not from simulation noise.

Inputs varied (ranges in config.MATCH_RANGES, config.ECON_RANGES, and below):
    matching   corridor_mi, truck_share, platoonable_share, lead_slow_max_mph, p_no_headroom,
               time_cost_per_h, follower_share, large_share_scale, u_cong
    economics  savings_coupled, equipment_cost, payback_required_yr, congested_share
    results    gs_scale (Experiment B's private advantage: noise 0.1 run is about x1.34),
               public_scale (Experiment A's variants, 2.15-3.17 of 2.65; accounting only)
Outputs: results/tables/s11b_tornado.csv, s11b_lhs_runs.csv, s11b_lhs_summary.csv, s11b_prcc.csv
         results/figures/s11b_sensitivity.png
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
from scipy.stats import rankdata

from platoonwave import config
from platoonwave.adoption import VARIANTS, evaluate_variants

RANGES = {
    **{k: v for k, v in config.MATCH_RANGES.items()},
    **{k: config.ECON_RANGES[k] for k in ("savings_coupled", "equipment_cost", "payback_required_yr",
                                          "congested_share")},
    "gs_scale": (0.8, 1.35),                       # [SIM s10] deterministic .. noise 0.1 (x1.34 at 5%)
    "public_scale": (2.15 / 2.65, 3.17 / 2.65),    # [SIM s9c] Experiment A variants at N = 100
}
LABELS = {"corridor_mi": "shared corridor distance", "truck_share": "truck share of traffic",
          "platoonable_share": "share of miles platoonable", "lead_slow_max_mph": "lead truck's max slow-down",
          "p_no_headroom": "followers that cannot speed up", "time_cost_per_h": "cost of a truck-hour",
          "follower_share": "follower's share of the saving", "large_share_scale": "size of the largest fleets",
          "u_cong": "coupling uptime in congestion", "savings_coupled": "drafting saving per coupled mile",
          "equipment_cost": "equipment cost K", "payback_required_yr": "payback fleets require",
          "congested_share": "large fleets' congested share s", "gs_scale": "smoothing saving (Exp. B)",
          "public_scale": "public saving (Exp. A)"}
OUTPUTS = ("a_low", "a_after", "rebate_share_of_K", "usd_per_tonne", "extra_t_per_truck_life")
INK, INK_2, BLUE, ORANGE = "#222222", "#6b6b6b", "#257de0", "#f47230"


def base_values() -> dict:
    m, e = config.MATCH, config.ECON
    return {"corridor_mi": m.corridor_mi, "truck_share": m.truck_share, "platoonable_share": m.platoonable_share,
            "lead_slow_max_mph": m.lead_slow_max_mph, "p_no_headroom": m.headroom_probs[0],
            "time_cost_per_h": m.time_cost_per_h, "follower_share": m.follower_share, "large_share_scale": 1.0,
            "u_cong": m.u_cong, "savings_coupled": e.savings_coupled, "equipment_cost": e.equipment_cost,
            "payback_required_yr": e.payback_required_yr, "congested_share": e.congested_share,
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
                    u_cong=x["u_cong"])
    econ = replace(config.ECON, savings_coupled=x["savings_coupled"], equipment_cost=x["equipment_cost"],
                   payback_required_yr=x["payback_required_yr"], congested_share=x["congested_share"])
    return match, econ


def evaluate(x: dict) -> pd.DataFrame:
    match, econ = configs(x)
    summary, _ = evaluate_variants(match, econ, verbose=False, gs_scale=x["gs_scale"],
                                   public_scale=x["public_scale"])
    return summary


def _job(args):
    k, x = args
    return k, x, evaluate(x)


def tornado(workers: int) -> pd.DataFrame:
    base = base_values()
    cases = [("base", "", base[next(iter(RANGES))], base)]
    cases += [(name, end, val, {**base, name: val})
              for name, (lo, hi) in RANGES.items() for end, val in (("low", lo), ("high", hi))]
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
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


def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """n points in [0, 1)^d with exactly one point in each of the n equal slices of every axis."""
    return (np.column_stack([rng.permutation(n) for _ in range(d)]) + rng.random((n, d))) / n


def lhs(n: int, workers: int) -> pd.DataFrame:
    names = list(RANGES)
    u = latin_hypercube(n, len(names), np.random.default_rng([config.SIM.base_seed, 51]))
    lo = np.array([RANGES[k][0] for k in names])
    hi = np.array([RANGES[k][1] for k in names])
    draws = lo + u * (hi - lo)
    jobs = [(k, dict(zip(names, map(float, row)))) for k, row in enumerate(draws)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_job, j) for j in jobs]
        for done, f in enumerate(as_completed(futures), 1):
            k, x, summary = f.result()
            for r in summary.to_dict("records"):
                rows.append({"draw": k, **x, **r})
            if done in (workers, 2 * workers) or done % 100 == 0:
                print(f"  {done}/{n} draws, about {(time.time() - t0) / done * (n - done) / 60:.0f} min left")
    return pd.DataFrame(rows).sort_values(["draw", "variant"])


def summarize(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = list(RANGES)
    rows, pr = [], []
    for v, d in runs.groupby("variant"):
        tip = d["tipping"].astype(bool)
        row = {"variant": v, "n": len(d), "p_tipping": tip.mean(),
               "p_starts_alone": (d["a_low"] >= 0.5).mean()}
        for o in ("a_low", "a_after", "rebate_share_of_K", "usd_per_tonne"):
            vals = d[o] if o in ("a_low", "a_after") else d.loc[tip, o]
            vals = vals[np.isfinite(vals)]
            for q, lab in ((0.05, "p05"), (0.5, "median"), (0.95, "p95")):
                row[f"{o}_{lab}"] = vals.quantile(q) if len(vals) else np.nan
        rows.append(row)
        x = d[names].to_numpy(float)
        for o in ("a_low", "a_after", "usd_per_tonne"):
            for name, c in zip(names, prcc(x, d[o].to_numpy(float))):
                pr.append({"variant": v, "output": o, "input": name, "prcc": c})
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
    ax.set_xlabel("corridor trucks equipped after the incentive (%)", color=INK)
    ax.set_title("(a) One input at a time (any fleet, each truck acts for itself)\ngray: low end, orange: high end",
                 fontsize=9.5, color=INK, loc="left")
    if pr is not None:
        ax = axes[0, 1]
        p = pr[(pr["variant"] == v) & (pr["output"] == "a_after")].set_index("input").reindex(d.index)
        ax.barh(y, p["prcc"].to_numpy(float), color=BLUE, height=0.6)
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS.get(k, k) for k in d.index], fontsize=8)
        ax.set_xlim(-1, 1)
        ax.set_xlabel("partial rank correlation with adoption after the incentive", color=INK)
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Block H sensitivity")
    ap.add_argument("--n", type=int, default=1000, help="Latin hypercube draws")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--tornado-only", action="store_true")
    args = ap.parse_args()
    config.TABLES.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    torn = tornado(args.workers)
    torn.to_csv(config.TABLES / "s11b_tornado.csv", index=False)
    print(f"tornado: {len(RANGES)} inputs x 2 ends in {(time.time() - t0) / 60:.1f} min")
    pr = None
    if not args.tornado_only:
        runs = lhs(args.n, args.workers)
        runs.to_csv(config.TABLES / "s11b_lhs_runs.csv", index=False)
        summ, pr = summarize(runs)
        summ.to_csv(config.TABLES / "s11b_lhs_summary.csv", index=False)
        pr.to_csv(config.TABLES / "s11b_prcc.csv", index=False)
        with pd.option_context("display.width", 220):
            print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
            top = pr[pr["output"] == "a_after"].assign(abs=lambda d: d["prcc"].abs())
            print("\nlargest influences on adoption after the incentive (|PRCC|):")
            for v, d in top.groupby("variant"):
                best = d.nlargest(4, "abs")
                print(f"  {v:14s} " + ", ".join(f"{r.input} {r.prcc:+.2f}" for r in best.itertuples()))
    figure(torn, pr, config.FIGURES / "s11b_sensitivity.png")


if __name__ == "__main__":
    main()