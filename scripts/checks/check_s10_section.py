"""Diagnostic for paper Sec. 10: is the penetration experiment's private advantage earned on the congested
road section, or in the queue-clearing period after it?

The experiment counts each vehicle's fuel over the whole run, which continues while the queue clears
(about 15 extra miles per vehicle), and compares runs at equal distance travelled. This script re-runs
the base case (deterministic drivers, cut-ins on, affine fuel) exactly as s10_penetration.py does, and
counts fuel twice per vehicle: over the whole run, and only until the vehicle reaches the end of the
measured section (the leader's last WaveX position), which every vehicle drives.

Run from the repo root (reads the same inputs as s10_penetration.py; writes nothing):
    python3 scripts/check_s10_section.py --n-leaders 60 --workers 6      # about 5-10 minutes
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from platoonwave import config
from platoonwave.energy import MILE, steady_gal_per_mile, trip_energy
from platoonwave.experiment import equal_distance_saving, extend_leader, vbar_with_extension

_spec = importlib.util.spec_from_file_location("s10", "scripts/s10_penetration.py")
s10 = importlib.util.module_from_spec(_spec)
sys.modules["s10"] = s10
_spec.loader.exec_module(s10)

SHARES = (0.0, 0.05, 0.5)
_ENV: dict[str, Any] = {}


def leader_rows(lid: int, seed: int, lt: np.ndarray, lx: np.ndarray, st, env) -> list[dict]:
    """s10.simulate_leader, with a second fuel count that stops at the end of the measured section."""
    base = [config.SIM.base_seed, int(lid), seed]
    params = s10.composition(st.n_queue, st.truck_share, np.random.default_rng(base + [7]))
    is_truck = np.array([p is config.TRUCK for p in params])
    u = np.random.default_rng(base + [13]).random(st.n_queue)
    cut_seeds = [base + [17, k] for k in range(st.n_queue)]
    t_off = float(lt[0])
    et, ex = extend_leader(lt - t_off, lx, st.n_queue)

    def vbar_data(t: float, x: float) -> float:
        return env["vbar"](t + t_off, x)

    vbar = vbar_with_extension(vbar_data, et, ex, float(lt[-1] - t_off), config.ABSORBER.vbar_window_s)
    x_end = float(lx[-1])                                # end of the measured section
    crossing_mi = (lx[-1] - lx[0]) / MILE
    rows = []
    for share in st.shares:
        adopters = is_truck & (u < share)
        for k, (t, x, v, a) in enumerate(s10.run_queue(et, ex, params, adopters, None, cut_seeds, vbar, env)):
            veh = env["truck_e"] if is_truck[k] else env["car_e"]
            m = int(np.searchsorted(x, x_end))               # first sample at or past the section's end
            if m < 2 or m >= len(x):
                continue                                     # never reached it (should not happen)
            e_all = trip_energy(v, a, s10.DT, veh)
            e_sec = trip_energy(v[:m], a[:m], s10.DT, veh)
            rows.append({"leader_id": lid, "share": share, "pos": k + 1, "is_truck": bool(is_truck[k]),
                         "adopter": bool(adopters[k]), "crossing_mi": crossing_mi,
                         "gal_all": e_all["gallons"], "dist_all": float(x[-1] - x[0]),
                         "ss_all": steady_gal_per_mile(veh, max(float(v[-1]), 0.5)),
                         "gal_sec": e_sec["gallons"], "dist_sec": float(x[m - 1] - x[0]),
                         "ss_sec": steady_gal_per_mile(veh, max(float(v[m - 1]), 0.5))})
    return rows


def _init(st) -> None:
    _ENV.update(s10.make_env(st))
    _ENV["st"] = st


def _job(args) -> list[dict]:
    lid, lt, lx = args
    return leader_rows(lid, 0, lt, lx, _ENV["st"], _ENV)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Private advantage per crossing-mile (absorbing minus non-absorbing truck), whole run vs section."""
    key = ["leader_id", "pos"]
    base = df[df["share"] == 0][key + ["gal_all", "dist_all", "gal_sec", "dist_sec"]]
    d = df[(df["share"] > 0) & df["is_truck"]].merge(base, on=key, suffixes=("", "_0"))
    for w in ("all", "sec"):
        d[f"saved_{w}"] = equal_distance_saving(d[f"gal_{w}_0"], d[f"dist_{w}_0"], d[f"gal_{w}"], d[f"dist_{w}"],
                                                d[f"ss_{w}"]) / d["crossing_mi"]
    rows = []
    for share, g in d.groupby("share"):
        per = g.groupby(["leader_id", "adopter"])[["saved_all", "saved_sec"]].mean().unstack("adopter").dropna()
        row: dict[str, float] = {"share": float(share), "leaders": len(per)}
        for w, label in (("all", "whole run"), ("sec", "section only")):
            adv = per[(f"saved_{w}", True)] - per[(f"saved_{w}", False)]
            row[f"{label}: absorber"] = per[(f"saved_{w}", True)].mean()
            row[f"{label}: other"] = per[(f"saved_{w}", False)].mean()
            row[f"{label}: advantage"] = adv.mean()
            row[f"{label}: +-95%"] = 1.96 * adv.std() / np.sqrt(len(adv))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-leaders", type=int, default=60)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    st = s10.Settings(n_queue=s10.N_QUEUE, truck_share=config.TRUCK_SHARE, sigma=0.0, cutins=True, fuel="affine",
                      shares=SHARES)
    leaders = pd.read_parquet(config.DATA_PROCESSED / "virtual_leaders.parquet")
    ids = sorted(leaders["leader_id"].unique())[: args.n_leaders]
    jobs = [(int(lid), leaders.loc[leaders["leader_id"] == lid, "t"].to_numpy(),
             leaders.loc[leaders["leader_id"] == lid, "x"].to_numpy()) for lid in ids]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(st,)) as pool:
        rows = [r for part in pool.map(_job, jobs) for r in part]
    df = pd.DataFrame(rows)
    print(f"{len(ids)} leaders in {(time.time() - t0) / 60:.1f} min; vehicles drive "
          f"{df['dist_all'].mean() / MILE:.1f} mi per run, {df['dist_sec'].mean() / MILE:.1f} mi of it in the section")
    print("\nfuel saved per truck, gallons per mile of the crossing (absorbing vs non-absorbing trucks):")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summarize(df).round(4).to_string(index=False))


if __name__ == "__main__":
    main()