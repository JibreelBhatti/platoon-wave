"""Travel time: how much later the queue arrives because of the absorbers (paper Sec. 12).

Reads saved run tables only (no simulation; seconds):
    results/tables/s10_penetration_runs{sfx}.csv   penetration experiment (default: deterministic base)
    results/tables/s9c_reach_runs{sfx}.csv         reach experiment (default: noise 0.2, the base case)

A vehicle's delay is how much later it passes the end of the measured section than its twin in the
comparison run (t_sec from experiment.section_fuel; both runs start the vehicle at the same time and place).
This is the same stretch over which fuel is counted. Negative delay = arrives earlier. (Comparing where the
vehicles are at the end of the run instead would measure the gap each controller keeps at free-flow speed
after the made-up speed-up, not the time lost in congestion.)

In these experiments the virtual leader's trajectory is data and is fixed, so absorbing can only move the
traffic behind it later or earlier by the gaps the trucks keep; it cannot change how fast the leader gets
through. Whether smoother traffic raises a bottleneck's throughput, the main way it could save time, is
outside the model (Sec. 14).

Run from the repo root:
    python3 scripts/s12b_delay.py
    python3 scripts/s12b_delay.py --s10-sfx _noise0.1 --s9c-sfx _noise0.2

Outputs: results/tables/s12b_delay_penetration.csv, s12b_delay_reach.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from platoonwave import config


def ci95(x: pd.Series) -> float:
    x = x.dropna()
    return float(1.96 * x.std() / np.sqrt(len(x))) if len(x) > 1 else np.nan


def penetration_delays(runs: pd.DataFrame) -> pd.DataFrame:
    """Per share > 0: mean delay (s) per vehicle by group, and the queue's total per absorbing truck.

    Each vehicle is compared with itself at share 0 (same leader, seed, position).
    """
    key = ["leader_id", "seed", "pos"]
    base = runs.loc[runs["share"] == 0, key + ["t_sec"]]
    d = runs[runs["share"] > 0].merge(base, on=key, suffixes=("", "_0"))
    d["delay_s"] = d["t_sec"] - d["t_sec_0"]
    d["group"] = np.where(d["adopter"], "absorbing trucks", np.where(d["is_truck"], "other trucks", "cars"))
    per_run = d.groupby(["leader_id", "seed", "share"]).agg(total_s=("delay_s", "sum"), n_abs=("adopter", "sum"),
                                                            mean_s=("delay_s", "mean")).reset_index()
    per_leader = per_run.groupby(["leader_id", "share"]).mean(numeric_only=True).reset_index()
    groups = d.groupby(["leader_id", "share", "group"])["delay_s"].mean().unstack("group").reset_index()
    rows = []
    for share in sorted(per_leader["share"].unique()):
        p = per_leader[per_leader["share"] == share]
        g = groups[groups["share"] == share]
        row = {"share": float(share), "mean_delay_s": p["mean_s"].mean(), "mean_delay_s_ci": ci95(p["mean_s"]),
               "queue_delay_s": p["total_s"].mean(), "queue_delay_s_ci": ci95(p["total_s"]),
               "queue_delay_s_per_absorber": p["total_s"].mean() / p["n_abs"].mean()}
        for name in ("absorbing trucks", "other trucks", "cars"):
            row[f"{name}_s"] = g[name].mean() if name in g else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def reach_delays(runs: pd.DataFrame, depths: tuple[int, ...]) -> pd.DataFrame:
    """Delay (s) of the vehicles behind an absorbing platoon against a human-led one, by depth."""
    w = runs.pivot_table(index=["leader_id", "seed", "pos"], columns="config", values="t_sec").reset_index()
    w["delay_s"] = w["absorber"] - w["idm"]
    rows = []
    for n in depths:
        sub = w[w["pos"] <= n]
        per_seed = sub.groupby(["leader_id", "seed"])["delay_s"].agg(["sum", "mean", "max"]).reset_index()
        per_leader = per_seed.groupby("leader_id")[["sum", "mean", "max"]].mean()
        rows.append({"depth": n, "mean_delay_s": per_leader["mean"].mean(), "mean_delay_s_ci": ci95(per_leader["mean"]),
                     "total_vehicle_s": per_leader["sum"].mean(), "total_vehicle_s_ci": ci95(per_leader["sum"]),
                     "largest_delay_s": per_leader["max"].mean()})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Travel-time effect of the absorbers")
    ap.add_argument("--s10-sfx", default="", help="suffix of the penetration run table (default: deterministic)")
    ap.add_argument("--s9c-sfx", default="_noise0.2", help="suffix of the reach run table (default: noise 0.2)")
    args = ap.parse_args()
    pen_runs = pd.read_csv(config.TABLES / f"s10_penetration_runs{args.s10_sfx}.csv")
    reach_runs = pd.read_csv(config.TABLES / f"s9c_reach_runs{args.s9c_sfx}.csv")
    for name, r in (("s10_penetration_runs", pen_runs), ("s9c_reach_runs", reach_runs)):
        if "t_sec" not in r.columns:
            raise SystemExit(f"{name} has no t_sec column: rerun that experiment with the current experiment.py")
    n_max = int(reach_runs["pos"].max())
    reach = reach_delays(reach_runs, tuple(d for d in (10, 25, 50, 100, 200) if d < n_max) + (n_max,))
    pen = penetration_delays(pen_runs)
    pen.to_csv(config.TABLES / f"s12b_delay_penetration{args.s10_sfx}.csv", index=False)
    reach.to_csv(config.TABLES / f"s12b_delay_reach{args.s9c_sfx}.csv", index=False)
    def fmt(v: float) -> str:
        return f"{v:.2f}"

    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(f"penetration experiment (s10_penetration_runs{args.s10_sfx}.csv): delay in seconds against no "
              "absorbers, per vehicle and for the whole queue (95% across leaders)")
        print(pen.to_string(index=False, float_format=fmt))
        print(f"\nreach experiment (s9c_reach_runs{args.s9c_sfx}.csv): delay in seconds of the first N vehicles "
              "behind an absorbing platoon, against a human-led one")
        print(reach.to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()