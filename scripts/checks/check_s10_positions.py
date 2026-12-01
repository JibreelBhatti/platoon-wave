"""Why does a truck's own saving in the penetration experiment (0.0155 gal per crossing-mile at 5%)
exceed the single lead truck's 0.0085 in Section 9? Check whether waves grow along the queue.

Run from the repo root:  python3 scripts/check_s10_positions.py
Reads results/tables/s10_penetration_runs.csv (deterministic base case); nothing is written.
"""
import importlib.util
import sys

import numpy as np
import pandas as pd

from platoonwave import config

spec = importlib.util.spec_from_file_location("s10", "scripts/s10_penetration.py")
s10 = importlib.util.module_from_spec(spec)
sys.modules["s10"] = s10                      # register before loading: its dataclasses look the module up
spec.loader.exec_module(s10)

MILE = 1609.344
runs = pd.read_csv(config.TABLES / "s10_penetration_runs.csv")
edges = np.linspace(runs["pos"].min(), runs["pos"].max() + 1, 6)

base = runs[(runs["share"] == 0) & runs["is_truck"]].copy()
base["gal_per_own_mi"] = base["gallons"] / ((base["x_end"] - base["x_start"]) / MILE)
base["where"] = pd.cut(base["pos"], edges, right=False)
print("1. Every truck's fuel per mile it drives, nobody absorbing, by place in the queue")
print("   (rising toward the back = waves grow as they pass through the vehicles ahead):")
print(base.groupby("where", observed=True)["gal_per_own_mi"].agg(["mean", "count"]).round(4).to_string())

pr = s10.paired_savings(runs)
pr = pr[(pr["share"] == 0.05) & pr["is_truck"]].copy()
pr["saved_per_own_mi"] = pr["d_gal"] / ((pr["x_end"] - pr["x_start"]) / MILE)
pr["where"] = pd.cut(pr["pos"], edges, right=False)
print("\n2. At 5% absorbing: fuel saved per mile each truck drives, absorbing vs not, by place in the queue:")
print(pr.groupby(["where", "adopter"], observed=True)["saved_per_own_mi"].agg(["mean", "count"])
      .round(4).to_string())