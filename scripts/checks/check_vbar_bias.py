"""Diagnostic for the Block J speed-source runs (paper Sec. 13): how does each mean-speed source compare
with the speed of the traffic directly ahead of the truck?

The absorber steers toward a mean speed. If a source reads systematically slower than the lane the
truck is actually in (the virtual leaders come from lane 1, an HOV lane), the absorber drifts back,
and its gap control has to keep pulling it forward. This script follows each virtual leader along its
own crossing and compares, second by second:
    own      the trailing 180-s mean of the leader's own speed (what the "own" run uses)
    ideal    the trailing mean of the WaveX speed field at the leader's position (the base run)
    posted   the same, rounded to 10 mph and clipped to 30-70 mph
    rds      the detector stations, interpolated to the leader's position
Reports, per source, the mean difference from "own" (mph; negative = the source reads slower than
the lane), its spread across leaders, and the correlation of the two over time. It also reports how
much each source moves: the standard deviation of the target over the crossing and its mean rate of
change. The absorber steers toward the target, so a target that moves more asks the truck to change
speed more.

Run from the repo root (reads the same inputs as s9_energy.py; writes nothing; about a minute):
    python3 scripts/checks/check_vbar_bias.py
"""
from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pandas as pd

from platoonwave import config
from platoonwave.controller import trailing_mean
from platoonwave.wavex import build_field

_spec = importlib.util.spec_from_file_location("s9_energy", "scripts/s9_energy.py")
s9 = importlib.util.module_from_spec(_spec)
sys.modules["s9_energy"] = s9
_spec.loader.exec_module(s9)

MPH = config.MPH_TO_MS
DT = 1.0


def main() -> None:
    window = config.ABSORBER.vbar_window_s
    field = build_field(config.WAVEX.date)
    sources = {name: s9.make_vbar(name, field, window) for name in ("ideal", "posted", "rds")}
    leaders = pd.read_parquet(config.DATA_PROCESSED / "virtual_leaders.parquet")
    rows = []
    for lid, L in leaders.groupby("leader_id"):
        lt, lx = L["t"].to_numpy(), L["x"].to_numpy()
        t = np.arange(lt[0], lt[-1] + 1e-9, DT)
        x = np.interp(t, lt, lx)
        own = trailing_mean(np.gradient(x, DT), DT, window)
        row = {"leader_id": lid, "own_mph": own.mean() / MPH, "own_std": own.std() / MPH,
               "own_rate": np.abs(np.diff(own)).mean() / DT / MPH * 60}
        for name, fn in sources.items():
            v = np.array([fn(float(tk), float(xk)) for tk, xk in zip(t, x)])
            d = v - own
            row[f"{name}_minus_own_mph"] = d.mean() / MPH
            row[f"{name}_corr"] = float(np.corrcoef(v, own)[0, 1]) if v.std() > 0 and own.std() > 0 else np.nan
            row[f"{name}_std"] = v.std() / MPH
            row[f"{name}_rate"] = np.abs(np.diff(v)).mean() / DT / MPH * 60
        rows.append(row)
    df = pd.DataFrame(rows)
    print(f"{len(df)} leaders; lane-1 trailing mean speed along the crossing: {df['own_mph'].mean():.1f} mph "
          f"(leader average)\n")
    out = [{"source": "own", "target std (mph)": df["own_std"].mean(),
            "target change (mph/min)": df["own_rate"].mean()}]
    for name in sources:
        d = df[f"{name}_minus_own_mph"]
        out.append({"source": name, "mean diff vs own (mph)": d.mean(),
                    "+-95%": 1.96 * d.std() / np.sqrt(len(d)), "leaders reading slower": (d < 0).mean(),
                    "median corr over time": df[f"{name}_corr"].median(),
                    "target std (mph)": df[f"{name}_std"].mean(),
                    "target change (mph/min)": df[f"{name}_rate"].mean()})
    with pd.option_context("display.width", 200):
        print(pd.DataFrame(out).round(3).to_string(index=False))


if __name__ == "__main__":
    main()