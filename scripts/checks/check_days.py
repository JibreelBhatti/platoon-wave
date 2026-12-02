"""Does the absorber's saving depend on which day's waves it drives through, or on the time step? (review 2.1-2.3, 3.2)

Every result in the paper uses one day, 9 July 2024, the day with the largest waves in the archive, and a 0.2 s
time step. This check reruns the fuel experiment (and optionally the reach experiment) on

    base    the base day, config.WAVEX.date
    median  the Tue-Thu, non-holiday day whose lane-1 amplitude is closest to the median of those days
    low     the Tue-Thu, non-holiday day with the smallest amplitude
    dt0.1   the base day again at a 0.1 s time step

with the same settings for all four (affine fuel model, human-driven vs always-on absorber, one seed per
leader), and prints the savings side by side. Truck-lane waves appear to be about 20% smaller than lane 1's
(paper Sec. 6.4), so the smaller-amplitude days also bracket the lane effect. Day picks are read from
results/tables/s0c_wavex_sweep.csv (s0c_wavex.py --sweep).

Run from the repo root:
    python3 -u scripts/checks/check_days.py                      # fuel experiment, 200 leaders a day (about 20-30 min)
    python3 -u scripts/checks/check_days.py --reach              # also the reach experiment, 100 leaders a day (hours)
    python3 -u scripts/checks/check_days.py --overnight          # fuel, reach (200 leaders) and penetration on every day
    python3 -u scripts/checks/check_days.py --summary-only       # reprint the table from saved outputs

Outputs: the scripts' own tables with the suffixes _<date>, _dt0.1 and _daycheck (base tables are never
overwritten), results/tables/check_days.csv and, with --penetration, check_days_penetration.csv.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import pandas as pd

from platoonwave import config

TAG = "daycheck"
MIDWEEK = ("Tue", "Wed", "Thu")


def pick_days() -> dict[str, str]:
    """Base, median-amplitude and lowest-amplitude Tue-Thu non-holiday days, from the sweep table."""
    sw = pd.read_csv(config.TABLES / "s0c_wavex_sweep.csv")
    wk = sw[sw["dow"].isin(MIDWEEK) & ~sw["holiday"].astype(bool)].dropna(subset=["amplitude_ms"])
    med = float(wk["amplitude_ms"].median())
    median_day = str(wk.loc[(wk["amplitude_ms"] - med).abs().idxmin(), "date"])
    low_day = str(wk.loc[wk["amplitude_ms"].idxmin(), "date"])
    return {"base": config.WAVEX.date, "median": median_day, "low": low_day}


def run(args: list[str]) -> None:
    cmd = [sys.executable, "-u", *args]
    print("\n$ " + " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)


def suffix(date: str, dt: float | None = None) -> str:
    return config.day_suffix(date) + (f"_dt{dt:g}" if dt is not None else "") + f"_{TAG}"


def summarize(days: dict[str, str], with_reach: bool) -> pd.DataFrame:
    sw = pd.read_csv(config.TABLES / "s0c_wavex_sweep.csv").set_index("date")
    cases = [(k, d, None) for k, d in days.items()] + [("dt0.1", days["base"], 0.1)]
    rows = []
    for name, date, dt in cases:
        sfx = suffix(date, dt)
        f = config.TABLES / f"s9_energy_summary_affine{sfx}.csv"
        if not f.exists():
            print(f"missing {f.name}; skipped")
            continue
        s = pd.read_csv(f).set_index("metric")
        row = {"case": name, "date": date, "dt_s": dt if dt is not None else 0.2,
               "amplitude_ms": float(sw.loc[date, "amplitude_ms"]) if date in sw.index else float("nan")}
        for metric, lab in (("lead_gal100", "lead"), ("trucks_gal100_coupled", "pair"), ("cars_gal100", "cars10")):
            row[f"{lab}_saved_gal100"] = -float(s.loc[metric, "d_absorber"])
            row[f"{lab}_ci"] = float(s.loc[metric, "d_absorber_ci"])
            row[f"{lab}_saved_pct"] = -float(s.loc[metric, "d_absorber_pct"])
        r = config.TABLES / f"s9c_reach_cumulative_noise0.2{sfx}.csv"
        if with_reach and r.exists():
            c = pd.read_csv(r).set_index("depth")
            row["public100_kg_mi"] = float(c.loc[100, "kg_per_platoon_mi"]) if 100 in c.index else float("nan")
            row["public100_ci"] = float(c.loc[100, "ci"]) if 100 in c.index else float("nan")
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out
    if len(out) and "base" in set(out["case"]):
        base = out.set_index("case").loc["base"]
        for col in [c for c in out.columns if c.endswith("_saved_gal100") or c == "public100_kg_mi"]:
            out[col.replace("_saved_gal100", "").replace("_kg_mi", "") + "_vs_base"] = out[col] / base[col]
    return out


def penetration_summary(days: dict[str, str]) -> pd.DataFrame:
    """Private advantage and value per absorber at low and high adoption, per day (s10_penetration.py)."""
    rows = []
    for name, date in days.items():
        f = config.TABLES / ("s10_penetration_summary.csv" if name == "base"
                             else f"s10_penetration_summary{config.day_suffix(date)}_{TAG}.csv")
        if not f.exists():
            print(f"missing {f.name}; skipped")
            continue
        s = pd.read_csv(f).set_index("share")
        lo, mid, hi = min(s.index), (0.5 if 0.5 in s.index else s.index[len(s) // 2]), max(s.index)
        rows.append({"case": name, "date": date,
                     f"advantage_pp_{lo:g}": float(s.loc[lo, "gap"]), f"advantage_pp_{mid:g}": float(s.loc[mid, "gap"]),
                     f"kg_per_absorber_{lo:g}": float(s.loc[lo, "kg_per_absorber"]),
                     f"kg_per_absorber_{hi:g}": float(s.loc[hi, "kg_per_absorber"]),
                     f"queue_kg_{hi:g}": float(s.loc[hi, "kg"]),
                     "substitutes": bool(s.loc[mid, "gap"] < s.loc[lo, "gap"])})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Savings on other days and at a smaller time step")
    ap.add_argument("--leaders", type=int, default=200, help="leaders per day in the fuel experiment")
    ap.add_argument("--reach", action="store_true", help="also run the reach experiment (slow)")
    ap.add_argument("--reach-leaders", type=int, default=100, help="leaders per day in the reach experiment")
    ap.add_argument("--penetration", action="store_true",
                    help="also the penetration experiment on the other days (slow; the base day's table is reused)")
    ap.add_argument("--pen-leaders", type=int, default=None, help="leaders per day in the penetration run (default all)")
    ap.add_argument("--overnight", action="store_true",
                    help="everything: --reach with 200 leaders and --penetration")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if args.overnight:
        args.reach, args.reach_leaders, args.penetration = True, 200, True

    days = pick_days()
    print("days: " + ", ".join(f"{k} {d}" for k, d in days.items()))
    if not args.summary_only:
        for k, d in days.items():
            if k != "base" and not config.leaders_path(d).exists():
                run(["scripts/s0c_wavex.py", "--date", d])
        common = ["--fuel", "affine", "--configs", "idm,absorber", "--seeds", "1", "--n-leaders", str(args.leaders),
                  "--tag", TAG]
        for d in days.values():
            run(["scripts/s9_energy.py", "--date", d, *common])
        run(["scripts/s9_energy.py", "--date", days["base"], "--dt", "0.1", *common])
        if args.reach:
            rc = ["--noise", "0.2", "--n-leaders", str(args.reach_leaders), "--tag", TAG]
            for d in days.values():
                run(["scripts/s9c_reach.py", "--date", d, *rc])
            run(["scripts/s9c_reach.py", "--date", days["base"], "--dt", "0.1", *rc])
        if args.penetration:
            for k, d in days.items():
                if k != "base":                 # the base day's s10_penetration_summary.csv is the paper's base run
                    run(["scripts/s10_penetration.py", "--date", d, "--tag", TAG,
                         *(["--n-leaders", str(args.pen_leaders)] if args.pen_leaders else [])])

    out = summarize(days, args.reach)
    out.to_csv(config.TABLES / "check_days.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 3):
        print("\nsavings of the always-on absorber vs a human-driven lead truck, affine fuel model, one seed;")
        print("gal per 100 miles (lead truck, the pair, ten cars behind), and kg CO2 per platoon-mile for the first")
        print("100 vehicles (reach); *_vs_base = ratio to the base day:")
        print(out.to_string(index=False))
        if args.penetration:
            pen = penetration_summary(days)
            pen.to_csv(config.TABLES / "check_days_penetration.csv", index=False)
            print("\npenetration (deterministic drivers, 100-vehicle queue): private advantage of an absorbing truck,")
            print("percentage points; kg CO2 per absorbing truck per mile of crossing; whole queue at full adoption:")
            print(pen.to_string(index=False))


if __name__ == "__main__":
    main()
