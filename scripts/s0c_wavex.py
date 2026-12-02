"""
WaveX speed field -> Figure 1, wave statistics, virtual leaders.

Run from the repo root:
    python3 scripts/s0c_wavex.py                 # uses WAVEX.date from config.py
    python3 scripts/s0c_wavex.py --date 2024-07-09 --n-leaders 200 --seed 0

Outputs (for a day other than WAVEX.date every name gets the suffix _<date>, so the base day's
figure, table and leaders are never overwritten; see config.leaders_path)
    results/figures/s0c_wavex_timespace.png      Figure 1: time-space diagram with three example virtual leaders
    results/tables/s0c_wavex_wave_stats.csv      amplitude, period, wave speed, congestion share, filled/hole fractions
    data/processed/virtual_leaders.parquet       long format: leader_id, t, x, v (SI units), needs pyarrow
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from platoonwave.config import DATA_PROCESSED, REPO_ROOT, WAVEX, day_suffix, leaders_path
from platoonwave.wavex import build_field, list_dates, virtual_leaders, wave_stats

FIG_DIR = REPO_ROOT / "results" / "figures"
TAB_DIR = REPO_ROOT / "results" / "tables"
MS_TO_MPH = 1 / 0.44704
HOLIDAYS = {"2024-05-27", "2024-06-19", "2024-07-04"}      # Memorial Day, Juneteenth, July 4


def sweep() -> None:
    """Wave statistics for every day found, one row each. Flags weekday/holiday instead of dropping rows."""
    rows = []
    for d in list_dates():
        f = build_field(d, auto_trim=True)
        s = wave_stats(f)
        rows.append({
            "date": d, "dow": pd.Timestamp(d).day_name()[:3], "holiday": d in HOLIDAYS,
            "n_usable": f.n_x, "frac_filled": f.frac_filled, "frac_hole": f.frac_hole,
            "amplitude_ms": s.amplitude_ms, "period_s": s.period_s, "omega_rad_s": s.omega,
            "wave_speed_mph": s.wave_speed_mph, "frac_congested": s.frac_congested,
            "A_over_omega_m": s.amplitude_ms / s.omega,
        })
        print(f"{d} {rows[-1]['dow']}  A={s.amplitude_ms:.2f} m/s  T={s.period_s / 60:.1f} min  c={s.wave_speed_mph:.1f} mph")
    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / "s0c_wavex_sweep.csv", index=False)
    wk = df[df["dow"].isin(["Tue", "Wed", "Thu"]) & ~df["holiday"]]
    print(f"\nTue-Thu, non-holiday ({len(wk)} days): median / 10th-90th percentile")
    for c in ("amplitude_ms", "period_s", "wave_speed_mph", "A_over_omega_m"):
        q = wk[c].quantile([0.1, 0.5, 0.9])
        print(f"  {c:16s} {q[0.5]:8.2f}   ({q[0.1]:.2f} - {q[0.9]:.2f})   [{wk[c].notna().sum()} of {len(wk)} days]")


def main() -> None:
    ap = argparse.ArgumentParser(description="WaveX speed field: figure, statistics, virtual leaders")
    ap.add_argument("--date", default=WAVEX.date)
    ap.add_argument("--n-leaders", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep", action="store_true", help="statistics for every day found; skips the figure and leaders")
    args = ap.parse_args()

    for d in (FIG_DIR, TAB_DIR, DATA_PROCESSED):
        d.mkdir(parents=True, exist_ok=True)

    if args.sweep:
        sweep()
        return

    sfx = day_suffix(args.date)

    # 1. load, orient, trim, fill short gaps
    field = build_field(args.date)
    print(f"{field.date}: {field.n_t} rows x {field.n_x} cols, "
          f"{100 * field.frac_filled:.1f}% filled, {100 * field.frac_hole:.1f}% still missing")

    # 2. wave statistics
    s = wave_stats(field)
    a_over_w = s.amplitude_ms / s.omega
    print(f"fluctuation std  {s.amplitude_ms:.2f} m/s ({s.amplitude_ms * MS_TO_MPH:.1f} mph)")
    print(f"period           {s.period_s / 60:.1f} min (omega = {s.omega:.4f} rad/s)")
    print(f"wave speed       {s.wave_speed_ms:.2f} m/s ({s.wave_speed_mph:.1f} mph), literature ~12.5 mph")
    print(f"A/omega          {a_over_w:.0f} m of gap swing to absorb a wave of this size")
    print(f"congested share  {100 * s.frac_congested:.0f}% of entries below 30 mph")
    pd.DataFrame([{
        "date": field.date,
        "amplitude_ms": s.amplitude_ms,
        "period_s": s.period_s,
        "omega_rad_s": s.omega,
        "wave_speed_ms": s.wave_speed_ms,
        "wave_speed_mph": s.wave_speed_mph,
        "A_over_omega_m": a_over_w,
        "frac_congested": s.frac_congested,
        "frac_filled": field.frac_filled,
        "frac_hole": field.frac_hole,
    }]).to_csv(TAB_DIR / f"s0c_wavex_wave_stats{sfx}.csv", index=False)

    # 3. virtual leaders
    leaders = virtual_leaders(field, args.n_leaders, seed=args.seed)
    print(f"{len(leaders)} virtual leaders kept ({leaders[-1]['skipped']} candidates skipped), "
          f"durations {min(L['t'][-1] - L['t'][0] for L in leaders):.0f}-"
          f"{max(L['t'][-1] - L['t'][0] for L in leaders):.0f} s")
    pd.concat(
        [pd.DataFrame({"leader_id": i, "t": L["t"], "x": L["x"], "v": L["v"]}) for i, L in enumerate(leaders)],
        ignore_index=True,
    ).to_parquet(leaders_path(args.date), index=False)

    # 4. Figure 1: time-space diagram, traffic flows left to right
    fig, ax = plt.subplots(figsize=(10, 5))
    t_min = field.n_t * field.dt_s / 60
    x_km = field.n_x * field.dx_m / 1000
    img = ax.imshow(field.v * MS_TO_MPH, aspect="auto", cmap="Blues_r", vmin=0, vmax=80,
                    extent=(0, x_km, t_min, 0), interpolation="nearest")
    ax.set_facecolor("0.85")                                   # gray = still missing after gap fill
    for k, L in enumerate(leaders[:3]):
        ax.plot(L["x"] / 1000, L["t"] / 60, color="#f47230", lw=1.6,
                label="example virtual leaders" if k == 0 else None)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    ax.set_xlabel("distance along road (km), traffic flows left to right")
    ax.set_ylabel("time (min)")
    fig.colorbar(img, ax=ax, label="speed (mph)", pad=0.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"s0c_wavex_timespace{sfx}.png", dpi=200)
    print(f"wrote figure, table, and {leaders_path(args.date).name}")


if __name__ == "__main__":
    main()