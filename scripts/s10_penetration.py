"""Experiment B (Block H, Q3): many absorbing trucks in one queue.

Run from the repo root (needs s0c_wavex.py outputs):
    python3 scripts/s10_penetration.py                       # base case: deterministic drivers, cut-ins on
    python3 scripts/s10_penetration.py --n-leaders 20        # quick look
    python3 scripts/s10_penetration.py --no-cutins           # without cut-ins
    python3 scripts/s10_penetration.py --noise 0.1           # noisy drivers, absorbing trucks included
    python3 scripts/s10_penetration.py --workers 1           # no parallelism (slower, easier to debug)
    python3 scripts/s10_penetration.py --date 2024-07-17     # another day's leaders and speed field; suffix _<date>

A queue of N_QUEUE vehicles (cars and trucks in the I-24 truck share) follows each virtual leader.
At adoption share a, a truck in the queue absorbs if its own uniform draw u_k < a, so the absorbers
at a smaller share are also absorbers at every larger one, and every share is compared with a = 0
(all human-driven) for the same leader, the same vehicles and the same driver noise.

The queue is simulated front to back in pieces: every truck on its own with
controller.simulate_absorber (with the absorber controller if it adopts, as an ordinary IDM truck
if not), and each run of cars between trucks with microsim.simulate_string. No vehicle reacts to
anything behind it, so this equals simulating the queue at once (tests check the pieces against the
whole and the two simulators against each other). The queue is cut into the same pieces at every
share, and adopting changes exactly one thing, the controller:
  * cut-ins: every truck faces the same cut-in process (rate rising with its gap), from its own
    random stream, adopting or not. (A truck inside a string would face none, while an absorbing
    truck would, which would penalize adopting.)
  * driver noise: drawn once per leader for the whole queue. By default the drivers are
    deterministic. With --noise every vehicle gets its noise, absorbing trucks included, so that
    adopting does not also remove the driver's own jitter. That jitter is costly in this fuel model
    (0.2 m/s^2 costs a steadily driven truck 20-30% of its fuel), so a truck that shed it would book
    a large saving that has nothing to do with waves. --quiet-absorbers shows that effect.
An absorbing truck is modelled on its own, without a coupled follower: in congestion drafting is worth 0.03 kg CO2 per
platoon-mile (Figure 3), so leaving it out changes nothing here.

Fuel is counted two ways (platoonwave.experiment): up to the end of the measured section, compared at
equal distance and equal speed (the base), and over the whole run including the made-up speed-up after
the crossing, compared at equal distance ("whole", the upper end of the range).

What it measures, per share a, paired with a = 0 (platoonwave.experiment):
    total     CO2 saved by the whole queue, per mile of the leader's crossing
    groups    the same, split into the absorbing trucks themselves, other (non-absorbing) trucks, cars
    per abs.  total divided by the number of absorbing trucks: how much each absorber is worth
    loop      % fuel saved by absorbing trucks and by non-absorbing trucks. Their difference is what a
              fleet gains by adopting at share a. If it rises with a, adoption reinforces itself
              (a tipping point is possible); if it falls, others' absorbers are a substitute for one's own.

Outputs (suffixes _noise<sigma>, _quiet, _nocut, _n<N>, _proportional, matching the flags)
    results/tables/s10_penetration_runs.csv      one row per leader x seed x share x vehicle (both counts)
    results/tables/s10_penetration_summary.csv   one row per share, fuel counted up to the section's end
    results/tables/s10_penetration_summary_whole.csv   the same, fuel counted over the whole run
    results/figures/s10_penetration.png          (section count)
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from platoonwave import config
from platoonwave.controller import CutinParams, simulate_absorber
from platoonwave.energy import (
    CAR_ENERGY, CAR_ENERGY_AFFINE, MILE, TRUCK_ENERGY, TRUCK_ENERGY_AFFINE, steady_gal_per_mile, trip_energy,
)
from platoonwave.experiment import (
    COUNTS, absorber_params, composition, count_columns, design_wave, equal_state_saving, extend_leader,
    section_fuel, vbar_with_extension,
)
from platoonwave.microsim import OUNoise, simulate_string
from platoonwave.wavex import build_field, mean_speed_lookup

DT = 0.2
N_QUEUE = 100                                   # [DECIDE] vehicles in the queue (Section 9 headline depth)
SHARES = (0.0, 0.05, 0.1, 0.25, 0.3, 0.5, 1.0)  # shares of trucks that absorb
NOISE_TAU = 2.0                                 # [ASSUMED] s, as in s9c_reach.py
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#6b6b6b"
INK, INK_2 = "#222222", "#6b6b6b"


@dataclass(frozen=True)
class Settings:
    n_queue: int
    truck_share: float
    sigma: float
    cutins: bool
    fuel: str
    shares: tuple[float, ...]
    quiet_absorbers: bool = False     # True: absorbing trucks drive without the drivers' noise
    date: str | None = None           # day of the leaders and the speed field (None: config.WAVEX.date)


# ---------------------------------------------------------------------------
# 1. One queue
# ---------------------------------------------------------------------------
def make_env(st: Settings, vbar_fn=None, amp_omega: tuple[float, float] | None = None) -> dict[str, Any]:
    """Everything a run needs that does not depend on the leader. vbar_fn and amp_omega override the data (tests)."""
    ab = config.ABSORBER
    amp, omega = amp_omega if amp_omega is not None else design_wave()
    if vbar_fn is None:
        vbar_fn = mean_speed_lookup(build_field(st.date or config.WAVEX.date), ab.vbar_window_s)   # same day as leaders
    affine = st.fuel == "affine"
    return {"cfg": absorber_params(amp, omega), "vbar": vbar_fn,
            "cut": CutinParams(rate_safe=ab.cutin_rate_safe, ell=ab.cutin_ell, t_ref=ab.t_min,
                               s_ref=config.TRUCK.s0) if st.cutins else None,
            "truck_e": TRUCK_ENERGY_AFFINE if affine else TRUCK_ENERGY,
            "car_e": CAR_ENERGY_AFFINE if affine else CAR_ENERGY}


def run_queue(et, ex, params, adopters, noise, cut_seeds, vbar, env, quiet_absorbers=False) -> list[tuple]:
    """(t, x, v, a) of every vehicle in the queue, front to back, simulated piece by piece.

    Each truck is its own piece (absorber controller if it adopts, IDM otherwise, cut-ins either way);
    each run of cars between trucks is one string. The pieces are the same at every share.
    """
    out: list[tuple] = []
    front_t, front_x, front_len = et, ex, 5.0          # the virtual leader, as in s9c_reach.py
    i, n = 0, len(params)
    while i < n:
        k_piece = len(np.arange(front_t[0], front_t[-1] + 1e-9, DT))   # the grid the next piece will build
        if params[i] is config.TRUCK:
            cut = env["cut"]
            own_noise = None if noise is None or (adopters[i] and quiet_absorbers) else noise[:k_piece, i]
            r = simulate_absorber(front_t, front_x, config.TRUCK, env["cfg"] if adopters[i] else None, cut,
                                  rng=np.random.default_rng(cut_seeds[i]) if cut is not None else None,
                                  dt=DT, record_every=1, lead_length=front_len, vbar_fn=vbar,
                                  noise_series=own_noise)
            out.append((r.t, r.x, r.v, r.a))
            front_t, front_x, front_len = r.t, r.x, config.TRUCK.length
            i += 1
        else:
            j = i
            while j < n and params[j] is not config.TRUCK:
                j += 1
            s = simulate_string(front_t, front_x, params[i:j], lead_length=front_len, dt=DT,
                                noise_series=None if noise is None else noise[:k_piece, i:j])
            out.extend((s.t, s.x[:, c], s.v[:, c], s.a[:, c]) for c in range(1, j - i + 1))
            front_t, front_x, front_len = s.t, s.x[:, -1], params[j - 1].length
            i = j
    return out


def simulate_leader(lid: int, seed: int, lt: np.ndarray, lx: np.ndarray, st: Settings,
                    env: dict[str, Any]) -> tuple[int, int, float, list[dict]]:
    """All shares for one leader and seed. Returns (lid, seed, crossing miles, rows)."""
    base = [config.SIM.base_seed, int(lid), seed]
    params = composition(st.n_queue, st.truck_share, np.random.default_rng(base + [7]))
    is_truck = np.array([p is config.TRUCK for p in params])
    u = np.random.default_rng(base + [13]).random(st.n_queue)          # each truck's adoption draw
    cut_seeds = [base + [17, k] for k in range(st.n_queue)]           # each truck's own cut-in stream
    # Run the queue on a clock that starts at 0. Each piece rebuilds its time grid with np.arange from the
    # end of the piece in front; at clock times of ~30,000 s the grid's rounding error grows past the
    # tolerance and a piece can lose its last step. From 0 the grid is exact. The WaveX lookup is shifted back.
    t_off = float(lt[0])
    et, ex = extend_leader(lt - t_off, lx, st.n_queue)

    def vbar_data(t: float, x: float) -> float:
        return env["vbar"](t + t_off, x)

    vbar = vbar_with_extension(vbar_data, et, ex, float(lt[-1] - t_off), config.ABSORBER.vbar_window_s)
    noise = None
    if st.sigma > 0:
        steps = len(np.arange(et[0], et[-1] + 1e-9, DT))
        gen = OUNoise(st.n_queue, st.sigma, NOISE_TAU, DT, np.random.default_rng(base + [11]))
        noise = np.array([gen.step() for _ in range(steps)])

    x_end = float(lx[-1])                                             # end of the measured section
    rows = []
    for share in st.shares:
        adopters = is_truck & (u < share)
        for k, (t, x, v, a) in enumerate(run_queue(et, ex, params, adopters, noise, cut_seeds, vbar, env,
                                                   st.quiet_absorbers)):
            veh = env["truck_e"] if is_truck[k] else env["car_e"]
            e = trip_energy(v, a, DT, veh)
            rows.append({"leader_id": lid, "seed": seed, "share": share, "pos": k + 1,
                         "is_truck": bool(is_truck[k]), "adopter": bool(adopters[k]),
                         "gallons": e["gallons"], "x_start": float(x[0]), "x_end": float(x[-1]),
                         "ss_gal_per_mi": steady_gal_per_mile(veh, max(float(v[-1]), 0.5)),
                         "kg_per_gal": veh.kg_co2_per_gal, **section_fuel(x, v, a, DT, veh, x_end)})
    return lid, seed, (lx[-1] - lx[0]) / MILE, rows


_ENV: dict[str, Any] = {}


def _init_worker(st: Settings) -> None:
    _ENV.update(make_env(st))
    _ENV["st"] = st


def _job(args: tuple) -> tuple[int, int, float, list[dict]]:
    lid, seed, lt, lx = args
    return simulate_leader(lid, seed, lt, lx, _ENV["st"], _ENV)


# ---------------------------------------------------------------------------
# 2. Summary
# ---------------------------------------------------------------------------
def ci95(x: pd.Series) -> float:
    x = x.dropna()
    return float(1.96 * x.std() / np.sqrt(len(x))) if len(x) > 1 else np.nan


def paired_savings(runs: pd.DataFrame, count: str = "whole") -> pd.DataFrame:
    """Each vehicle's saving at every share > 0 against the same vehicle at share 0.

    count "section": fuel up to the end of the measured section, at equal distance and speed (the base case);
    "whole": over the whole run, at equal distance (the default, so the run tables of older versions still work).
    """
    c = count_columns(count)
    dist = runs["x_end"] - runs["x_start"] if c["dist"] is None else runs[c["dist"]]
    ke = 0.0 if c["ke"] is None else runs[c["ke"]]
    runs = runs.assign(g=runs[c["gallons"]], dist=dist, ss=runs[c["ss"]], ke=ke)
    key = ["leader_id", "seed", "pos"]
    base = runs.loc[runs["share"] == 0, key + ["g", "dist", "ke"]]
    other = runs[runs["share"] > 0].merge(base, on=key, how="left", suffixes=("", "_0"))
    other["d_gal"] = equal_state_saving(other["g_0"], other["dist_0"], other["ke_0"], other["g"], other["dist"],
                                        other["ke"], other["ss"])
    other["d_kg"] = other["d_gal"] * other["kg_per_gal"]
    other["d_pct"] = 100 * other["d_gal"] / other["g_0"]
    other["group"] = np.where(other["adopter"], "absorbing trucks",
                              np.where(other["is_truck"], "other trucks", "cars"))
    return other


def summarize(pr: pd.DataFrame, seg_miles: dict[int, float]) -> pd.DataFrame:
    """One row per share: totals, group split, per-absorber value and the adoption-loop gap, 95% across leaders."""
    run_key = ["leader_id", "seed", "share"]
    per_run = pr.groupby(run_key).agg(kg=("d_kg", "sum"), n_abs=("adopter", "sum"))
    by_group = pr.groupby(run_key + ["group"]).agg(kg=("d_kg", "sum"), pct=("d_pct", "mean")).unstack("group")
    for g, short in (("absorbing trucks", "abs"), ("other trucks", "other"), ("cars", "cars")):
        has = ("kg", g) in by_group.columns
        per_run[f"kg_{short}"] = by_group[("kg", g)].fillna(0.0) if has else 0.0
        per_run[f"pct_{short}"] = by_group[("pct", g)] if has else np.nan      # NaN: nobody in this group
    per_run = per_run.reset_index()
    miles = per_run["leader_id"].map(seg_miles)
    for c in ("kg", "kg_abs", "kg_other", "kg_cars"):
        per_run[c] = per_run[c] / miles                                  # per mile of the crossing
    per_run["gap"] = per_run["pct_abs"] - per_run["pct_other"]           # what adopting is worth at this share
    #                                                                    (NaN at share 1: no other trucks left)

    per_leader = per_run.groupby(["leader_id", "share"]).mean(numeric_only=True).reset_index()
    rows = []
    rng = np.random.default_rng(0)
    for share in sorted(per_leader["share"].unique()):
        d = per_leader[per_leader["share"] == share]
        row: dict[str, float] = {"share": float(share), "n_absorbing": d["n_abs"].mean()}
        for c in ("kg", "kg_abs", "kg_other", "kg_cars", "pct_abs", "pct_other", "pct_cars", "gap"):
            row[c], row[f"{c}_ci"] = d[c].mean(), ci95(d[c])
        with np.errstate(invalid="ignore", divide="ignore"):         # a resample can hold no absorber
            boot = [d["kg"].iloc[ix].mean() / d["n_abs"].iloc[ix].mean()   # per absorber: ratio of means
                    for ix in rng.integers(0, len(d), (1000, len(d)))]
        row["kg_per_absorber"] = d["kg"].mean() / d["n_abs"].mean()
        row["kg_per_absorber_ci"] = 1.96 * float(np.nanstd(boot))
        rows.append(row)
    return pd.DataFrame(rows)


def advantage_by_leader(pr: pd.DataFrame, seg_miles: dict[int, float]) -> pd.Series:
    """Private advantage in gal per mile of crossing, each leader weighted equally (as check_s10_section.py).

    For comparison only: the adoption model uses the summary's ratio of totals (adoption.curves_from_tables),
    which weights every truck equally. Leaders with no absorbing or no other truck at a share are left out.
    """
    t = pr[pr["is_truck"]].assign(g=lambda d: d["d_gal"] / d["leader_id"].map(seg_miles))
    per = t.groupby(["share", "leader_id", "adopter"])["g"].mean().unstack("adopter").dropna()
    return (per[True] - per[False]).groupby("share").mean()


# ---------------------------------------------------------------------------
# 3. Figure
# ---------------------------------------------------------------------------
def figure(sm: pd.DataFrame, note: str, path) -> None:
    x = 100 * sm["share"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))

    ax = axes[0]                                         # (a) total saving and who gets it
    for c, col, lab in (("kg", INK, "whole queue"), ("kg_abs", BLUE, "absorbing trucks"),
                        ("kg_other", GRAY, "other trucks"), ("kg_cars", ORANGE, "cars")):
        y = sm[c].where(sm["pct_other"].notna()) if c == "kg_other" else sm[c]   # none left at share 1
        ax.fill_between(x, y - sm[f"{c}_ci"], y + sm[f"{c}_ci"], color=col, alpha=0.12, lw=0)
        ax.plot(x, y, color=col, lw=2, marker="o", ms=4, label=lab)
    ax.set_ylabel("kg CO$_2$ saved per mile of crossing", color=INK)
    ax.set_title("(a) Saving by the whole queue", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]                                         # (b) value of each absorber
    ax.fill_between(x, sm["kg_per_absorber"] - sm["kg_per_absorber_ci"],
                    sm["kg_per_absorber"] + sm["kg_per_absorber_ci"], color=INK, alpha=0.12, lw=0)
    ax.plot(x, sm["kg_per_absorber"], color=INK, lw=2, marker="o", ms=4)
    ax.set_ylabel("kg CO$_2$ per mile of crossing, per absorbing truck", color=INK)
    ax.set_title("(b) Saving per absorbing truck", fontsize=10, color=INK, loc="left")

    ax = axes[2]                                         # (c) the adoption loop
    for c, col, lab in (("pct_abs", BLUE, "absorbing trucks"), ("pct_other", GRAY, "other trucks"),
                        ("pct_cars", ORANGE, "cars")):
        ax.fill_between(x, sm[c] - sm[f"{c}_ci"], sm[c] + sm[f"{c}_ci"], color=col, alpha=0.12, lw=0)
        ax.plot(x, sm[c], color=col, lw=2, marker="o", ms=4, label=lab)
    ax.set_ylabel("fuel saved by each vehicle (%)", color=INK)
    ax.set_title("(c) Who gains, as adoption grows", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xlabel("share of trucks absorbing (%)", color=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK_2, labelsize=8.5)
        ax.grid(color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle(f"Many absorbing trucks in one queue ({note})", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Many absorbing trucks in one queue (Experiment B)")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--n-leaders", type=int, default=None)
    ap.add_argument("--n-queue", type=int, default=N_QUEUE)
    ap.add_argument("--noise", type=float, default=0.0,
                    help="driver acceleration noise, m/s^2, for every vehicle (default 0: deterministic)")
    ap.add_argument("--quiet-absorbers", action="store_true",
                    help="absorbing trucks drive without the noise (shows what shedding jitter alone is worth)")
    ap.add_argument("--no-cutins", action="store_true")
    ap.add_argument("--fuel", choices=["proportional", "affine"], default="affine")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--date", default=None, help="day of leaders and speed field (default: config.WAVEX.date)")
    ap.add_argument("--tag", default="", help="extra output suffix, so a check run never overwrites a base table")
    args = ap.parse_args()
    st = Settings(n_queue=args.n_queue, truck_share=config.TRUCK_SHARE, sigma=args.noise,
                  cutins=not args.no_cutins, fuel=args.fuel, shares=SHARES, quiet_absorbers=args.quiet_absorbers,
                  date=args.date)
    sfx = ("" if args.fuel == "affine" else "_proportional") + (f"_noise{args.noise:g}" if args.noise > 0 else "") \
        + ("_quiet" if args.quiet_absorbers else "") + ("_nocut" if args.no_cutins else "") \
        + ("" if args.n_queue == N_QUEUE else f"_n{args.n_queue}") + config.day_suffix(args.date) \
        + (f"_{args.tag}" if args.tag else "")

    leaders = pd.read_parquet(config.leaders_path(args.date))
    ids = sorted(leaders["leader_id"].unique())[: args.n_leaders]
    jobs = []
    for lid in ids:
        L = leaders[leaders["leader_id"] == lid]
        jobs += [(int(lid), s, L["t"].to_numpy(), L["x"].to_numpy()) for s in range(args.seeds)]
    print(f"{len(jobs)} queues of {st.n_queue} vehicles, shares {list(SHARES)}, noise {st.sigma:g} m/s^2, "
          f"cut-ins {'on' if st.cutins else 'off'}, day {args.date or config.WAVEX.date}, {args.workers} worker(s)")

    results, t0 = [], time.time()
    if args.workers == 1:
        env = make_env(st)
        for k, (lid, seed, lt, lx) in enumerate(jobs, 1):
            results.append(simulate_leader(lid, seed, lt, lx, st, env))
            if k in (1, 5) or k % 20 == 0:
                print(f"  {k}/{len(jobs)} done, about {(time.time() - t0) / k * (len(jobs) - k) / 60:.0f} min left")
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(st,)) as pool:
            futures = [pool.submit(_job, job) for job in jobs]
            for k, f in enumerate(as_completed(futures), 1):
                results.append(f.result())
                if k in (args.workers, 2 * args.workers) or k % 20 == 0:
                    print(f"  {k}/{len(jobs)} done, about {(time.time() - t0) / k * (len(jobs) - k) / 60:.0f} min left")

    seg_miles = {lid: miles for lid, _, miles, _ in results}
    runs = pd.DataFrame([r for *_, rows in results for r in rows])
    config.TABLES.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    runs.to_csv(config.TABLES / f"s10_penetration_runs{sfx}.csv", index=False)
    pairs = {c: paired_savings(runs, c) for c in COUNTS}
    sms = {c: summarize(pairs[c], seg_miles) for c in COUNTS}
    sm = sms["section"]
    sm.to_csv(config.TABLES / f"s10_penetration_summary{sfx}.csv", index=False)
    sms["whole"].to_csv(config.TABLES / f"s10_penetration_summary{sfx}_whole.csv", index=False)
    drivers = "deterministic" if st.sigma == 0 else f"noise {st.sigma:g} m/s²" + (", quiet absorbers" if
                                                                                    st.quiet_absorbers else "")
    note = f"{drivers}, cut-ins {'on' if st.cutins else 'off'}, {st.n_queue} vehicles, {args.fuel} fuel model"
    figure(sm, note, config.FIGURES / f"s10_penetration{sfx}.png")

    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")
    cols = ["share", "n_absorbing", "kg", "kg_ci", "kg_abs", "kg_other", "kg_cars", "kg_per_absorber",
            "kg_per_absorber_ci", "pct_abs", "pct_other", "pct_cars", "gap", "gap_ci"]
    with pd.option_context("display.width", 200):
        for c in COUNTS:
            what = "up to the end of the section (base)" if c == "section" else "over the whole run"
            print(f"\nfuel counted {what}:")
            print(sms[c][cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # The adoption model's input, both counts, and the same with every leader weighted equally
    kg_per_gal = (TRUCK_ENERGY_AFFINE if st.fuel == "affine" else TRUCK_ENERGY).kg_co2_per_gal
    adv = pd.DataFrame({"share": sm["share"]})
    for c in COUNTS:
        d = sms[c]
        n_trucks = float(d["n_absorbing"].iloc[-1]) / float(d["share"].iloc[-1])
        n_other = n_trucks - d["n_absorbing"]
        with np.errstate(divide="ignore", invalid="ignore"):
            adv[f"{c}: per truck"] = ((d["kg_abs"] / d["n_absorbing"] - d["kg_other"] / n_other)
                                      / kg_per_gal).where(n_other > 0.5).to_numpy()
        adv[f"{c}: per leader"] = adv["share"].map(advantage_by_leader(pairs[c], seg_miles))
    ke = pairs["section"].assign(k=lambda d: (d["ke"] - d["ke_0"]) / d["leader_id"].map(seg_miles))
    ke = ke[ke["is_truck"]].groupby(["share", "adopter"])["k"].mean().reset_index()
    for flag, who in ((True, "absorbers"), (False, "others")):
        part = ke[ke["adopter"] == flag]
        adv[f"section: kinetic term, {who}"] = adv["share"].map(dict(zip(part["share"], part["k"])))
    print("\nprivate advantage, gal per mile of crossing (per truck = the adoption model's input; per leader = "
          "check_s10_section.py's average; kinetic term = part of the section saving from the speed at the cut):")
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(adv.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()