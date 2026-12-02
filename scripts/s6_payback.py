"""
Payback maps and threshold tables.

At every combination of equipment cost K and effective uptime u_eff, compute
the simple payback period (paper Eq. payback)

    P(K, u_eff) = K / (Phi * u_eff - R)        infinite if Phi * u_eff <= R

and color the plane by it. A fleet that requires payback within P_req years
buys wherever P <= P_req, so each labeled contour is the payback threshold
u*_pay for one P_req. Two contours carry the paper's thresholds:

    P = P_req (1.5 yr)   the base fleet requirement, u*_pay
    P = P_crit (4.1 yr)  lifetime break-even, u*  (payback at NPV = 0 equals P_crit)

Outputs
-------
results/figures/s6_payback_map.png           base case
results/figures/s6_payback_map_savings.png   same map at three savings rates
results/tables/s6_payback_thresholds.csv     u*_pay for each P_req, savings rate and K
results/tables/s6_payback_summary.csv        every threshold, one row per case, at base K
results/tables/s6_payback_macros.tex         LaTeX macros for the paper's base-case numbers

The driver incentive is paid per physical coupled mile, so the reference saving is
Phi(kappa) = delta_ref*f_ref*M - c*M/kappa (economics.reference_savings_net). kappa is the
speed factor of the coupled miles: by default the simulated value behind a human-driven
lead truck in congestion, u_eff / u from results/tables/s8_uptime_summary.csv (about 0.87),
the lowest the simulations give and so the conservative choice.

Usage
-----
python scripts/s6_payback.py                  # incentive charged per coupled mile, kappa from s8 (base)
python scripts/s6_payback.py --smoothing      # with the absorber's smoothing saving
python scripts/s6_payback.py --kappa 1.0      # every coupled mile at v_ref (the earlier netting)
python scripts/s6_payback.py --gross          # ignore the per-coupled-mile driver incentive
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")  # write files only; no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.patheffects as pe
from matplotlib.colors import BoundaryNorm, ListedColormap

from platoonwave import config
from platoonwave import economics as ec

# Payback requirements to draw as contours (years). P_crit is added at run time.
P_LEVELS = [0.8, 1.0, 1.5, 2.0, 3.0]

# One blue ramp, darkest = fastest payback. The last color is for "pays back,
# but loses money over the equipment's life" (P > P_crit).
RAMP = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#e3edf8"]
NEVER = "#d9d9d9"            # savings never exceed recurring costs
BLUE_LINE, ORANGE = "#0e3d7e", "#f47230"
INK, INK_2 = "#191919", "#666666"


# ---------------------------------------------------------------------------
# 1. Inputs for one case
# ---------------------------------------------------------------------------
SMOOTHING = False   # set from the command line; when True, R is the net recurring cost R - S_sm
KAPPA = 1.0         # speed factor of the coupled miles; set in main (default: from s8)


def speed_factor_from_s8() -> float:
    """kappa = u_eff / u behind a human-driven lead truck, from s8_uptime.py's summary  [SIM s8]."""
    path = config.TABLES / "s8_uptime_summary.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run scripts/s8_uptime.py, or pass --kappa")
    row = pd.read_csv(path).iloc[0]
    return float(row["u_eff_idm"] / row["u_idm"])


def case_inputs(econ: config.Economics, net: bool) -> tuple[float, float, float]:
    """Phi, R and P_crit for one parameter set (the K-independent parts)."""
    t = ec.thresholds_from_config(econ, net_of_coupled_mile_cost=net, include_smoothing=SMOOTHING, kappa=KAPPA)
    return t.phi, t.r, t.p_crit


# ---------------------------------------------------------------------------
# 2. Payback over the (K, u_eff) plane
# ---------------------------------------------------------------------------
def payback_surface(k: np.ndarray, u: np.ndarray, phi: float, r: float) -> np.ndarray:
    """P[j, i] = payback at u[j], k[i]; NaN where it never pays back.

    Same formula as economics.payback_years, written with arrays so the whole
    plane is computed at once.
    """
    kk, uu = np.meshgrid(k, u)
    net = phi * uu - r
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(net > 0, kk / net, np.nan)
    return p


# ---------------------------------------------------------------------------
# 3. Drawing one map
# ---------------------------------------------------------------------------
def draw_map(ax, k, u, phi, r, p_crit, p_req, title=None, label_lines=True, ticks=None):
    levels = [0.0, *P_LEVELS, p_crit, 1e9]          # color bin edges, in years
    cmap = ListedColormap(RAMP)
    norm = BoundaryNorm(levels, cmap.N)
    p = payback_surface(k, u, phi, r)

    ax.set_facecolor(NEVER)                          # NaN cells show this
    cf = ax.contourf(k, u, p, levels=levels, cmap=cmap, norm=norm)

    # Thin white lines between bands, labeled in years.
    thin = [lv for lv in P_LEVELS if lv != p_req]
    cs = ax.contour(k, u, p, levels=thin, colors="white", linewidths=0.8)
    if label_lines:
        ax.clabel(cs, fmt=lambda v: f"{v:g} yr", fontsize=7.5, inline_spacing=3)

    # The two thresholds from the paper, drawn heavier.
    halo = [pe.Stroke(linewidth=4.2, foreground="white"), pe.Normal()]  # visible on any band
    for lv, col in ((p_req, BLUE_LINE), (p_crit, ORANGE)):
        c = ax.contour(k, u, p, levels=[lv], colors=col, linewidths=2.2)
        c.set(path_effects=halo)

    ax.set_xlim(k[0], k[-1])
    ax.set_ylim(0, 1)
    ticks = ticks if ticks is not None else [k[0], 1500, 2000, 2500, k[-1]]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"${t:,.0f}" for t in ticks])
    ax.tick_params(colors=INK_2, labelsize=8)
    if title:
        ax.set_title(title, fontsize=9.5, color=INK)
    return cf


def colorbar(fig, cf, axes, p_crit):
    cb = fig.colorbar(cf, ax=axes, ticks=[0.0, *P_LEVELS, p_crit], fraction=0.04, pad=0.02)
    cb.ax.set_yticklabels(["0", *[f"{v:g}" for v in P_LEVELS], f"{p_crit:.1f}"], fontsize=8)
    cb.ax.set_ylim(0, p_crit + 0.9)   # stop the bar shortly after P_crit
    cb.set_label("Simple payback (years)", fontsize=8.5, color=INK)
    cb.ax.tick_params(colors=INK_2)
    cb.outline.set_visible(False)
    return cb


def key_lines(ax, p_req, p_crit, show_never=True, anchor=(0.5, -0.16), ghost=False):
    """Legend for the two heavy lines and, when it exists, the grey region.

    anchor places the legend's top centre in ax's axes coordinates.
    ghost adds an entry for the dashed without-smoothing lines (Figure C).
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [
        Line2D([], [], color=BLUE_LINE, lw=2.2,
               label=f"payback = {p_req:g} yr: base fleet requirement, u*_pay"),
        Line2D([], [], color=ORANGE, lw=2.2,
               label=f"payback = {p_crit:.1f} yr: lifetime break-even (NPV = 0), u*"),
        Patch(facecolor=RAMP[-1], label=f"pays back after {p_crit:.1f} yr: loses money over its life"),
    ]
    if show_never:                                   # grey exists only when R (net) > 0
        handles.append(Patch(facecolor=NEVER, label="savings never exceed running costs"))
    if ghost:
        handles.append(Line2D([], [], color=INK_2, lw=1.2, ls="--",
                              label="dashed: the same two lines without smoothing"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=anchor, ncol=2,
              fontsize=7.5, frameon=False)  # below the plot, so no contour is hidden


def ghost_lines(ax, k, u, phi, r, p_req, p_crit) -> None:
    """Dashed copies of the two threshold lines for another parameter set (e.g. without smoothing)."""
    p = payback_surface(k, u, phi, r)
    for lv, col in ((p_req, BLUE_LINE), (p_crit, ORANGE)):
        ax.contour(k, u, p, levels=[lv], colors=col, linewidths=1.2, linestyles="--")


def compare_figure(base, k, u, net) -> None:
    """Figure C: the base-case map without and with the smoothing saving, side by side.

    The right panel repeats the left panel's two threshold lines dashed, so the
    downward shift caused by smoothing is visible without comparing across panels.
    """
    t0 = ec.thresholds_from_config(base, net_of_coupled_mile_cost=net, include_smoothing=False, kappa=KAPPA)
    t1 = ec.thresholds_from_config(base, net_of_coupled_mile_cost=net, include_smoothing=True, kappa=KAPPA)
    p_req = base.payback_required_yr
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    draw_map(axes[0], k, u, t0.phi, t0.r, t0.p_crit, p_req, title="Coupling savings only",
             ticks=[k[0], 2000, k[-1]])
    cf = draw_map(axes[1], k, u, t1.phi, t1.r, t1.p_crit, p_req,
                  title=f"Plus smoothing ({base.congested_share:.0%} of miles congested)",
                  ticks=[k[0], 2000, k[-1]])
    ghost_lines(axes[1], k, u, t0.phi, t0.r, p_req, t0.p_crit)   # the left panel's lines, dashed
    axes[0].set_ylabel("Effective uptime, u_eff = u·κ", color=INK)
    for ax in axes:
        ax.set_xlabel("Equipment cost per truck, K", color=INK)
    colorbar(fig, cf, list(axes), t1.p_crit)
    key_lines(axes[0], p_req, t1.p_crit, show_never=t0.r > 0, anchor=(1.03, -0.17), ghost=True)
    fig.savefig(config.FIGURES / "s6_payback_compare.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Tables
# ---------------------------------------------------------------------------
def threshold_table(cases: dict[str, config.Economics], k_values, net) -> pd.DataFrame:
    """u*_pay for every payback requirement, plus u*, at each K, for each case."""
    rows = []
    for name, econ in cases.items():
        phi, r, p_crit = case_inputs(econ, net)
        for kk in k_values:
            row = {"case": name, "equipment_cost": float(kk),
                   "u_breakeven": ec.u_eff_breakeven(kk, econ.discount_rate,
                                                     econ.equipment_life_yr, phi, r)}
            for p in P_LEVELS:
                row[f"u_pay_{p:g}yr"] = ec.u_eff_pay(kk, p, phi, r)
            rows.append(row)
    return pd.DataFrame(rows)


def summary_table(cases, net) -> pd.DataFrame:
    rows = []
    for name, econ in cases.items():
        t = ec.thresholds_from_config(econ, net_of_coupled_mile_cost=net, include_smoothing=SMOOTHING, kappa=KAPPA)
        rows.append({"case": name, "equipment_cost": econ.equipment_cost, "kappa": KAPPA, **t.__dict__})
    return pd.DataFrame(rows)


def write_macros(summary: pd.DataFrame, path) -> None:
    b = summary[summary.case == "base"].iloc[0]
    tag = "S" if SMOOTHING else ""          # \PayUpayS etc. for the smoothing version
    lines = [
        "% Written by scripts/s6_payback.py. Do not edit by hand.",
        rf"\newcommand{{\PayKappa{tag}}}{{{b.kappa:.3f}}}",
        rf"\newcommand{{\PayPhi{tag}}}{{{b.phi:,.0f}}}",
        rf"\newcommand{{\PayR{tag}}}{{{b.r:,.0f}}}",
        rf"\newcommand{{\PayKann{tag}}}{{{b.k_ann:,.0f}}}",
        rf"\newcommand{{\PayPcrit{tag}}}{{{b.p_crit:.2f}}}",
        rf"\newcommand{{\PayUop{tag}}}{{{b.u_operating:.2f}}}",
        rf"\newcommand{{\PayUbe{tag}}}{{{b.u_breakeven:.2f}}}",
        rf"\newcommand{{\PayUpay{tag}}}{{{b.u_pay:.2f}}}",
    ]
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Payback maps and threshold tables (Block B, Q1).")
    ap.add_argument("--gross", action="store_true",
                    help="do not net the per-coupled-mile driver incentive out of delta_ref")
    ap.add_argument("--smoothing", action="store_true",
                    help="include the absorber's fuel saving on congested miles (Block F); outputs end in _smoothing")
    ap.add_argument("--kappa", type=float, default=None,
                    help="speed factor of the coupled miles (default: u_eff/u behind a human-driven lead, from s8)")
    args = ap.parse_args()
    net = not args.gross
    global SMOOTHING, KAPPA
    SMOOTHING = args.smoothing
    KAPPA = args.kappa if args.kappa is not None else speed_factor_from_s8()
    print(f"speed factor kappa = {KAPPA:.3f}")
    sfx = "_smoothing" if SMOOTHING else ""
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    config.TABLES.mkdir(parents=True, exist_ok=True)

    base = config.ECON
    lo_d, hi_d = config.ECON_RANGES["savings_coupled"]
    k_lo, k_hi = config.ECON_RANGES["equipment_cost"]
    k = np.linspace(k_lo, k_hi, 351)       # fine grid so contours are smooth
    u = np.linspace(0.0, 1.0, 401)
    incentive = (f"driver incentive per coupled mile, κ = {KAPPA:.2f}" if net
                 else "gross of driver incentive")

    # Figure A: the base case.
    phi, r, p_crit = case_inputs(base, net)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    cf = draw_map(ax, k, u, phi, r, p_crit, base.payback_required_yr)
    if SMOOTHING:                                    # dashed: the same two lines without smoothing
        t0 = ec.thresholds_from_config(base, net_of_coupled_mile_cost=net, include_smoothing=False, kappa=KAPPA)
        ghost_lines(ax, k, u, t0.phi, t0.r, base.payback_required_yr, t0.p_crit)
    key_lines(ax, base.payback_required_yr, p_crit, show_never=r > 0, ghost=SMOOTHING)
    colorbar(fig, cf, ax, p_crit)
    ax.set_xlabel("Equipment cost per truck, K", color=INK)
    ax.set_ylabel("Effective uptime, u_eff = u·κ", color=INK)
    head = ("Years to pay back platooning equipment, with the absorber's smoothing saving\n" if SMOOTHING
            else "Years to pay back platooning equipment\n")
    ax.set_title(head +
                 f"(δ_ref = {base.savings_coupled:.2%}, {incentive}, "
                 f"{base.annual_miles:,.0f} mi/yr). A fleet buys above its payback line.",
                 fontsize=9.5, color=INK)
    fig.savefig(config.FIGURES / f"s6_payback_map{sfx}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure B: the same map at three savings rates, one shared color scale.
    rates = [lo_d, base.savings_coupled, hi_d]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, d in zip(axes, rates):
        e = replace(base, savings_coupled=d)
        phi_d, r_d, pc = case_inputs(e, net)
        cf = draw_map(ax, k, u, phi_d, r_d, pc, base.payback_required_yr,
                      title=f"δ_ref = {d:.2%}" + ("  (base)" if d == base.savings_coupled else ""),
                      ticks=[k[0], 2000, k[-1]])  # fewer ticks in narrow panels
    axes[0].set_ylabel("Effective uptime, u_eff", color=INK)
    axes[1].set_xlabel("Equipment cost per truck, K", color=INK)
    colorbar(fig, cf, list(axes), p_crit)
    smooth = ", with smoothing saving" if SMOOTHING else ""
    fig.suptitle(f"Payback by savings rate ({incentive}{smooth}). Blue: {base.payback_required_yr:g}-yr "
                 f"requirement. Orange: break-even.", fontsize=10, color=INK)
    fig.savefig(config.FIGURES / f"s6_payback_map_savings{sfx}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure C (smoothing run only): coupling alone vs. with smoothing, same color scale.
    if SMOOTHING:
        compare_figure(base, k, u, net)

    # Tables.
    cases = {
        "base": base,
        f"savings {lo_d:.1%}": replace(base, savings_coupled=lo_d),
        f"savings {hi_d:.1%}": replace(base, savings_coupled=hi_d),
        "fuel +60%": replace(base, fuel_cost_per_mi=config.ECON_RANGES["fuel_cost_per_mi"][1]),
    }
    if SMOOTHING:
        s_lo, s_hi = config.ECON_RANGES["congested_share"]
        cases[f"congested share {s_lo:.0%}"] = replace(base, congested_share=s_lo)
        cases[f"congested share {s_hi:.0%}"] = replace(base, congested_share=s_hi)
    k_table = np.array([k_lo, 1500, 2000, 2500, k_hi])
    thr = threshold_table(cases, k_table, net)
    summ = summary_table(cases, net)
    thr.to_csv(config.TABLES / f"s6_payback_thresholds{sfx}.csv", index=False)
    summ.to_csv(config.TABLES / f"s6_payback_summary{sfx}.csv", index=False)
    write_macros(summ, config.TABLES / f"s6_payback_macros{sfx}.tex")

    show = thr[thr.equipment_cost == k_lo].drop(columns="equipment_cost")
    print(f"Thresholds at K = ${k_lo:,.0f} (effective uptime; >1 means unreachable):")
    print(show.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nWrote figures to {config.FIGURES} and tables to {config.TABLES}")


if __name__ == "__main__":
    main()