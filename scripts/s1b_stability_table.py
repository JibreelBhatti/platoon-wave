"""Linear string stability rows for cars and trucks (Section 3, Table 2 and its truck extension).

Run from the repo root:
    python3 scripts/s1b_stability_table.py

Writes results/tables/s1b_stability_table.csv. The IDM linearization is written out here directly,
so the car rows double as a cross-check of stability.py: they must reproduce Table 2.

Convention (Section 3): at equilibrium speed v with gap s_e(v),
    f_s  = df/ds,   f_v = df/dv,   f_dv = df/d(v_lead - v)
    margin m = f_v^2 / 2 - f_dv * f_v - f_s
    |G(i w)| > 1  exactly when  w^2 < -2m, so the shortest growing period is 2 pi / sqrt(-2m).
"""
from __future__ import annotations
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import root_scalar

from platoonwave.config import CAR, REPO_ROOT, TRUCK
from platoonwave.idm import IDMParams

MPH_PER_MS = 1 / 0.44704
N_VEH = 22                      # platoon length used for the "gain over 22 vehicles" column


def derivatives(p: IDMParams, v: float) -> tuple[float, float, float]:
    """(f_s, f_v, f_dv) of the IDM at the equilibrium with speed v."""
    s_e = (p.s0 + v * p.T) / np.sqrt(1 - (v / p.v0) ** p.delta)
    s_star = p.s0 + v * p.T                                   # desired gap at zero closing speed
    f_s = 2 * p.a * s_star**2 / s_e**3
    f_v = -p.a * (p.delta * v ** (p.delta - 1) / p.v0**p.delta + 2 * s_star * p.T / s_e**2)
    f_dv = p.a * s_star * v / (s_e**2 * np.sqrt(p.a * p.b))
    return f_s, f_v, f_dv


def margin(p: IDMParams, v: float) -> float:
    f_s, f_v, f_dv = derivatives(p, v)
    return 0.5 * f_v**2 - f_dv * f_v - f_s


def max_gain(p: IDMParams, v: float) -> float:
    """max over w of |G(i w)|. Equal to 1 when the margin is non-negative (no frequency grows)."""
    m = margin(p, v)
    if m >= 0:
        return 1.0
    f_s, f_v, f_dv = derivatives(p, v)
    w = np.linspace(1e-6, np.sqrt(-2 * m), 20_000)            # |G| > 1 only on this interval
    lam = 1j * w
    g = np.abs((f_s + f_dv * lam) / (lam**2 + (f_dv - f_v) * lam + f_s))
    return float(g.max())


def critical_speed(p: IDMParams) -> float | None:
    """Highest speed where the margin changes sign, or None if it never does below v0."""
    vs = np.linspace(0.1, p.v0 * 0.999, 400)
    ms = np.array([margin(p, v) for v in vs])
    flips = np.where(np.diff(np.sign(ms)) != 0)[0]
    if len(flips) == 0:
        return None
    i = flips[-1]
    sol = root_scalar(lambda v: margin(p, v), bracket=(vs[i], vs[i + 1]), method="brentq")
    return float(sol.root)


def main() -> None:
    table = []
    for name, p, speeds in [
        ("car", CAR, [5, 10, 15, 20, 25]),
        ("truck", TRUCK, [5, 10, 15, 20, 25, 28])
        ]:
        print(f"{name}: v0={p.v0:.2f} m/s, T={p.T}, s0={p.s0}, a={p.a}, b={p.b}")
        print("  v_e(m/s) v_e(mph)     m        max|G|  period(s)  gain^22")
        for v in speeds:
            m = margin(p, v)
            g = max_gain(p, v)
            period = 2 * np.pi / np.sqrt(-2 * m) if m < 0 else float("nan")
            print(f"  {v:6.1f}   {v * MPH_PER_MS:6.1f}   {m:+.4f}   {g:.3f}   {period:7.0f}   {g**N_VEH:6.2f}")
            table.append({"class": name, "v_e": v, "v_e_mph": v * MPH_PER_MS, "margin": m,
                          "max_G": g, "period_s": period, f"gain_{N_VEH}": g**N_VEH})
        vc = critical_speed(p)
        if vc is None:
            print("  no sign change below v0: string-stable at every speed")
        else:
            print(f"  critical speed {vc:.2f} m/s ({vc * MPH_PER_MS:.1f} mph)")

    out = REPO_ROOT / "results" / "tables" / "s1b_stability_table.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()