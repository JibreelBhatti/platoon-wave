from __future__ import annotations

import numpy as np

from platoonwave.idm import IDMParams, equilibrium_gap, equilibrium_speed

def linearize(v_e: float, p: IDMParams) -> tuple[float, float, float]:
    """Partial derivatives of the IDM at equilibrium speed v_e.

    Writes dv/dt = f(s, dV, v) with dV = leader speed - own speed (the usual
    convention in the stability literature; note the sign flip relative to dv).
    Returns (f_s, f_dV, f_v) evaluated at (s_e(v_e), 0, v_e):

        f_s  = 2 a s*^2 / s^3                      > 0  (more room -> accelerate)
        f_dV = a s* v / (s^2 sqrt(a b))            > 0  (leader faster -> accelerate)
        f_v  = -a [delta v^(delta-1) / v0^delta + 2 s* T / s^2]  < 0
    """
    s = float(equilibrium_gap(v_e, p))
    s_star = p.s0 + v_e * p.T
    f_s = 2.0 * p.a * s_star**2 / s**3
    f_dV = p.a * s_star * v_e / (s**2 * np.sqrt(p.a * p.b))
    f_v = -p.a * (p.delta * v_e ** (p.delta - 1) / p.v0**p.delta + 2.0 * s_star * p.T / s**2)
    return f_s, f_dV, f_v


def transfer_magnitude(omega, v_e: float, p: IDMParams):
    """|G(i omega)|: amplitude ratio of follower to leader speed oscillations.

    For a leader speed v_e + A sin(omega t), a follower near equilibrium settles
    into an oscillation of amplitude |G| * A. String stability needs |G| <= 1
    at every frequency.
    """
    f_s, f_dV, f_v = linearize(v_e, p)
    w = np.asarray(omega, dtype=float)
    num = f_s + 1j * w * f_dV
    den = f_s - w**2 + 1j * w * (f_dV - f_v)
    return np.abs(num / den)


def string_stability_margin(v_e: float, p: IDMParams) -> float:
    """Margin of the low-frequency string-stability condition.

    The platoon is (linearly) string stable at v_e iff
        f_v**2 / 2 - f_dV * f_v - f_s >= 0.
    A positive margin means small waves shrink; negative means they grow.
    """
    f_s, f_dV, f_v = linearize(v_e, p)
    return f_v**2 / 2.0 - f_dV * f_v - f_s


def ring_mode_growth_rates(n: int, ring_length: float, p: IDMParams) -> np.ndarray:
    """Exact linear growth rate (1/s) of each wave pattern that fits on the ring.

    On a ring of n identical vehicles, a disturbance pattern must repeat after n
    vehicles, so the follower-to-leader amplitude ratio must satisfy
    G(lambda)**n = 1, i.e. G(lambda) = exp(2*pi*i*k/n) for k = 1..n-1 (k = 0 is
    a uniform shift, which neither grows nor decays). Each k gives a quadratic
    in lambda:
        lambda**2 + lambda*(f_dV - f_v - z*f_dV) + f_s*(1 - z) = 0,  z = exp(-2*pi*i*k/n).
    Returns the largest real part for each k. Any positive entry means a brake
    tap grows into a wave, at that exponential rate.
    """
    v_e = equilibrium_speed(ring_length / n - p.length, p)
    f_s, f_dV, f_v = linearize(v_e, p)
    rates = []
    for k in range(1, n):
        z = np.exp(-2j * np.pi * k / n)
        rates.append(np.roots([1.0, f_dV - f_v - z * f_dV, f_s * (1.0 - z)]).real.max())
    return np.array(rates)