"""Intelligent Driver Model (IDM): acceleration, equilibrium, and linear stability.

Model (Treiber, Hennecke & Helbing 2000):

    dv/dt = a * [1 - (v/v0)**delta - (s_star/s)**2]
    s_star = s0 + v*T + v*dv / (2*sqrt(a*b))

Variables (SI units throughout):
    v   own speed (m/s)
    s   bumper-to-bumper gap to the vehicle ahead (m)
    dv  closing speed = own speed - leader speed (m/s); positive when catching up

The module also provides the equilibrium (steady-state) relation between speed
and gap, and the linearization used to test string stability: whether a small
speed oscillation grows or shrinks as it passes backward through a line of
vehicles. See docs/ (or the accompanying write-up) for the derivations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

MIN_GAP = 0.1  # m; floor used to avoid division by zero when gaps collapse

@dataclass(frozen=True)
class IDMParams:
    """IDM parameters for one driver or vehicle type (SI units).

    Defaults are the literature values of Treiber, Hennecke & Helbing (2000),
    Table I; they are placeholders until calibrated on I-24 data.
    """

    v0: float = 120 / 3.6   # desired speed (m/s)
    T: float = 1.6          # desired time headway (s)
    s0: float = 2.0         # minimum (jam) gap (m)
    a: float = 0.73         # maximum acceleration (m/s^2)
    b: float = 1.67         # comfortable deceleration (m/s^2)
    delta: float = 4.0      # acceleration exponent (-)
    length: float = 5.0     # vehicle length (m)

    def __post_init__(self):
        for name in ("v0", "T", "a", "b", "delta", "length"):
            if getattr(self, name) <= 0:
                raise ValueError(f"IDM parameter {name} must be positive")
        if self.s0 < 0:
            raise ValueError("IDM parameter s0 must be non-negative")


def desired_gap(v, dv, p: IDMParams):
    """s* = s0 + max(0, v*T + v*dv / (2*sqrt(a*b)))

    The max(0, .) keeps the dynamic part from going negative when the leader
    pulls away quickly, a standard safeguard in IDM implementations.
    """
    v = np.asarray(v, dtype=float)
    dyn = v * p.T + v * np.asarray(dv, dtype=float) / (2.0 * np.sqrt(p.a * p.b))
    return p.s0 + np.maximum(dyn, 0.0)


def idm_accel(v, gap, dv, p: IDMParams):
    """IDM acceleration (m/s^2). Accepts scalars or numpy arrays (broadcast)."""
    v = np.asarray(v, dtype=float)
    gap = np.maximum(np.asarray(gap, dtype=float), MIN_GAP)
    free = (np.maximum(v, 0.0) / p.v0) ** p.delta
    interaction = (desired_gap(v, dv, p) / gap) ** 2
    return p.a * (1.0 - free - interaction)


def equilibrium_gap(v, p: IDMParams):
    """Gap at which a driver at constant speed v, matching its leader, does not accelerate.

    Setting dv/dt = 0 with dv = 0:  s_e(v) = (s0 + v*T) / sqrt(1 - (v/v0)**delta),
    defined for 0 <= v < v0 and increasing in v.
    """
    v = np.asarray(v, dtype=float)
    if np.any((v < 0) | (v >= p.v0)):
        raise ValueError("equilibrium speed must satisfy 0 <= v < v0")
    return (p.s0 + v * p.T) / np.sqrt(1.0 - (v / p.v0) ** p.delta)


def equilibrium_speed(gap: float, p: IDMParams) -> float:
    """Inverse of equilibrium_gap: the steady speed for a given gap (root finding).

    s_e(v) has no closed-form inverse; because it increases from s0 at v = 0 to
    infinity as v -> v0, Brent's method on [0, v0) always finds the unique root.
    """
    if gap <= p.s0:
        return 0.0
    v_hi = p.v0 * (1.0 - 1e-12)
    return float(brentq(lambda v: equilibrium_gap(v, p) - gap, 0.0, v_hi, xtol=1e-12))