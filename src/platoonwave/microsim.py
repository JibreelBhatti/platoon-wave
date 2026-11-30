"""Microscopic traffic simulators.

Two geometries:
  * ring road  N vehicles on a closed loop; the last vehicle follows the first.
               Reproduces phantom jams and lets us test stability theory.
  * string     a lead vehicle replays a prescribed trajectory (synthetic or real
               I-24 data) and N followers react to it, front to back.

Both use the same time step: compute every vehicle's acceleration from the
current state, then update all speeds and positions together.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from .idm import IDMParams, equilibrium_gap, equilibrium_speed, idm_accel

# A controller maps (vehicle index, own speed, gap, leader speed, time) -> acceleration.
# Stage 2 adds wave-absorbing and platoon controllers with this signature.
Controller = Callable[[int, float, float, float, float], float]


@dataclass
class SimResult:
    """Recorded simulation output. Arrays have shape (T,) or (T, N)."""

    t: np.ndarray                       # times (s)
    x: np.ndarray                       # positions (m); unwrapped on a ring
    v: np.ndarray                       # speeds (m/s)
    a: np.ndarray                       # accelerations (m/s^2)
    ring_length: Optional[float] = None


@dataclass(frozen=True)
class Perturbation:
    """One vehicle brakes at `decel` (m/s^2) from `t_start` for `duration` seconds."""

    vehicle: int
    t_start: float
    duration: float
    decel: float = 1.0


def _group_indices(params: Sequence[IDMParams]) -> list[tuple[IDMParams, np.ndarray]]:
    """Indices of the vehicles that share each parameter set. Computed once per simulation."""
    groups: dict[IDMParams, list[int]] = {}
    for i, p in enumerate(params):
        groups.setdefault(p, []).append(i)
    return [(p, np.asarray(idx)) for p, idx in groups.items()]


def _accelerations(v, gap, dv, groups: list[tuple[IDMParams, np.ndarray]], n: int) -> np.ndarray:
    """IDM accelerations for n vehicles that may have different parameters.

    Vehicles sharing an IDMParams object are evaluated together (groups from
    _group_indices), so a mix of cars and trucks still costs only one
    vectorized call per vehicle type.
    """
    acc = np.empty(n)
    for p, idx in groups:
        acc[idx] = idm_accel(v[idx], gap[idx], dv[idx], p)
    return acc


class OUNoise:
    """Ornstein-Uhlenbeck acceleration noise for n vehicles, one independent process each.

    sigma  stationary standard deviation (m/s^2)
    tau    correlation time (s): the noise forgets itself over about tau
    The exact discretization makes the statistics independent of dt, and the
    process starts in its stationary distribution, so there is no warm-up.
    """

    def __init__(self, n: int, sigma: float, tau: float, dt: float, rng: np.random.Generator):
        if sigma < 0 or tau <= 0:
            raise ValueError("need sigma >= 0 and tau > 0")
        self.decay = float(np.exp(-dt / tau))
        self.kick = sigma * float(np.sqrt(1.0 - self.decay**2))
        self.rng = rng
        self.value = sigma * rng.standard_normal(n)

    def step(self) -> np.ndarray:
        """Return the current noise and advance one time step."""
        out = self.value
        self.value = self.decay * out + self.kick * self.rng.standard_normal(len(out))
        return out


def _apply_overrides(acc, v, gap, v_lead, t, controllers, perturb):
    for i, ctrl in (controllers or {}).items():
        acc[i] = ctrl(i, v[i], gap[i], v_lead[i], t)
    if perturb is not None and perturb.t_start <= t < perturb.t_start + perturb.duration:
        acc[perturb.vehicle] = min(acc[perturb.vehicle], -perturb.decel)
    return acc


def _step(x, v, acc, dt):
    """Advance one step. Speeds are clamped at zero: cars can stop but never reverse.

    Positions advance by the average of the old and new speeds (trapezoidal
    rule), which is more accurate than plain forward Euler at no extra cost.
    """
    v_new = np.maximum(v + acc * dt, 0.0)
    x_new = x + 0.5 * (v + v_new) * dt
    return x_new, v_new


def simulate_ring(
    params: Sequence[IDMParams],
    ring_length: float,
    t_end: float,
    dt: float = 0.1,
    v_init: Optional[float] = None,
    perturb: Optional[Perturbation] = None,
    controllers: Optional[dict[int, Controller]] = None,
    record_every: int = 1,
) -> SimResult:
    """Simulate len(params) vehicles evenly spaced on a ring of length ring_length.

    Vehicle i follows vehicle i+1; the last vehicle follows vehicle 0, which is
    one lap ahead. Positions are never wrapped (order never changes on a
    single-lane ring); wrap them with np.mod(x, ring_length) only for plotting.

    v_init  common initial speed. Default: the equilibrium speed for the
            uniform spacing, using the first vehicle's parameters.
    """
    n = len(params)
    lengths = np.array([p.length for p in params], dtype=float)
    x = np.arange(n) * ring_length / n
    if v_init is None:
        v_init = equilibrium_speed(ring_length / n - params[0].length, params[0])
    v = np.full(n, float(v_init))
    leader = np.roll(np.arange(n), -1)
    groups = _group_indices(params)

    steps = int(round(t_end / dt))
    rec_t, rec_x, rec_v, rec_a = [], [], [], []
    for k in range(steps + 1):
        t = k * dt
        lead_x = np.r_[x[1:], x[0] + ring_length]
        gap = lead_x - x - lengths[leader]
        v_lead = v[leader]
        acc = _accelerations(v, gap, v - v_lead, groups, n)
        acc = _apply_overrides(acc, v, gap, v_lead, t, controllers, perturb)
        if k % record_every == 0:
            rec_t.append(t)
            rec_x.append(x.copy())
            rec_v.append(v.copy())
            rec_a.append(acc.copy())
        if k < steps:
            x, v = _step(x, v, acc, dt)
    return SimResult(np.array(rec_t), np.array(rec_x), np.array(rec_v), np.array(rec_a), ring_length)


def simulate_string(
    lead_t: np.ndarray,
    lead_x: np.ndarray,
    params: Sequence[IDMParams],
    lead_length: float = 5.0,
    dt: float = 0.1,
    controllers: Optional[dict[int, Controller]] = None,
    record_every: int = 1,
    accel_noise: float = 0.0,
    noise_tau: float = 2.0,
    rng: Optional[np.random.Generator] = None,
    noise_series: Optional[np.ndarray] = None,
) -> SimResult:
    """Followers 1..N react to a prescribed lead-vehicle trajectory on an open road.

    lead_t, lead_x  the leader's times (s) and positions (m), interpolated onto
                    the simulation clock. The leader's speed is the numerical
                    derivative of its interpolated position.
    accel_noise     standard deviation (m/s^2) of Ornstein-Uhlenbeck noise added to
                    every follower's IDM acceleration (0 = deterministic). Vehicles
                    with a controller ignore it. Needs rng.
    noise_tau       correlation time of that noise (s).
    noise_series    alternatively, noise drawn in advance, shape (number of steps, N), added
                    at each step. A queue simulated in pieces then sees exactly the noise it
                    would see simulated whole. Not together with accel_noise.
    Followers start at the leader's initial speed, each at its equilibrium gap.
    Returned arrays include the leader as column 0.
    """
    t = np.arange(lead_t[0], lead_t[-1] + 1e-9, dt)
    xl = np.interp(t, lead_t, lead_x)
    vl = np.gradient(xl, dt)
    n = len(params)
    lengths_ahead = np.r_[lead_length, [p.length for p in params[:-1]]]

    # Each follower starts at a speed it can hold, at a normal gap. Starting at 0.999 v0 would put it
    # at its equilibrium gap near v0, which is close to a kilometre for a truck (initialization artifact).
    v = np.array([min(max(vl[0], 0.0), p.v0) for p in params])
    x = np.empty(n)
    front = xl[0]
    for i, p in enumerate(params):
        x[i] = front - lengths_ahead[i] - float(equilibrium_gap(min(v[i], 0.9 * p.v0), p))
        front = x[i]

    groups = _group_indices(params)
    noise = None
    if accel_noise > 0.0:
        if rng is None:
            raise ValueError("accel_noise > 0 needs an rng")
        if noise_series is not None:
            raise ValueError("give accel_noise or noise_series, not both")
        noise = OUNoise(n, accel_noise, noise_tau, dt, rng)
    if noise_series is not None and noise_series.shape != (len(t), n):
        raise ValueError(f"noise_series has shape {noise_series.shape}, expected {(len(t), n)}")

    rec_t, rec_x, rec_v, rec_a = [], [], [], []
    for k, tk in enumerate(t):
        x_ahead = np.r_[xl[k], x[:-1]]
        v_ahead = np.r_[vl[k], v[:-1]]
        gap = x_ahead - x - lengths_ahead
        acc = _accelerations(v, gap, v - v_ahead, groups, n)
        if noise is not None:
            acc = acc + noise.step()                 # controllers below overwrite their own vehicles
        elif noise_series is not None:
            acc = acc + noise_series[k]
        acc = _apply_overrides(acc, v, gap, v_ahead, tk, controllers, None)
        if k % record_every == 0:
            rec_t.append(tk)
            rec_x.append(np.r_[xl[k], x])
            rec_v.append(np.r_[vl[k], v])
            rec_a.append(np.r_[np.nan, acc])
        x, v = _step(x, v, acc, dt)
    return SimResult(np.array(rec_t), np.array(rec_x), np.array(rec_v), np.array(rec_a))


def speed_spread(res: SimResult, t_from: float = 0.0) -> float:
    """Standard deviation of all recorded speeds after t_from: a simple wave-strength metric."""
    return float(np.std(res.v[res.t >= t_from]))