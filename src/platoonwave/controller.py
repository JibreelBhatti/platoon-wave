"""
Two parts:

  Closed forms from the Block D derivations (D1-D4), used for design and as test oracles.
  simulate_absorber(): one lead truck behind a prescribed traffic trajectory (a virtual leader),
      with random cut-ins into the gap in front of it.

The truck's recorded trajectory is the input to microsim.simulate_string() for the followers
(Block E). Followers never affect the lead truck, so the two stages can run one after the other.

Control law (D4, with optional integral action), with v_bar the mean-speed estimate and q = g - g_eq:
    v_cmd = v_bar + rho * (v_ahead - v_bar) + k_g * q + k_i * integral(q dt)
The integral removes the steady gap offset from a constant error in v_bar; it is frozen while the
safety fallback acts or the acceleration is saturated, so it cannot wind up.
The truck tracks v_cmd with time constant tau_v, and a safety fallback caps the acceleration at
what the truck IDM with time headway t_min would allow (min of the two).

Cut-ins (D3, excess-gap form): events arrive with rate
    lambda = rate_safe * exp(e / ell),   e = g - s_ref - t_ref * v   (gap beyond a safe following gap)
A cutter enters at mid-gap at the truck's speed, then follows the vehicle ahead of it by the car IDM
and stays for the rest of the run.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np
from scipy.special import i0

from .config import CAR
from .idm import IDMParams, equilibrium_gap, idm_accel
from .microsim import _step

MPH = 0.44704  # m/s per mph


# ---------------------------------------------------------------------------
# closed forms (D1-D4)
# ---------------------------------------------------------------------------
def residual_bound(x):
    """D1: smallest residual |H| any linear controller can reach with gap allowance x = omega*dg/A."""
    return np.maximum(0.0, 1.0 - np.asarray(x, dtype=float))


def residual_filter(x):
    """D2: smallest residual of a first-order smoothing filter under the same allowance."""
    x = np.asarray(x, dtype=float)
    return np.sqrt(np.clip(1.0 - x**2, 0.0, None))


def transfer(omega, rho: float, k_g: float, k_i: float = 0.0):
    """D4: H(i omega) = (rho s^2 + k_g s + k_i) / (s^2 + k_g s + k_i) at s = i omega.

    With k_i = 0 this is (rho s + k_g) / (s + k_g).
    """
    s = 1j * np.asarray(omega, dtype=float)
    return (rho * s**2 + k_g * s + k_i) / (s**2 + k_g * s + k_i)


def gap_swing(amp, omega, rho: float, k_g: float, k_i: float = 0.0):
    """D4: gap oscillation amplitude (m) for a leader wave of amplitude amp (m/s).

    |Q / V_L| = (1 - rho) omega / |k_i - omega^2 + i k_g omega|.
    """
    omega = np.asarray(omega, dtype=float)
    return (1.0 - rho) * amp * omega / np.abs(k_i - omega**2 + 1j * k_g * omega)


def pi_gains(omega_n: float, zeta: float) -> tuple[float, float]:
    """(k_g, k_i) for a gap loop with natural frequency omega_n and damping ratio zeta."""
    return 2.0 * zeta * omega_n, omega_n**2


def safe_swing(amp, omega, rho: float, k_g: float, t_min: float, k_i: float = 0.0):
    """Amplitude of the safety margin m = g - s0 - t_min * v0 (exact for a sine).

    m~ = v_L~ * [ (1 - H)/(i omega) - t_min * H ], so the gap swing and the truck's own speed swing
    combine with their actual phases. For k_g = 0 this is sqrt(G^2 + (t_min rho A)^2).
    """
    omega = np.asarray(omega, dtype=float)
    h = transfer(omega, rho, k_g, k_i)
    return amp * np.abs((1.0 - h) / (1j * omega) - t_min * h)


def mean_offset(eps: float, rho: float, k_g: float, k_i: float = 0.0) -> float:
    """Steady gap offset when the supplied mean speed is too high by eps.

    -(1 - rho) eps / k_g without integral action; zero with it (the integrator stores the correction).
    """
    return 0.0 if k_i > 0 else -(1.0 - rho) * eps / k_g


def expected_cutins_per_period(omega, swing, rate_safe: float, ell: float):
    """D3: expected cut-ins per wave period with the margin centred one swing above zero.

    N = (2 pi / omega) * rate_safe * exp(z) * I0(z),  z = swing / ell.
    """
    z = np.asarray(swing, dtype=float) / ell
    return (2.0 * np.pi / np.asarray(omega, dtype=float)) * rate_safe * np.exp(z) * i0(z)


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AbsorberParams:
    """Lead-truck controller. rho = 1 with k_g > 0 is a linear follower that absorbs nothing."""

    rho: float                      # share of the wave passed on (0 = absorb all, 1 = none)
    k_g: float                      # gap feedback gain, 1/s
    t_min: float                    # safety time headway, s
    swing_budget: float             # m kept above the safe gap so the swing never reaches it
    tau_v: float = 2.0              # speed-tracking time constant, s
    k_i: float = 0.0                # integral gain on the gap error, 1/s^2 (0 = proportional only)
    v_switch: Optional[float] = None    # m/s; absorb only while vbar >= v_switch, else drive as the truck IDM
    switch_band: float = 2 * MPH        # m/s; hysteresis: on above v_switch + band/2, off below v_switch - band/2
    vbar_window_s: float = 180.0    # trailing window for the mean-speed estimate, s
    vbar_round_mph: Optional[float] = None              # e.g. 10 to mimic posted VSL steps
    vbar_clip_mph: Optional[tuple[float, float]] = None  # e.g. (30, 70), the deployed VSL range

    def __post_init__(self):
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError("rho must be in [0, 1]")
        if self.k_g <= 0 or self.t_min <= 0 or self.tau_v <= 0 or self.vbar_window_s <= 0:
            raise ValueError("k_g, t_min, tau_v and vbar_window_s must be positive")
        if self.swing_budget < 0 or self.k_i < 0:
            raise ValueError("swing_budget and k_i must be non-negative")


@dataclass(frozen=True)
class CutinParams:
    """Cut-ins into the gap ahead of the lead truck."""

    rate_safe: float                # events per second when the gap equals the safe gap (e = 0)
    ell: float                      # m; risk grows by a factor e per ell metres of excess gap
    t_ref: float                    # s; time headway of the safe gap used to measure excess
    s_ref: float = 4.0              # m; standstill part of the safe gap
    cutter: IDMParams = field(default_factory=lambda: CAR)

    def __post_init__(self):
        if self.rate_safe < 0 or self.ell <= 0 or self.t_ref < 0:
            raise ValueError("rate_safe >= 0, ell > 0 and t_ref >= 0 required")

    def rate(self, gap, v):
        """Cut-in rate (1/s). Zero when the gap cannot physically hold a car with s0 on each side."""
        room = gap > self.cutter.length + 2.0 * self.cutter.s0
        e = gap - self.s_ref - self.t_ref * v
        return np.where(room, self.rate_safe * np.exp(np.minimum(e / self.ell, 50.0)), 0.0)


# ---------------------------------------------------------------------------
# mean-speed estimate
# ---------------------------------------------------------------------------
def trailing_mean(v: np.ndarray, dt: float, window_s: float) -> np.ndarray:
    """Mean of v over the last window_s seconds at every step (shorter at the start)."""
    n = max(1, int(round(window_s / dt)))
    c = np.concatenate(([0.0], np.cumsum(v)))
    k = np.arange(1, len(v) + 1)
    lo = np.maximum(0, k - n)
    return (c[k] - c[lo]) / (k - lo)


def posted_speed(v: np.ndarray, round_mph: Optional[float], clip_mph: Optional[tuple[float, float]]) -> np.ndarray:
    """Round and clip a speed estimate the way a VSL sign would."""
    out = np.asarray(v, dtype=float)
    if round_mph:
        step = round_mph * MPH
        out = np.round(out / step) * step
    if clip_mph:
        out = np.clip(out, clip_mph[0] * MPH, clip_mph[1] * MPH)
    return out


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------
@dataclass
class AbsorberResult:
    """Recorded output. All arrays have shape (n_records,)."""

    t: np.ndarray
    x: np.ndarray            # truck front position, m
    v: np.ndarray            # truck speed, m/s
    a: np.ndarray            # truck acceleration, m/s^2
    gap: np.ndarray          # gap to the vehicle directly ahead, m
    v_ahead: np.ndarray      # speed of the vehicle directly ahead, m/s
    v_lead: np.ndarray       # speed of the virtual leader (the traffic stream), m/s
    v_bar: np.ndarray        # mean-speed estimate used by the controller (nan for the IDM truck)
    fallback: np.ndarray     # True where the safety fallback set the acceleration
    active: np.ndarray       # True where the absorber was absorbing (always True without v_switch)
    cutin_times: list[float]


def simulate_absorber(
    lead_t: np.ndarray,
    lead_x: np.ndarray,
    truck: IDMParams,
    absorber: Optional[AbsorberParams] = None,
    cutins: Optional[CutinParams] = None,
    rng: Optional[np.random.Generator] = None,
    dt: float = 0.1,
    record_every: int = 1,
    lead_length: float = 5.0,
    vbar_fn: Optional[Callable[[float, float], float]] = None,
    noise_series: Optional[np.ndarray] = None,
) -> AbsorberResult:
    """One lead truck behind a prescribed trajectory, with optional controller and cut-ins.

    absorber None   the truck is driven by its own IDM (the human-driven baseline).
    cutins None     no cut-ins.
    vbar_fn         optional (t, x_truck) -> mean speed, overriding the trailing estimate
                    (used for tests and, later, for posted VSL data).
    noise_series    optional acceleration noise (m/s^2) added at every step, shape (number of
                    steps,), e.g. one column of the noise used for the human drivers in a queue.
    """
    if cutins is not None and rng is None:
        raise ValueError("cut-ins need an rng")
    t = np.arange(lead_t[0], lead_t[-1] + 1e-9, dt)
    xl = np.interp(t, lead_t, lead_x)
    vl = np.gradient(xl, dt)

    if noise_series is not None and np.shape(noise_series) != (len(t),):
        raise ValueError(f"noise_series has shape {np.shape(noise_series)}, expected {(len(t),)}")

    if absorber is not None:
        safety = replace(truck, T=absorber.t_min)
        est = posted_speed(trailing_mean(vl, dt, absorber.vbar_window_s),
                           absorber.vbar_round_mph, absorber.vbar_clip_mph)

        def g_eq(vbar: float) -> float:
            return truck.s0 + absorber.t_min * vbar + absorber.swing_budget

    # vehicles ahead of the truck, front to back: index 0 is the virtual leader
    cx: list[float] = []          # cutter front positions
    cv: list[float] = []          # cutter speeds
    # start at a speed the truck can hold. (A start at 0.999 v0 would put the IDM truck at its
    # equilibrium gap near v0, which is close to a kilometre, an artifact of initialization.)
    v = min(max(vl[0], 0.0), truck.v0)
    if absorber is not None:
        vbar0 = vbar_fn(t[0], xl[0]) if vbar_fn else est[0]
        active = absorber.v_switch is None or vbar0 >= absorber.v_switch
    else:
        active = False
    gap0 = g_eq(vbar0) if active else float(equilibrium_gap(min(v, 0.9 * truck.v0), truck))
    x = xl[0] - lead_length - gap0

    q_int = 0.0                   # integral of the gap error, m*s
    rec = {k: [] for k in ("t", "x", "v", "a", "gap", "v_ahead", "v_lead", "v_bar", "fallback", "active")}
    cut_times: list[float] = []
    L_c = CAR.length if cutins is None else cutins.cutter.length

    for k, tk in enumerate(t):
        # vehicle directly ahead of the truck
        if cx:
            x_ahead, v_ahead, len_ahead = cx[-1], cv[-1], L_c
        else:
            x_ahead, v_ahead, len_ahead = xl[k], vl[k], lead_length
        gap = x_ahead - x - len_ahead

        # random cut-in into this gap
        if cutins is not None:
            lam = float(cutins.rate(gap, v))
            if lam > 0 and rng.random() < -np.expm1(-lam * dt):
                cx.append(x + 0.5 * (gap + L_c))     # cutter centred in the old gap
                cv.append(v)
                cut_times.append(float(tk))
                x_ahead, v_ahead, len_ahead = cx[-1], cv[-1], L_c
                gap = x_ahead - x - len_ahead

        # truck acceleration
        if absorber is None:
            acc = float(idm_accel(v, gap, v - v_ahead, truck))
            vbar, fb, active = np.nan, False, False
        else:
            vbar = vbar_fn(tk, x) if vbar_fn else float(est[k])
            if absorber.v_switch is not None:
                if active and vbar < absorber.v_switch - absorber.switch_band / 2:
                    active = False
                elif not active and vbar > absorber.v_switch + absorber.switch_band / 2:
                    active = True
        if absorber is not None and not active:
            acc = float(idm_accel(v, gap, v - v_ahead, truck))      # drive as an ordinary truck; integral frozen
            fb = False
        elif absorber is not None:
            q = gap - g_eq(vbar)
            v_cmd = vbar + absorber.rho * (v_ahead - vbar) + absorber.k_g * q + absorber.k_i * q_int
            a_raw = (v_cmd - v) / absorber.tau_v
            a_ctrl = float(np.clip(a_raw, -truck.b, truck.a))
            a_safe = float(idm_accel(v, gap, v - v_ahead, safety))
            fb = a_safe < a_ctrl
            acc = min(a_ctrl, a_safe)
            if not fb and a_ctrl == a_raw:           # conditional integration: no wind-up
                q_int += q * dt

        if noise_series is not None:
            acc += float(noise_series[k])

        # cutter accelerations: each follows the vehicle ahead of it by the car IDM
        if cx:
            ahead_x = np.r_[xl[k], cx[:-1]]
            ahead_v = np.r_[vl[k], cv[:-1]]
            ahead_len = np.r_[lead_length, np.full(len(cx) - 1, L_c)]
            cxa, cva = np.asarray(cx), np.asarray(cv)
            c_acc = idm_accel(cva, ahead_x - cxa - ahead_len, cva - ahead_v, cutins.cutter)

        if k % record_every == 0:
            for key, val in (("t", tk), ("x", x), ("v", v), ("a", acc), ("gap", gap), ("v_ahead", v_ahead),
                             ("v_lead", vl[k]), ("v_bar", vbar), ("fallback", fb), ("active", active)):
                rec[key].append(val)

        xs, vs = _step(np.array([x]), np.array([v]), np.array([acc]), dt)
        x, v = float(xs[0]), float(vs[0])
        if cx:
            cxn, cvn = _step(cxa, cva, c_acc, dt)
            cx, cv = list(cxn), list(cvn)

    arr = {k: np.asarray(val) for k, val in rec.items()}
    return AbsorberResult(**arr, cutin_times=cut_times)