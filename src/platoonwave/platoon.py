"""Two-truck platoon behind a prescribed lead-truck trajectory (Block E).

Two parts:

  Closed forms from the Block E derivations, used for design and as test oracles:
      cacc_transfer, acc_string_stable          (E1)
      fraction_below, periodic_coupling         (E3 and its partial-damping extension)
      renewal_uptime                            (E4 extension)
  simulate_platoon(): a follower truck behind a recorded lead-truck trajectory, with
      a coupling state machine and random cut-ins between the trucks.

The lead truck comes from controller.simulate_absorber (human-driven IDM truck or absorber).
Followers never affect the lead truck, so the two stages run one after the other.

Follower (E1), while engaged:   a = k_s (g - s0 - h v) + k_v (v_lead - v) + k_a a_lead
                while not:      the truck IDM (a human-driven truck following normally)

Coupling state machine (E2), driven by the LEAD truck's speed:
    engaged -> not engaged   when v_lead < v_off, or a vehicle cuts in between the trucks
    not engaged -> engaged   once v_lead has stayed above v_on for t_form seconds with no cutter between
    chi = 1 (drafting)       while engaged and gap <= h_aero * v_follower
Cut-ins happen only while engaged: they are what breaks a platoon. Cut-ins into an ordinary
following gap are part of normal traffic and already in the lead-truck model.

A cutter between the trucks follows the lead truck by the car IDM and leaves after a random stay:
constant exit rate 1/stay_mean, or, with exit_ell set, a rate that grows as the cutter's own margin
to the truck ahead shrinks (a driver stuck close behind a truck is more likely to move out again).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import CAR
from .idm import IDMParams, equilibrium_gap, idm_accel
from .microsim import _step

A_BRAKE_MAX = 6.0   # m/s^2; hardest braking the CACC follower may command [ASSUMED, about 0.6 g]


# ---------------------------------------------------------------------------
# closed forms
# ---------------------------------------------------------------------------
def cacc_transfer(omega, h: float, k_s: float, k_v: float, k_a: float):
    """E1: G(i omega) = (k_a s^2 + k_v s + k_s) / (s^2 + (k_v + k_s h) s + k_s), lead speed -> follower speed."""
    s = 1j * np.asarray(omega, dtype=float)
    return (k_a * s**2 + k_v * s + k_s) / (s**2 + (k_v + k_s * h) * s + k_s)


def acc_string_stable(h: float, k_s: float, k_v: float) -> bool:
    """E1, no feedforward: |G| <= 1 at every frequency iff 2 k_v h + k_s h^2 >= 2."""
    return 2 * k_v * h + k_s * h**2 >= 2


def fraction_below(vbar: float, amp: float, v_off: float) -> float:
    """E3: fraction of time vbar + amp sin(wt) spends below v_off."""
    d = vbar - v_off
    if amp <= 0:
        return float(vbar < v_off)
    if amp <= d:
        return 0.0
    if amp <= -d:
        return 1.0
    return float(np.arccos(d / amp) / np.pi)


def _f3(theta, vbar, amp):
    """Antiderivative in theta of (vbar + amp sin theta)^3."""
    return (vbar**3 * theta - 3 * vbar**2 * amp * np.cos(theta)
            + 3 * vbar * amp**2 * (theta / 2 - np.sin(2 * theta) / 4)
            + amp**3 * (-np.cos(theta) + np.cos(theta) ** 3 / 3))


def periodic_coupling(vbar: float, amp: float, omega: float, v_off: float, v_on: float,
                      t_form: float, v_ref: float) -> dict:
    """E3 extension: steady periodic coupling of an initially coupled platoon, no cut-ins.

    Lead speed vbar + amp sin(theta), theta = omega t, with vbar > amp >= 0. The platoon dissolves when
    the speed falls below v_off and re-forms t_form after it rises above v_on (if it stays above that long).
    Returns time uptime, distance uptime u, speed factor kappa and effective uptime u_eff = u kappa,
    each over one full period, plus the regime.
    """
    if not vbar > amp >= 0:
        raise ValueError("need vbar > amp >= 0 (speed stays positive)")
    T = 2 * np.pi / omega
    D = vbar * T
    j_full = 2 * np.pi * (vbar**3 + 1.5 * vbar * amp**2) / omega

    def out(u_time, u, j_c, regime):
        u_eff = j_c / (v_ref**2 * D)
        return {"u_time": u_time, "u": u, "u_eff": u_eff,
                "kappa": u_eff / u if u > 0 else float("nan"), "regime": regime}

    if vbar - amp >= v_off:
        return out(1.0, 1.0, j_full, "never dissolves")
    if vbar + amp <= v_on:
        return out(0.0, 0.0, 0.0, "never re-forms")
    a_off = np.arcsin((v_off - vbar) / amp)
    a_on = np.arcsin((v_on - vbar) / amp)
    if t_form > (np.pi - 2 * a_on) / omega:
        return out(0.0, 0.0, 0.0, "window above v_on too short")
    th_d = np.pi - a_off                         # descending crossing of v_off
    th_r = 2 * np.pi + a_on + omega * t_form      # re-formation, t_form after the ascending v_on crossing
    t_unc = (th_r - th_d) / omega
    d_unc = (vbar * (th_r - th_d) + amp * (np.cos(th_d) - np.cos(th_r))) / omega
    j_c = (2 * np.pi * (vbar**3 + 1.5 * vbar * amp**2) - (_f3(th_r, vbar, amp) - _f3(th_d, vbar, amp))) / omega
    return out(1 - t_unc / T, 1 - d_unc / D, j_c, "crossing")


def renewal_uptime(rate: float, tau_recover: float) -> float:
    """E4 extension: long-run coupled time fraction with cut-in rate `rate` and mean recovery tau_recover."""
    return 1.0 / (1.0 + rate * tau_recover)


def uptime_metrics(v: np.ndarray, chi: np.ndarray, v_ref: float) -> dict:
    """Distance uptime u, speed factor kappa and effective uptime u_eff from a uniformly sampled trace."""
    v = np.asarray(v, dtype=float)
    chi = np.asarray(chi, dtype=bool)
    dist = v.sum()
    if dist <= 0:
        return {"u": np.nan, "kappa": np.nan, "u_eff": np.nan, "u_time": np.nan}
    u = v[chi].sum() / dist
    u_eff = (v[chi] ** 3).sum() / (v_ref**2 * dist)
    return {"u": u, "kappa": u_eff / u if u > 0 else np.nan, "u_eff": u_eff, "u_time": chi.mean()}


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FollowerParams:
    h: float
    k_s: float
    k_v: float
    k_a: float = 1.0

    def __post_init__(self):
        if self.h <= 0 or self.k_s <= 0 or self.k_v <= 0 or self.k_a < 0:
            raise ValueError("h, k_s, k_v must be positive and k_a non-negative")


@dataclass(frozen=True)
class CouplingRules:
    v_off: float          # m/s
    v_on: float           # m/s
    t_form: float         # s
    h_aero: float         # s; drafting counts while gap <= h_aero * v

    def __post_init__(self):
        if not self.v_on > self.v_off > 0 or self.t_form < 0 or self.h_aero <= 0:
            raise ValueError("need v_on > v_off > 0, t_form >= 0, h_aero > 0")


@dataclass(frozen=True)
class InterCutinParams:
    """Cut-ins between the trucks (Section 7 model on the follower's margin) and cutter exits."""

    rate_safe: float                      # 1/s at zero margin
    ell: float                            # m
    t_ref: float                          # s; safe time gap defining the margin
    s_ref: float = 4.0                    # m
    stay_mean_s: float = 60.0             # mean stay at zero cutter margin, s
    exit_ell: Optional[float] = None      # None = constant exit rate
    cutter: IDMParams = field(default_factory=lambda: CAR)

    def rate(self, gap: float, v: float) -> float:
        if gap <= self.cutter.length + 2.0 * self.cutter.s0:
            return 0.0
        m = gap - self.s_ref - self.t_ref * v
        return self.rate_safe * float(np.exp(min(m / self.ell, 50.0)))

    def exit_rate(self, gap_ahead: float, v: float) -> float:
        mu0 = 1.0 / self.stay_mean_s
        if self.exit_ell is None:
            return mu0
        m = gap_ahead - self.cutter.s0 - self.t_ref * v      # cutter's own margin to the truck ahead
        return mu0 * float(np.exp(min(-m / self.exit_ell, 50.0)))


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------
@dataclass
class PlatoonResult:
    t: np.ndarray
    x_lead: np.ndarray
    v_lead: np.ndarray
    x: np.ndarray            # follower front position
    v: np.ndarray            # follower speed
    a: np.ndarray            # follower acceleration
    gap: np.ndarray          # follower gap to the vehicle directly ahead
    engaged: np.ndarray      # bool
    chi: np.ndarray          # bool: engaged and close enough to draft
    n_cutters: np.ndarray    # vehicles between the trucks
    events: list[tuple[float, str]]   # (time, "dissolve:speed" | "dissolve:cutin" | "form" | "exit")


def simulate_platoon(
    lead_t: np.ndarray,
    lead_x: np.ndarray,
    lead_v: np.ndarray,
    lead_a: np.ndarray,
    truck: IDMParams,
    follower: FollowerParams,
    rules: CouplingRules,
    cutins: Optional[InterCutinParams] = None,
    rng: Optional[np.random.Generator] = None,
    dt: float = 0.2,
    record_every: int = 1,
    initially_coupled: bool = True,
) -> PlatoonResult:
    """A follower truck behind a recorded lead-truck trajectory (times, positions, speeds, accelerations)."""
    if cutins is not None and rng is None:
        raise ValueError("cut-ins need an rng")
    t = np.arange(lead_t[0], lead_t[-1] + 1e-9, dt)
    xl = np.interp(t, lead_t, lead_x)
    vl = np.interp(t, lead_t, lead_v)
    al = np.interp(t, lead_t, lead_a)
    L_lead = truck.length
    L_c = CAR.length if cutins is None else cutins.cutter.length

    v = float(vl[0])
    engaged = initially_coupled and vl[0] >= rules.v_off
    gap0 = truck.s0 + follower.h * v if engaged else float(equilibrium_gap(min(v, 0.9 * truck.v0), truck))
    x = xl[0] - L_lead - gap0
    timer = 0.0
    cx: list[float] = []      # cutter fronts, front to back
    cv: list[float] = []
    events: list[tuple[float, str]] = []
    rec = {k: [] for k in ("t", "x_lead", "v_lead", "x", "v", "a", "gap", "engaged", "chi", "n_cutters")}

    for k, tk in enumerate(t):
        # cutters leave
        if cx:
            keep = []
            for j in range(len(cx)):
                ax_, alen = (xl[k], L_lead) if j == 0 else (cx[j - 1], L_c)
                mu = cutins.exit_rate(ax_ - cx[j] - alen, cv[j])
                keep.append(not rng.random() < -np.expm1(-mu * dt))
            if not all(keep):
                events.append((float(tk), "exit"))
            cx = [c for c, kp in zip(cx, keep) if kp]
            cv = [c for c, kp in zip(cv, keep) if kp]

        def ahead():
            return (cx[-1], cv[-1], L_c, 0.0) if cx else (xl[k], vl[k], L_lead, al[k])

        x_a, v_a, len_a, a_a = ahead()
        gap = x_a - x - len_a

        # coupling state machine (lead truck's speed)
        if engaged and vl[k] < rules.v_off:
            engaged, timer = False, 0.0
            events.append((float(tk), "dissolve:speed"))
        if engaged and cutins is not None:
            lam = cutins.rate(gap, v)
            if lam > 0 and rng.random() < -np.expm1(-lam * dt):
                cx.append(x + 0.5 * (gap + L_c))
                cv.append(v)
                engaged, timer = False, 0.0
                events.append((float(tk), "dissolve:cutin"))
                x_a, v_a, len_a, a_a = ahead()
                gap = x_a - x - len_a
        if not engaged:
            timer = timer + dt if (vl[k] > rules.v_on and not cx) else 0.0
            if timer >= rules.t_form:
                engaged, timer = True, 0.0
                events.append((float(tk), "form"))

        # follower acceleration
        if engaged:
            acc = (follower.k_s * (gap - truck.s0 - follower.h * v) + follower.k_v * (v_a - v)
                   + follower.k_a * a_a)
            acc = float(np.clip(acc, -A_BRAKE_MAX, truck.a))
        else:
            acc = float(idm_accel(v, gap, v - v_a, truck))
        chi = engaged and gap <= rules.h_aero * v

        # cutters follow the vehicle ahead of them by the car IDM
        if cx:
            ah_x = np.r_[xl[k], cx[:-1]]
            ah_v = np.r_[vl[k], cv[:-1]]
            ah_len = np.r_[L_lead, np.full(len(cx) - 1, L_c)]
            cxa, cva = np.asarray(cx), np.asarray(cv)
            c_acc = idm_accel(cva, ah_x - cxa - ah_len, cva - ah_v, cutins.cutter)

        if k % record_every == 0:
            for key, val in (("t", tk), ("x_lead", xl[k]), ("v_lead", vl[k]), ("x", x), ("v", v), ("a", acc),
                             ("gap", gap), ("engaged", engaged), ("chi", chi), ("n_cutters", len(cx))):
                rec[key].append(val)

        xs, vs = _step(np.array([x]), np.array([v]), np.array([acc]), dt)
        x, v = float(xs[0]), float(vs[0])
        if cx:
            cxn, cvn = _step(cxa, cva, c_acc, dt)
            cx, cv = list(cxn), list(cvn)

    arr = {k: np.asarray(val) for k, val in rec.items()}
    return PlatoonResult(**arr, events=events)