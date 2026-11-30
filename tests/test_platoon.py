"""Tests for platoon.py: closed forms against brute force, simulation against closed forms."""
import numpy as np
import pytest

from platoonwave.config import MPH_TO_MS, TRUCK, V_REF
from platoonwave.platoon import (
    CouplingRules, FollowerParams, InterCutinParams, acc_string_stable, cacc_transfer, fraction_below,
    periodic_coupling, renewal_uptime, simulate_platoon, uptime_metrics,
)

FOL = FollowerParams(h=0.6, k_s=0.2, k_v=0.6, k_a=1.0)
RULES = CouplingRules(v_off=40 * MPH_TO_MS, v_on=45 * MPH_TO_MS, t_form=30.0, h_aero=0.84)
W = 2 * np.pi / 576.0


def sine_lead(vbar, amp, t_end, omega=W, dt=0.2):
    t = np.arange(0.0, t_end + dt / 2, dt)
    return (t, vbar * t + amp / omega * (1 - np.cos(omega * t)),
            vbar + amp * np.sin(omega * t), amp * omega * np.cos(omega * t))


def state_machine_on_sine(vbar, amp, omega, rules, n_periods=6, n=400_000):
    """Brute-force oracle: run the coupling rules on the exact sine, measure the last full period."""
    T = 2 * np.pi / omega
    t = np.linspace(0, n_periods * T, n, endpoint=False)
    dt = t[1] - t[0]
    v = vbar + amp * np.sin(omega * t)
    eng, timer, chi = True, 0.0, np.empty(n, bool)
    for i, vi in enumerate(v):
        if eng and vi < rules.v_off:
            eng, timer = False, 0.0
        if not eng:
            timer = timer + dt if vi > rules.v_on else 0.0
            if timer >= rules.t_form:
                eng = True
        chi[i] = eng
    last = t >= (n_periods - 1) * T
    return uptime_metrics(v[last], chi[last], V_REF)


# ---------------------------------------------------------------- closed forms
def test_cacc_with_feedforward_never_amplifies_and_acc_boundary():
    w = np.logspace(-3, 1, 4000)
    assert np.abs(cacc_transfer(w, 0.6, 0.2, 0.6, 1.0)).max() <= 1 + 1e-12
    assert not acc_string_stable(0.6, 0.2, 0.6)
    assert np.abs(cacc_transfer(w, 0.6, 0.2, 0.6, 0.0)).max() > 1          # ACC at these gains amplifies
    assert acc_string_stable(0.6, 0.2, 1.61)
    assert np.abs(cacc_transfer(w, 0.6, 0.2, 1.61, 0.0)).max() <= 1 + 1e-9


@pytest.mark.parametrize("vbar,amp", [(20.0, 4.0), (17.0, 3.0), (19.0, 1.0), (16.0, 1.0)])
def test_fraction_below_matches_sampling(vbar, amp):
    th = np.linspace(0, 2 * np.pi, 1_000_001)[:-1]
    assert fraction_below(vbar, amp, RULES.v_off) == pytest.approx(np.mean(vbar + amp * np.sin(th) < RULES.v_off), abs=1e-5)


@pytest.mark.parametrize("vbar,amp", [(19.5, 4.0), (21.0, 4.5), (18.5, 3.0), (20.0, 1.0), (17.0, 2.0), (19.0, 2.0)])
def test_periodic_closed_form_matches_brute_force(vbar, amp):
    cf = periodic_coupling(vbar, amp, W, RULES.v_off, RULES.v_on, RULES.t_form, V_REF)
    bf = state_machine_on_sine(vbar, amp, W, RULES)
    for key in ("u_time", "u", "u_eff"):
        assert cf[key] == pytest.approx(bf[key], abs=2e-3), (key, cf["regime"])


def test_partial_damping_in_the_crossing_regime():
    off, on = RULES.v_off, RULES.v_on
    def pc(vbar, amp):
        return periodic_coupling(vbar, amp, W, off, on, RULES.t_form, V_REF)
    mid = (off + on) / 2
    # at the midpoint between thresholds, time uptime does not depend on the amplitude (alpha_on = -alpha_off)
    assert pc(mid, 4.0)["u_time"] == pytest.approx(pc(mid, 2.5)["u_time"], abs=1e-12)
    # above the midpoint, a smaller wave shortens the uncoupled spell
    assert pc(20.5, 3.2)["u_time"] > pc(20.5, 4.0)["u_time"] > pc(20.5, 4.5)["u_time"]
    # below it, a smaller wave lengthens it (the truck spends less time above v_on)
    assert pc(18.5, 3.0)["u_time"] < pc(18.5, 4.0)["u_time"]
    # complete rescue once the trough clears v_off: a jump, not a gradual gain
    assert pc(20.5, 20.5 - off - 0.01)["regime"] == "never dissolves"
    assert pc(20.5, 3.2)["u_eff"] < pc(20.5, 20.5 - off - 0.01)["u_eff"]


# ---------------------------------------------------------------- simulation
@pytest.mark.parametrize("vbar,amp", [(19.5, 4.0), (21.0, 4.5), (20.5, 2.0)])
def test_simulated_coupling_matches_closed_form(vbar, amp):
    T = 2 * np.pi / W
    t, x, v, a = sine_lead(vbar, amp, 7 * T)
    r = simulate_platoon(t, x, v, a, TRUCK, FOL, RULES, dt=0.2)
    last = r.t >= 6 * T - 1e-9
    m = uptime_metrics(r.v_lead[last], r.engaged[last], V_REF)
    cf = periodic_coupling(vbar, amp, W, RULES.v_off, RULES.v_on, RULES.t_form, V_REF)
    for key in ("u_time", "u", "u_eff"):
        assert m[key] == pytest.approx(cf[key], abs=5e-3), key


def test_cacc_follower_tracks_closely_and_drafts():
    t, x, v, a = sine_lead(25.0, 2.0, 1200.0)
    r = simulate_platoon(t, x, v, a, TRUCK, FOL, RULES, dt=0.1)
    late = r.t > 200
    assert r.engaged[late].all() and r.chi[late].all()
    assert np.abs(r.gap[late] - TRUCK.s0 - FOL.h * r.v[late]).max() < 0.5


def test_lead_hard_stop_no_collision():
    dt = 0.1
    t = np.arange(0.0, 120.0 + dt / 2, dt)
    v = np.where(t < 30, 25.0, np.maximum(25.0 - 6.0 * (t - 30), 0.0))
    a = np.where((t >= 30) & (v > 0), -6.0, 0.0)
    x = np.concatenate(([0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)))
    r = simulate_platoon(t, x, v, a, TRUCK, FOL, RULES, dt=dt)
    assert r.gap.min() > 0.5
    assert any(e[1] == "dissolve:speed" for e in r.events)


def test_forced_cutin_dissolves_then_reforms_after_exit():
    t, x, v, a = sine_lead(25.0, 0.0, 400.0)
    c = InterCutinParams(rate_safe=1e6, ell=1e9, t_ref=1.1, stay_mean_s=1e-3)   # cut in at once, leave at once
    r = simulate_platoon(t, x, v, a, TRUCK, FOL, RULES, c, rng=np.random.default_rng(0), dt=0.2)
    kinds = [e[1] for e in r.events]
    assert kinds[0] == "dissolve:cutin" and "exit" in kinds and "form" in kinds
    t_exit = next(e[0] for e in r.events if e[1] == "exit")
    t_form = next(e[0] for e in r.events if e[1] == "form")
    assert t_form - t_exit == pytest.approx(RULES.t_form, abs=0.5)


def test_renewal_uptime_with_constant_rates():
    lam, stay = 1 / 200.0, 60.0
    t, x, v, a = sine_lead(25.0, 0.0, 40_000.0, dt=0.5)
    c = InterCutinParams(rate_safe=lam, ell=1e12, t_ref=1.1, stay_mean_s=stay)
    r = simulate_platoon(t, x, v, a, TRUCK, FOL, RULES, c, rng=np.random.default_rng(3), dt=0.5, record_every=2)
    expected = renewal_uptime(lam, stay + RULES.t_form)        # recovery = cutter stay + formation timer
    assert r.engaged.mean() == pytest.approx(expected, abs=0.03)


def test_exit_rate_grows_as_cutter_margin_shrinks():
    c = InterCutinParams(rate_safe=1e-3, ell=50.0, t_ref=1.1, stay_mean_s=60.0, exit_ell=20.0)
    assert c.exit_rate(10.0, 20.0) > c.exit_rate(60.0, 20.0)
    assert InterCutinParams(rate_safe=1e-3, ell=50.0, t_ref=1.1).exit_rate(10.0, 20.0) == pytest.approx(1 / 60.0)