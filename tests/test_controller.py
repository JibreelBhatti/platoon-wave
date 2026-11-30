"""Tests for controller.py: closed forms against brute force, simulation against closed forms."""
from dataclasses import replace

import numpy as np
import pytest

from platoonwave.config import TRUCK
from platoonwave.controller import (
    AbsorberParams, CutinParams, expected_cutins_per_period, gap_swing, mean_offset, pi_gains,
    residual_bound, residual_filter, safe_swing, simulate_absorber, trailing_mean, posted_speed,
    transfer, MPH,
)
from platoonwave.microsim import simulate_string

W = 2 * np.pi / 600.0          # 10-minute wave


# ---------------------------------------------------------------- closed forms
@pytest.mark.parametrize("x", [0.05, 0.2, 0.5, 0.9, 1.3])
def test_residual_bound_matches_brute_force(x):
    re, im = np.meshgrid(np.linspace(-0.5, 1.5, 801), np.linspace(-1, 1, 801))
    h = re + 1j * im
    feasible = np.abs(1 - h) <= x
    assert np.abs(h[feasible]).min() == pytest.approx(float(residual_bound(x)), abs=3e-3)


@pytest.mark.parametrize("x", [0.1, 0.4, 0.8])
def test_residual_filter_matches_brute_force_over_tau(x):
    tau = np.logspace(-3, 4, 200_001) / W
    h = 1 / (1 + 1j * W * tau)
    ok = np.abs(1 - h) <= x
    assert np.abs(h[ok]).min() == pytest.approx(float(residual_filter(x)), rel=1e-3)
    assert residual_filter(x) > residual_bound(x)


def test_transfer_limits_and_magnitude():
    assert transfer(W, 0.7, 1e-9) == pytest.approx(0.7, abs=1e-6)          # k_g -> 0: H = rho
    assert abs(transfer(1e-9, 0.7, 0.01)) == pytest.approx(1.0, abs=1e-6)  # slow trend followed
    k = W / 5
    assert abs(transfer(W, 0.8, k)) == pytest.approx(np.sqrt((0.64 * W**2 + k**2) / (W**2 + k**2)))


def test_safe_swing_reduces_to_quadrature_sum():
    A, rho, tmin = 5.0, 0.8, 1.1
    G = gap_swing(A, W, rho, 1e-12)
    assert safe_swing(A, W, rho, 1e-12, tmin) == pytest.approx(np.hypot(G, tmin * rho * A), rel=1e-6)


def test_expected_cutins_matches_numerical_average():
    rate, ell, G = 1 / 3600, 40.0, 90.0
    th = np.linspace(0, 2 * np.pi, 200_001)[:-1]
    numeric = (2 * np.pi / W) * np.mean(rate * np.exp((G + G * np.sin(th)) / ell))
    assert expected_cutins_per_period(W, G, rate, ell) == pytest.approx(numeric, rel=1e-6)


def test_vsl_rounding_and_clipping():
    v = np.array([3.0, 12.0, 40.0]) * MPH
    assert np.allclose(posted_speed(v, 10, (30, 70)) / MPH, [30, 30, 40])
    assert np.allclose(trailing_mean(np.arange(5.0), 1.0, 2.0), [0, 0.5, 1.5, 2.5, 3.5])


# ---------------------------------------------------------------- simulation
def sine_leader(v0=20.0, amp=2.0, t_end=6000.0, omega=W):
    t = np.arange(0.0, t_end + 0.5, 0.5)
    x = v0 * t + amp / omega * (1 - np.cos(omega * t))
    return t, x


def params(rho, k_g=W / 5, budget=200.0):
    return AbsorberParams(rho=rho, k_g=k_g, t_min=1.1, swing_budget=budget)


@pytest.mark.parametrize("rho", [0.5, 0.8])
def test_sine_response_matches_transfer_function(rho):
    t, x = sine_leader()
    r = simulate_absorber(t, x, TRUCK, params(rho), dt=0.2, record_every=5, vbar_fn=lambda tk, xk: 20.0)
    late = r.t > 3000                                         # transients gone
    amp_v = (r.v[late].max() - r.v[late].min()) / 2
    amp_g = (r.gap[late].max() - r.gap[late].min()) / 2
    assert amp_v / 2.0 == pytest.approx(abs(transfer(W, rho, W / 5)), rel=0.03)
    assert amp_g == pytest.approx(float(gap_swing(2.0, W, rho, W / 5)), rel=0.03)
    assert not r.fallback[late].any()


def test_mean_speed_error_gives_predicted_offset():
    t = np.arange(0.0, 4000.5, 0.5)
    x = 20.0 * t
    p = params(0.8, k_g=0.01)
    r = simulate_absorber(t, x, TRUCK, p, dt=0.2, record_every=5, vbar_fn=lambda tk, xk: 21.0)
    g_eq = TRUCK.s0 + p.t_min * 21.0 + p.swing_budget
    assert r.gap[-1] - g_eq == pytest.approx(mean_offset(1.0, 0.8, 0.01), rel=0.02)


def test_idm_truck_matches_microsim_string():
    t, x = sine_leader(t_end=1200.0)
    r = simulate_absorber(t, x, TRUCK, None, dt=0.1)
    s = simulate_string(t, x, [TRUCK], dt=0.1)
    assert np.allclose(r.v, s.v[:, 1], atol=1e-9)
    assert np.allclose(r.x, s.x[:, 1], atol=1e-9)


def test_hard_stop_no_collision():
    t = np.arange(0.0, 300.5, 0.5)
    v = np.where(t < 100, 25.0, np.maximum(25.0 - 6.0 * (t - 100), 0.0))   # leader brakes at 6 m/s^2
    x = np.concatenate(([0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * 0.5)))
    r = simulate_absorber(t, x, TRUCK, params(0.5, budget=20.0), dt=0.1, vbar_fn=lambda tk, xk: 25.0)
    assert r.gap.min() > 0.5
    assert r.fallback.any()


def test_forced_cutin_geometry():
    t = np.arange(0.0, 20.5, 0.5)
    x = 20.0 * t
    c = CutinParams(rate_safe=1e6, ell=10.0, t_ref=1.1)
    r = simulate_absorber(t, x, TRUCK, params(0.8), c, rng=np.random.default_rng(0), dt=0.1,
                          vbar_fn=lambda tk, xk: 20.0)
    g0 = TRUCK.s0 + 1.1 * 20.0 + 200.0
    assert r.cutin_times[0] == 0.0
    assert r.gap[0] == pytest.approx((g0 - c.cutter.length) / 2, rel=1e-9)


def test_first_cutin_time_is_exponential():
    # constant gap, constant rate: P(no cut-in within T) = exp(-lambda T)
    t = np.arange(0.0, 60.5, 0.5)
    x = 20.0 * t
    p = params(0.8, budget=30.0)
    c = CutinParams(rate_safe=1 / 120, ell=1e9, t_ref=1.1)          # ell huge -> rate ~ rate_safe
    rng = np.random.default_rng(1)
    n, hits = 400, 0
    for _ in range(n):
        r = simulate_absorber(t, x, TRUCK, p, c, rng=rng, dt=0.5, record_every=1000,
                              vbar_fn=lambda tk, xk: 20.0)
        hits += bool(r.cutin_times)
    p_hit = 1 - np.exp(-60.5 / 120)
    assert hits / n == pytest.approx(p_hit, abs=3 * np.sqrt(p_hit * (1 - p_hit) / n))


# ---------------------------------------------------------------- integral action
def pi_params(rho, budget=200.0):
    k_g, k_i = pi_gains(W / 5, 0.7)
    return AbsorberParams(rho=rho, k_g=k_g, k_i=k_i, t_min=1.1, swing_budget=budget)


def test_pi_closed_forms_reduce_and_match_hand_value():
    assert transfer(W, 0.7, 0.01, 0.0) == pytest.approx(complex((0.7 * 1j * W + 0.01) / (1j * W + 0.01)))
    assert gap_swing(2.0, W, 0.7, 0.01, 0.0) == pytest.approx(0.3 * 2.0 / np.hypot(W, 0.01))
    k_g, k_i = pi_gains(W / 5, 0.7)
    assert abs(transfer(W, 0.8, k_g, k_i)) == pytest.approx(abs(-0.76 + 0.28j) / abs(-0.96 + 0.28j))


def test_pi_removes_mean_speed_offset():
    t = np.arange(0.0, 6000.5, 0.5)
    x = 20.0 * t
    p = pi_params(0.8)
    r = simulate_absorber(t, x, TRUCK, p, dt=0.2, record_every=5, vbar_fn=lambda tk, xk: 21.0)
    g_eq = TRUCK.s0 + p.t_min * 21.0 + p.swing_budget
    assert abs(r.gap[-1] - g_eq) < 0.5                        # proportional-only would sit 20+ m off
    assert mean_offset(1.0, 0.8, p.k_g, p.k_i) == 0.0


def test_pi_sine_response_matches_transfer_function():
    t, x = sine_leader(t_end=9000.0)
    p = pi_params(0.6)
    r = simulate_absorber(t, x, TRUCK, p, dt=0.2, record_every=5, vbar_fn=lambda tk, xk: 20.0)
    late = r.t > 5000
    amp_v = (r.v[late].max() - r.v[late].min()) / 2
    amp_g = (r.gap[late].max() - r.gap[late].min()) / 2
    assert amp_v / 2.0 == pytest.approx(abs(transfer(W, 0.6, p.k_g, p.k_i)), rel=0.03)
    assert amp_g == pytest.approx(float(gap_swing(2.0, W, 0.6, p.k_g, p.k_i)), rel=0.03)


# ---------------------------------------------------------------- switched absorption
def test_switched_absorber_drives_as_idm_below_switch_and_absorbs_above():
    t, x = sine_leader(v0=15.0, amp=2.0, t_end=3000.0)
    sw = replace(pi_params(0.6), v_switch=19.0)                         # vbar 15 < 19: never absorbs
    r_sw = simulate_absorber(t, x, TRUCK, sw, dt=0.2, record_every=5, vbar_fn=lambda tk, xk: 15.0)
    r_idm = simulate_absorber(t, x, TRUCK, None, dt=0.2, record_every=5)
    assert not r_sw.active.any()
    assert np.allclose(r_sw.v, r_idm.v, atol=1e-9)
    on = replace(pi_params(0.6), v_switch=10.0)                         # vbar 15 > 10: always absorbs
    r_on = simulate_absorber(t, x, TRUCK, on, dt=0.2, record_every=5, vbar_fn=lambda tk, xk: 15.0)
    assert r_on.active.all()


def test_switch_hysteresis_prevents_flicker():
    t = np.arange(0.0, 2000.5, 0.5)
    x = 20.0 * t
    def vb(tk, xk):
        return 19.0 + 0.3 * np.sin(tk / 20.0)                          # wobbles inside the band

    p = replace(pi_params(0.8), v_switch=19.0, switch_band=1.0)
    r = simulate_absorber(t, x, TRUCK, p, dt=0.2, record_every=1, vbar_fn=vb)
    assert np.sum(np.diff(r.active.astype(int)) != 0) <= 1


def test_noisy_idm_truck_matches_noisy_microsim_string():
    """With the same noise, a human-driven truck is the same in both simulators (Experiment B relies on it)."""
    t = np.arange(0, 600, 0.5)
    x = np.cumsum(np.full_like(t, 12.0) + 3.0 * np.sin(2 * np.pi * t / 300.0)) * 0.5
    steps = len(np.arange(t[0], t[-1] + 1e-9, 0.1))
    noise = 0.2 * np.random.default_rng(8).standard_normal(steps)
    a = simulate_absorber(t, x, TRUCK, dt=0.1, noise_series=noise)
    s = simulate_string(t, x, [TRUCK], dt=0.1, noise_series=noise[:, None])
    assert np.abs(a.x - s.x[:, 1]).max() < 1e-6


def test_absorber_noise_series_zero_changes_nothing_and_shape_is_checked():
    t = np.arange(0, 300, 0.5)
    x = 10.0 * t
    steps = len(np.arange(t[0], t[-1] + 1e-9, 0.1))
    base = simulate_absorber(t, x, TRUCK, dt=0.1)
    zero = simulate_absorber(t, x, TRUCK, dt=0.1, noise_series=np.zeros(steps))
    assert np.array_equal(base.x, zero.x)
    with pytest.raises(ValueError):
        simulate_absorber(t, x, TRUCK, dt=0.1, noise_series=np.zeros(steps - 1))