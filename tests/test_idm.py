"""Tests for platoonwave.idm. Run from the repo root with:  pytest -q

Each test states a physical or mathematical fact the model must satisfy.
"""
import numpy as np
import pytest

from platoonwave.idm import (
    IDMParams,
    equilibrium_gap,
    equilibrium_speed,
    idm_accel,
)

from platoonwave.stability import (
    linearize,
    string_stability_margin,
    transfer_magnitude,
)

P = IDMParams()  # literature defaults (Treiber et al. 2000)
SPEEDS = [1.0, 5.0, 12.0, 20.0, 28.0]


# --- Acceleration: basic physical behaviour --------------------------------------

def test_empty_road_accelerates_at_a():
    """A stopped car with nothing ahead pulls away at its maximum acceleration."""
    assert idm_accel(0.0, 1e6, 0.0, P) == pytest.approx(P.a, rel=1e-6)


def test_no_acceleration_at_desired_speed_on_empty_road():
    assert idm_accel(P.v0, 1e6, 0.0, P) == pytest.approx(0.0, abs=1e-6)


def test_brakes_when_too_close():
    v = 15.0
    assert idm_accel(v, 0.5 * equilibrium_gap(v, P), 0.0, P) < 0


def test_closing_faster_means_more_braking():
    v, s = 15.0, float(equilibrium_gap(15.0, P))
    accels = idm_accel(v, s, np.array([-2.0, 0.0, 2.0, 5.0]), P)
    assert np.all(np.diff(accels) < 0)


def test_zero_gap_is_finite():
    """The gap floor prevents division by zero when vehicles touch."""
    acc = idm_accel(5.0, 0.0, 0.0, P)
    assert np.isfinite(acc) and acc < 0


def test_vectorised_matches_scalar():
    v = np.array([0.0, 5.0, 20.0])
    s = np.array([3.0, 15.0, 60.0])
    dv = np.array([0.0, 1.0, -1.0])
    vec = idm_accel(v, s, dv, P)
    loop = [idm_accel(v[i], s[i], dv[i], P) for i in range(3)]
    assert np.allclose(vec, loop)


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        IDMParams(T=-1.0)
    with pytest.raises(ValueError):
        IDMParams(s0=-0.5)


# --- Equilibrium ------------------------------------------------------------------

@pytest.mark.parametrize("v", SPEEDS)
def test_equilibrium_has_zero_acceleration(v):
    assert idm_accel(v, equilibrium_gap(v, P), 0.0, P) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("v", SPEEDS)
def test_equilibrium_speed_inverts_gap(v):
    assert equilibrium_speed(float(equilibrium_gap(v, P)), P) == pytest.approx(v, abs=1e-8)


def test_equilibrium_gap_increases_with_speed():
    assert np.all(np.diff(equilibrium_gap(np.linspace(0, 30, 50), P)) > 0)


def test_jam_gap_gives_zero_speed():
    assert equilibrium_speed(P.s0, P) == 0.0
    assert equilibrium_speed(0.5 * P.s0, P) == 0.0


def test_equilibrium_gap_rejects_speed_at_or_above_v0():
    with pytest.raises(ValueError):
        equilibrium_gap(P.v0, P)


# --- Linearization and string stability -------------------------------------------

@pytest.mark.parametrize("v", [3.0, 15.0, 25.0])
def test_linearization_matches_finite_differences(v):
    s, h = float(equilibrium_gap(v, P)), 1e-6
    f_s = (idm_accel(v, s + h, 0, P) - idm_accel(v, s - h, 0, P)) / (2 * h)
    f_v = (idm_accel(v + h, s, 0, P) - idm_accel(v - h, s, 0, P)) / (2 * h)
    f_dV = -(idm_accel(v, s, h, P) - idm_accel(v, s, -h, P)) / (2 * h)  # dV = -dv
    assert np.allclose(linearize(v, P), (f_s, f_dV, f_v), rtol=1e-5)


@pytest.mark.parametrize("v", SPEEDS)
def test_partial_derivative_signs(v):
    f_s, f_dV, f_v = linearize(v, P)
    assert f_s > 0 and f_dV > 0 and f_v < 0


def test_transfer_function_is_one_at_zero_frequency():
    """A constant change in leader speed is matched exactly in steady state."""
    assert transfer_magnitude(0.0, 15.0, P) == pytest.approx(1.0)


def test_high_frequency_jitter_is_filtered():
    assert transfer_magnitude(2.0, 15.0, P) < 0.5


def test_default_idm_unstable_in_congestion_stable_at_highway_speed():
    assert string_stability_margin(10.0, P) < 0
    assert string_stability_margin(28.0, P) > 0


@pytest.mark.parametrize("v", [8.0, 15.0])
def test_amplified_band_matches_margin(v):
    """|G| > 1 exactly for omega < sqrt(-2 * margin) (derived in the write-up)."""
    w_c = np.sqrt(-2.0 * string_stability_margin(v, P))
    assert transfer_magnitude(0.9 * w_c, v, P) > 1.0
    assert transfer_magnitude(1.1 * w_c, v, P) < 1.0


def _simulated_amplitude_ratio(v_e, omega, amp=0.02, dt=0.02, periods=20):
    """Drive one IDM follower with a small sinusoidal leader; return output/input amplitude."""
    s_e = float(equilibrium_gap(v_e, P))
    t = np.arange(int(periods * 2 * np.pi / omega / dt)) * dt
    v_lead = v_e + amp * np.sin(omega * t)
    x_lead = s_e + P.length + np.cumsum(v_lead) * dt
    x, v, out = 0.0, v_e, np.empty_like(t)
    for k in range(len(t)):
        acc = idm_accel(v, x_lead[k] - P.length - x, v - v_lead[k], P)
        v_new = v + acc * dt
        x += 0.5 * (v + v_new) * dt
        v = v_new
        out[k] = v
    tail = out[len(out) // 2:]
    return (tail.max() - tail.min()) / (2 * amp)


@pytest.mark.parametrize("v_e,omega", [(8.0, 0.1), (25.0, 0.3)])
def test_transfer_function_predicts_simulation(v_e, omega):
    """Linear theory matches a nonlinear simulation for small oscillations."""
    assert _simulated_amplitude_ratio(v_e, omega) == pytest.approx(
        transfer_magnitude(omega, v_e, P), rel=0.01)