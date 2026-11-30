"""Tests for platoonwave.sim. Run from the repo root with:  pytest -q

Three kinds of checks:
  1. bookkeeping invariants (gaps add up, nobody collides or reverses)
  2. numerical accuracy (results don't depend on the time step)
  3. agreement with the linear stability theory derived for idm.py
"""
import numpy as np
import pytest

from platoonwave.idm import IDMParams, equilibrium_gap
from platoonwave.microsim import (
    OUNoise,
    Perturbation,
    simulate_ring,
    simulate_string,
    speed_spread,
)
from platoonwave.stability import transfer_magnitude, ring_mode_growth_rates

P = IDMParams()                       # literature defaults: unstable on the classic ring
STABLE = IDMParams(T=1.6, a=1.5)      # stable on the same ring (all mode growth rates < 0)
N, L = 22, 260.0                      # the classic ring-road experiment


def ring_gaps(res, params):
    """Bumper-to-bumper gaps (T, N) on a ring; vehicle i follows i+1, the last follows 0."""
    lengths = np.array([p.length for p in params])
    lead_x = np.c_[res.x[:, 1:], res.x[:, :1] + res.ring_length]
    return lead_x - res.x - np.roll(lengths, -1)


# --- Ring road: bookkeeping ---------------------------------------------------------

def test_uniform_ring_stays_uniform():
    """With no disturbance, an equilibrium ring never changes (catches indexing bugs)."""
    res = simulate_ring([P] * N, L, t_end=200, record_every=10)
    assert speed_spread(res) < 1e-9


def test_ring_gaps_always_add_up_to_circumference():
    params = [P] * N
    res = simulate_ring(params, L, t_end=300, perturb=Perturbation(0, 10, 2.0), record_every=10)
    total = ring_gaps(res, params).sum(axis=1) + N * P.length
    assert np.allclose(total, L)


def test_ring_no_collisions_and_no_reversing():
    params = [P] * N
    res = simulate_ring(params, L, t_end=900, perturb=Perturbation(0, 10, 2.0), record_every=10)
    assert ring_gaps(res, params).min() > 0
    assert res.v.min() >= 0


def test_record_every_controls_output_size():
    res = simulate_ring([P] * N, L, t_end=10, dt=0.1, record_every=10)
    assert res.x.shape == (11, N) and res.t[1] == pytest.approx(1.0)


def test_controller_overrides_idm():
    """A controller that commands zero acceleration holds that vehicle's speed fixed."""
    hold = {3: lambda i, v, gap, v_lead, t: 0.0}
    res = simulate_ring([P] * N, L, t_end=60, perturb=Perturbation(0, 5, 2.0), controllers=hold)
    assert np.allclose(res.v[:, 3], res.v[0, 3])


# --- Ring road: physics and theory ----------------------------------------------------

def test_ring_growth_matches_linear_theory():
    """Early on, a tiny brake tap grows at the predicted fastest ring-mode rate."""
    predicted = ring_mode_growth_rates(N, L, P).max()
    res = simulate_ring([P] * N, L, t_end=400, perturb=Perturbation(0, 5, 1.0, decel=0.02),
                        record_every=10)
    window = (res.t >= 100) & (res.t <= 350)
    measured = np.polyfit(res.t[window], np.log(res.v[window].std(axis=1)), 1)[0]
    assert predicted > 0
    assert measured == pytest.approx(predicted, rel=0.15)


def test_unstable_ring_develops_stop_and_go():
    res = simulate_ring([P] * N, L, t_end=1200, perturb=Perturbation(0, 10, 2.0), record_every=10)
    late = res.t > 900
    assert speed_spread(res, 900) > 1.5
    assert (res.v[late] < 0.1).mean() > 0.05          # vehicles come to full stops


def test_stable_ring_damps_brake_tap():
    assert ring_mode_growth_rates(N, L, STABLE).max() < 0
    res = simulate_ring([STABLE] * N, L, t_end=400, perturb=Perturbation(0, 10, 2.0), record_every=10)
    sd = res.v.std(axis=1)
    assert sd[-1] < 0.05 * sd[res.t == 20][0]


def test_ring_modes_come_in_mirror_pairs():
    """Patterns k and n-k are mirror images, so they grow at the same rate."""
    rates = ring_mode_growth_rates(N, L, P)
    assert np.allclose(rates, rates[::-1])


def test_wave_statistics_do_not_depend_on_time_step():
    stats = []
    for dt in (0.1, 0.05):
        res = simulate_ring([P] * N, L, t_end=1200, dt=dt, perturb=Perturbation(0, 10, 2.0),
                            record_every=int(round(1 / dt)))
        stats.append(speed_spread(res, 900))
    assert stats[0] == pytest.approx(stats[1], rel=0.03)


# --- Open-road string ------------------------------------------------------------------

def _sinusoidal_leader(v_e, omega, amp=0.02, t_end=1500.0, dt=0.05):
    t = np.arange(0, t_end, dt)
    v = v_e + amp * np.sin(omega * t)
    return t, np.cumsum(v) * dt


def test_constant_leader_keeps_string_in_equilibrium():
    t = np.arange(0, 120, 0.1)
    res = simulate_string(t, 15.0 * t, [P] * 10)
    assert np.abs(res.v[:, 1:] - 15.0).max() < 1e-6
    gaps = res.x[:, :-1] - res.x[:, 1:] - P.length
    assert np.allclose(gaps, float(equilibrium_gap(15.0, P)), atol=1e-6)


@pytest.mark.parametrize("v_e,omega", [(8.0, 0.1), (25.0, 0.1)])  # growing, then decaying
def test_string_amplification_matches_transfer_function(v_e, omega):
    """After n followers, a small wave's amplitude is |G|**n times the leader's."""
    t, x = _sinusoidal_leader(v_e, omega)
    res = simulate_string(t, x, [P] * 20, dt=0.05, record_every=4)
    tail = res.t > 900
    amp = (res.v[tail].max(axis=0) - res.v[tail].min(axis=0)) / 2
    G = transfer_magnitude(omega, v_e, P)
    assert amp[5] / amp[0] == pytest.approx(G**5, rel=0.03)
    assert amp[20] / amp[0] == pytest.approx(G**20, rel=0.03)


def test_mixed_vehicle_types_start_at_their_own_equilibrium_gaps():
    truck = IDMParams(T=2.0, a=0.4, length=20.0)
    params = [P, truck, P, truck]
    t = np.arange(0, 60, 0.1)
    res = simulate_string(t, 20.0 * t, params)
    lengths_ahead = np.array([5.0, P.length, truck.length, P.length])
    gaps0 = res.x[0, :-1] - res.x[0, 1:] - lengths_ahead
    expected = [float(equilibrium_gap(20.0, p)) for p in params]
    assert np.allclose(gaps0, expected)
    assert res.v.min() >= 0


# --- Open-road string: driver noise ----------------------------------------------------

def _wavy_leader(t_end=600.0):
    t = np.arange(0.0, t_end, 0.5)
    v = 12.0 + 4.0 * np.sin(2 * np.pi * t / 300.0)
    return t, np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * 0.5)]


def test_ou_noise_has_the_requested_spread_and_memory():
    dt, tau, sigma, n = 0.2, 2.0, 0.3, 200_000
    noise = OUNoise(1, sigma, tau, dt, np.random.default_rng(0))
    z = np.array([noise.step()[0] for _ in range(n)])
    assert z.std() == pytest.approx(sigma, rel=0.05)
    lag = int(tau / dt)                              # autocorrelation after tau is 1/e
    assert np.corrcoef(z[:-lag], z[lag:])[0, 1] == pytest.approx(np.exp(-1), abs=0.03)


def test_zero_noise_is_the_deterministic_model():
    truck = IDMParams(T=2.0, a=0.4, length=20.0)
    t, x = _wavy_leader()
    mix = [P, truck, P, P, truck]
    a = simulate_string(t, x, mix, dt=0.2)
    b = simulate_string(t, x, mix, dt=0.2, accel_noise=0.0, rng=np.random.default_rng(1))
    np.testing.assert_array_equal(a.x, b.x)


def test_noise_is_reproducible_and_changes_the_trajectories():
    t, x = _wavy_leader()
    a = simulate_string(t, x, [P] * 5, dt=0.2, accel_noise=0.2, rng=np.random.default_rng(3))
    b = simulate_string(t, x, [P] * 5, dt=0.2, accel_noise=0.2, rng=np.random.default_rng(3))
    c = simulate_string(t, x, [P] * 5, dt=0.2)
    np.testing.assert_array_equal(a.x, b.x)
    assert np.abs(a.x[-1, 1:] - c.x[-1, 1:]).max() > 0.1


def test_noise_needs_an_rng():
    t, x = _wavy_leader(60.0)
    with pytest.raises(ValueError):
        simulate_string(t, x, [P], dt=0.2, accel_noise=0.2)


def test_controlled_vehicles_ignore_the_noise():
    t, x = _wavy_leader(120.0)
    hold = {1: lambda i, v, gap, v_lead, t: 0.0}     # vehicle 1 keeps its speed exactly
    res = simulate_string(t, x, [P, P], dt=0.2, controllers=hold,
                          accel_noise=0.5, rng=np.random.default_rng(4))
    assert np.all(res.a[:, 2] == 0.0)


def test_noise_drawn_in_advance_matches_noise_drawn_on_the_fly():
    t, x = _wavy_leader()
    n, dt = 4, 0.2
    steps = len(np.arange(t[0], t[-1] + 1e-9, dt))
    gen = OUNoise(n, 0.2, 2.0, dt, np.random.default_rng(5))
    series = np.array([gen.step() for _ in range(steps)])
    a = simulate_string(t, x, [P] * n, dt=dt, accel_noise=0.2, rng=np.random.default_rng(5))
    b = simulate_string(t, x, [P] * n, dt=dt, noise_series=series)
    np.testing.assert_array_equal(a.x, b.x)


def test_a_queue_simulated_in_two_pieces_matches_the_whole():
    """Nobody reacts to the vehicles behind, so the back half can follow the front half's last vehicle."""
    t, x = _wavy_leader()
    dt, n = 0.2, 8
    steps = len(np.arange(t[0], t[-1] + 1e-9, dt))
    gen = OUNoise(n, 0.2, 2.0, dt, np.random.default_rng(6))
    series = np.array([gen.step() for _ in range(steps)])
    whole = simulate_string(t, x, [P] * n, dt=dt, noise_series=series)
    front = simulate_string(t, x, [P] * 4, dt=dt, noise_series=series[:, :4])
    back = simulate_string(front.t, front.x[:, 4], [P] * 4, lead_length=P.length, dt=dt,
                           noise_series=series[:, 4:])
    # the back half sees its leader's speed as a numerical derivative of position, so allow a few cm
    assert np.abs(back.x[:, 1:] - whole.x[:, 5:]).max() < 0.05


def test_noise_series_shape_is_checked():
    t, x = _wavy_leader(60.0)
    with pytest.raises(ValueError):
        simulate_string(t, x, [P] * 2, dt=0.2, noise_series=np.zeros((3, 2)))