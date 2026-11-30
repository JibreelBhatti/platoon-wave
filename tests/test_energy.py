"""Tests for energy.py."""
import numpy as np
import pytest

from platoonwave.config import ECON, V_REF
from platoonwave.energy import (
    CAR_ENERGY, CAR_ENERGY_AFFINE, MILE, TRUCK_ENERGY, TRUCK_ENERGY_AFFINE, acceleration, affine, calibrate_beta,
    factorial, trip_energy, steady_gal_per_mile, wheel_power, G,
)


def test_constant_speed_work_is_force_times_distance():
    v, dt, n = 25.0, 0.1, 1000
    e = trip_energy(np.full(n, v), np.zeros(n), dt, TRUCK_ENERGY)
    force = TRUCK_ENERGY.mass_kg * G * TRUCK_ENERGY.c_rr + 0.5 * 1.2 * TRUCK_ENERGY.cda_m2 * v**2
    assert e["wheel_pos_J"] == pytest.approx(force * v * n * dt)
    assert e["brake_J"] == 0.0
    assert e["miles"] == pytest.approx(v * n * dt / MILE)


def test_beta_reproduces_delta_ref_at_reference_speed():
    n, dt = 100, 1.0
    v, a = np.full(n, V_REF), np.zeros(n)
    beta = calibrate_beta()
    base = trip_energy(v, a, dt, TRUCK_ENERGY)["gallons"]
    coupled = trip_energy(v, a, dt, TRUCK_ENERGY, beta)["gallons"]
    assert 1 - coupled / base == pytest.approx(ECON.savings_coupled)
    assert 0 < beta < 0.2


def test_sine_cycle_mean_cubic_speed_and_zero_net_kinetic_energy():
    vbar, amp, w = 20.0, 4.0, 2 * np.pi / 600
    t = np.linspace(0, 600, 600_001)[:-1]
    v = vbar + amp * np.sin(w * t)
    a = amp * w * np.cos(w * t)
    assert np.mean(v**3) == pytest.approx(vbar**3 + 1.5 * vbar * amp**2, rel=1e-9)
    inertial = np.sum(TRUCK_ENERGY.mass_kg * a * v) * (t[1] - t[0])
    assert abs(inertial) < 1e-6 * TRUCK_ENERGY.mass_kg * vbar**2


def test_braking_is_not_recovered_and_fuel_nonnegative():
    v = np.r_[np.full(100, 25.0), np.linspace(25, 5, 100), np.full(100, 5.0)]
    a = acceleration(v, 0.1)
    e = trip_energy(v, a, 0.1, TRUCK_ENERGY)
    assert e["brake_J"] > 0 and e["gallons"] > 0
    p = wheel_power(v, a, TRUCK_ENERGY)
    assert e["wheel_pos_J"] == pytest.approx(np.sum(np.maximum(p, 0)) * 0.1)


def test_smoother_trace_uses_less_fuel_at_same_mean():
    t = np.arange(0, 1200, 0.1)
    w = 2 * np.pi / 600
    rough = 15 + 8 * np.sin(w * t)
    smooth = 15 + 4 * np.sin(w * t)
    for veh in (TRUCK_ENERGY, CAR_ENERGY):
        f_r = trip_energy(rough, acceleration(rough, 0.1), 0.1, veh)["gal_per_100mi"]
        f_s = trip_energy(smooth, acceleration(smooth, 0.1), 0.1, veh)["gal_per_100mi"]
        assert f_s < f_r


def test_factorial_identity():
    d = factorial(10.0, 9.0, 9.5, 8.2)
    assert d["coupling"] + d["smoothing"] + d["interaction"] == pytest.approx(d["total"])
    assert d["interaction"] == pytest.approx(9.0 + 9.5 - 10.0 - 8.2)


def test_plausible_highway_fuel_economy():
    # loaded class 8 truck at 65 mph should be roughly 5-8 mpg; midsize car at 65 mph roughly 25-40 mpg
    n = 1000
    t_mpg = 1 / (trip_energy(np.full(n, V_REF), np.zeros(n), 1.0, TRUCK_ENERGY)["gal_per_100mi"] / 100)
    c_mpg = 1 / (trip_energy(np.full(n, V_REF), np.zeros(n), 1.0, CAR_ENERGY)["gal_per_100mi"] / 100)
    assert 5 < t_mpg < 8.5 and 25 < c_mpg < 45, (t_mpg, c_mpg)


# ---------------------------------------------------------------- affine fuel model
def test_affine_matches_proportional_at_steady_reference_speed():
    n = 1000
    v, a = np.full(n, V_REF), np.zeros(n)
    for prop, aff in ((TRUCK_ENERGY, TRUCK_ENERGY_AFFINE), (CAR_ENERGY, CAR_ENERGY_AFFINE)):
        assert trip_energy(v, a, 1.0, aff)["gallons"] == pytest.approx(trip_energy(v, a, 1.0, prop)["gallons"])
        assert aff.efficiency > prop.efficiency          # incremental efficiency exceeds the average one


def test_affine_burns_idle_fuel_when_stopped():
    n, dt = 3600, 1.0                                    # one hour standing still
    e = trip_energy(np.zeros(n), np.zeros(n), dt, TRUCK_ENERGY_AFFINE)
    assert e["gallons"] == pytest.approx(0.8)
    assert trip_energy(np.zeros(n), np.zeros(n), dt, TRUCK_ENERGY)["gallons"] == 0.0


def test_affine_shrinks_percentage_saving_from_smoothing():
    t = np.arange(0, 1200, 0.1)
    w = 2 * np.pi / 600
    rough, smooth = 12 + 8 * np.sin(w * t), 12 + 4 * np.sin(w * t)
    def saving(veh):
        f_r = trip_energy(rough, acceleration(rough, 0.1), 0.1, veh)["gallons"]
        f_s = trip_energy(smooth, acceleration(smooth, 0.1), 0.1, veh)["gallons"]
        return 1 - f_s / f_r
    assert 0 < saving(TRUCK_ENERGY_AFFINE) < saving(TRUCK_ENERGY)


def test_affine_rejects_idle_above_highway_rate():
    with pytest.raises(ValueError):
        affine(TRUCK_ENERGY, 50.0)

def test_steady_gal_per_mile_matches_mpg_scale():
    gpm = steady_gal_per_mile(TRUCK_ENERGY, V_REF)
    e = trip_energy(np.full(500, V_REF), np.zeros(500), 0.2, TRUCK_ENERGY)
    assert gpm == pytest.approx(e["gallons"] / e["miles"])
    assert steady_gal_per_mile(TRUCK_ENERGY_AFFINE, 2.0) > steady_gal_per_mile(TRUCK_ENERGY, 2.0)   # idle fuel at crawl