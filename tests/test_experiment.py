"""Tests for experiment.py: the shared set-up and measurement of the queue experiments."""
import numpy as np
import pytest

from dataclasses import replace

from platoonwave import config
from platoonwave.energy import MILE, TRUCK_ENERGY_AFFINE, steady_gal_per_mile, trip_energy
from platoonwave.experiment import (
    A_CLEAR, V_CLEAR, composition, count_columns, equal_distance_saving, equal_state_saving, extend_leader,
    kinetic_gal, section_fuel, vbar_with_extension,
)


def congested_leader():
    t = np.arange(0.0, 600.0, 4.0)
    v = 8.0 + 3.0 * np.sin(2 * np.pi * t / 300.0)
    return t, np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * 4.0)]


def test_extension_joins_smoothly_and_ends_cruising():
    lt, lx = congested_leader()
    et, ex = extend_leader(lt, lx, n_behind=50)
    v = np.diff(ex) / np.diff(et)
    n = len(lt)
    assert np.array_equal(et[:n], lt) and np.array_equal(ex[:n], lx)     # the data are untouched
    assert np.all(np.diff(et) > 0) and np.all(v > 0)
    assert abs(v[n - 1] - v[n - 2]) < A_CLEAR * 4.0 + 0.5                 # no jump in speed at the join
    assert np.all(np.abs(np.diff(v[n:])) <= A_CLEAR + 1e-9)               # gentle speed-up
    assert v[-1] == pytest.approx(V_CLEAR)
    assert et[-1] - lt[-1] >= 3.0 * 50                                   # long enough to reach the last vehicle


def test_vbar_follows_the_data_then_the_leader():
    lt, lx = congested_leader()
    et, ex = extend_leader(lt, lx, n_behind=10)
    vb = vbar_with_extension(lambda t, x: 7.0, et, ex, float(lt[-1]), window_s=180.0)
    assert vb(100.0, 0.0) == 7.0
    assert vb(float(et[-1]), 0.0) == pytest.approx(V_CLEAR, abs=0.05)    # one window after the speed-up ends


def test_equal_distance_saving_is_zero_for_identical_runs():
    assert equal_distance_saving(2.0, 5000.0, 2.0, 5000.0, 0.03) == 0.0


def test_a_starting_offset_is_not_charged():
    """A queue that starts 80 m further back but covers the same distance saved nothing and lost nothing.

    Comparing end positions instead would charge it 80 m of cruising fuel (the bug this replaces).
    """
    x0_base, x0 = 0.0, -80.0
    x1_base, x1 = 20_000.0, 20_000.0 - 80.0
    assert equal_distance_saving(3.0, x1_base - x0_base, 3.0, x1 - x0, 0.03) == 0.0


def test_extra_distance_is_credited_at_cruising_fuel():
    rate = 0.03                                   # gal/mi at cruise
    extra = 0.5 * MILE                            # the run travelled half a mile more ...
    gal = 3.0 + 0.5 * rate                        # ... and burned exactly the cruising fuel for it
    assert equal_distance_saving(3.0, 10_000.0, gal, 10_000.0 + extra, rate) == pytest.approx(0.0)


def test_composition_matches_the_truck_share():
    mix = composition(20_000, 0.3, np.random.default_rng(0))
    assert np.mean([p is config.TRUCK for p in mix]) == pytest.approx(0.3, abs=0.01)

# ---------------------------------------------------------------------------
# Counting fuel up to the end of the measured section
# ---------------------------------------------------------------------------
DT = 0.2


def trace(v: np.ndarray, x0: float = 0.0):
    """Positions and accelerations of a speed trace sampled every DT."""
    x = x0 + np.r_[0.0, np.cumsum(v[:-1]) * DT]
    return x, v, np.gradient(v, DT)


def test_section_fuel_cuts_at_the_first_sample_past_the_end():
    x, v, a = trace(np.full(500, 10.0))                    # 2 m per step
    out = section_fuel(x, v, a, DT, TRUCK_ENERGY_AFFINE, x_end=501.0)
    m = int(np.searchsorted(x, 501.0))
    assert x[m - 1] < 501.0 <= x[m]
    assert out["gallons_sec"] == pytest.approx(trip_energy(v[:m], a[:m], DT, TRUCK_ENERGY_AFFINE)["gallons"])
    assert out["dist_sec"] == pytest.approx(x[m] - x[0])
    assert out["v_sec"] == 10.0
    assert out["ke_gal_sec"] == pytest.approx(kinetic_gal(TRUCK_ENERGY_AFFINE, 10.0))


def test_section_fuel_times_the_crossing_between_samples():
    x, v, a = trace(np.full(500, 10.0))                    # 2 m per 0.2 s step, starting at x = 0
    assert section_fuel(x, v, a, DT, TRUCK_ENERGY_AFFINE, x_end=501.0)["t_sec"] == pytest.approx(50.1)
    late, _, _ = trace(np.r_[np.zeros(25), np.full(475, 10.0)])   # waits 5 s before moving
    assert section_fuel(late, v, a, DT, TRUCK_ENERGY_AFFINE, x_end=501.0)["t_sec"] == pytest.approx(55.0, abs=0.25)


def test_section_fuel_refuses_a_vehicle_that_never_reaches_the_end():
    x, v, a = trace(np.full(50, 10.0))
    with pytest.raises(ValueError):
        section_fuel(x, v, a, DT, TRUCK_ENERGY_AFFINE, x_end=x[-1] + 1.0)


def test_kinetic_gal_is_the_fuel_to_reach_the_speed():
    """Without drag, rolling resistance or idling, speeding up from rest burns exactly kinetic_gal."""
    veh = replace(TRUCK_ENERGY_AFFINE, cda_m2=1e-12, c_rr=0.0, idle_gal_per_h=0.0)
    v = np.minimum(np.arange(0, 200) * DT * 0.5, 20.0)      # 0.5 m/s^2 to 20 m/s, then cruise
    a = np.r_[np.diff(v) / DT, 0.0]                         # forward differences: the work sums exactly
    work_gal = trip_energy(v, a, DT, veh)["gallons"]
    assert work_gal == pytest.approx(kinetic_gal(veh, 20.0), rel=0.03)


def test_equal_state_saving_credits_leaving_faster():
    k_fast, k_slow = kinetic_gal(TRUCK_ENERGY_AFFINE, 12.0), kinetic_gal(TRUCK_ENERGY_AFFINE, 10.0)
    same = equal_distance_saving(1.0, 9000.0, 1.0, 9000.0, 0.15)
    assert equal_state_saving(1.0, 9000.0, k_slow, 1.0, 9000.0, k_slow, 0.15) == same == 0.0
    assert equal_state_saving(1.0, 9000.0, k_slow, 1.0, 9000.0, k_fast, 0.15) == pytest.approx(k_fast - k_slow)
    assert equal_state_saving(1.0, 9000.0, k_fast, 1.0, 9000.0, k_slow, 0.15) == pytest.approx(k_slow - k_fast)


def test_a_difference_after_the_section_counts_only_in_the_whole_run():
    """Two runs identical up to the end of the section that differ only in the speed-up after it (the
    made-up ending): the section count sees no saving, the whole-run count does."""
    congested = 8.0 + 2.0 * np.sin(np.arange(3000) * DT * 2 * np.pi / 120)
    steps = DT * np.arange(1, 1501)
    veh = TRUCK_ENERGY_AFFINE
    runs = {name: trace(np.r_[congested, np.minimum(congested[-1] + rate * steps, V_CLEAR)])
            for name, rate in (("sharp", 1.5), ("gentle", 0.3))}
    x_end = float(runs["gentle"][0][len(congested) - 10])            # inside the identical part
    sec = {k: section_fuel(*r, DT, veh, x_end) for k, r in runs.items()}
    s_sec = equal_state_saving(sec["sharp"]["gallons_sec"], sec["sharp"]["dist_sec"], sec["sharp"]["ke_gal_sec"],
                               sec["gentle"]["gallons_sec"], sec["gentle"]["dist_sec"], sec["gentle"]["ke_gal_sec"],
                               sec["gentle"]["ss_gal_per_mi_sec"])
    assert s_sec == 0.0
    whole = {k: trip_energy(v, a, DT, veh)["gallons"] for k, (_, v, a) in runs.items()}
    dist = {k: x[-1] - x[0] for k, (x, _, _) in runs.items()}
    assert sec["gentle"]["gallons_sec"] < whole["gentle"]
    s_whole = equal_distance_saving(whole["sharp"], dist["sharp"], whole["gentle"], dist["gentle"],
                                    steady_gal_per_mile(veh, V_CLEAR))
    assert abs(s_whole) > 1e-3


def test_count_columns_names_both_counts_and_nothing_else():
    assert count_columns("section")["gallons"] == "gallons_sec"
    assert count_columns("whole") == {"gallons": "gallons", "dist": None, "ss": "ss_gal_per_mi", "ke": None}
    with pytest.raises(ValueError):
        count_columns("partial")