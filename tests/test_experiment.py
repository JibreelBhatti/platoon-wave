"""Tests for experiment.py: the shared set-up and measurement of the queue experiments."""
import numpy as np
import pytest

from platoonwave import config
from platoonwave.energy import MILE
from platoonwave.experiment import (
    A_CLEAR, V_CLEAR, composition, equal_distance_saving, extend_leader, vbar_with_extension,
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