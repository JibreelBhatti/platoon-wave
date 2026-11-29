"""Tests for wavex.py on synthetic fields (no data files needed)."""
import numpy as np
import pytest

from platoonwave.wavex import (
    SpeedField, _fill_runs, fill_gaps, orient_and_trim, virtual_leader, wave_stats,
)

DT, DX = 4.0, 32.0


def make_field(v):
    return SpeedField(v=v, dt_s=DT, dx_m=DX, date="synthetic", frac_filled=0.0, frac_hole=float(np.isnan(v).mean()))


def traveling_wave(n_t=3600, n_x=187, v0=20.0, amp=3.0, period=600.0, c=5.6):
    """v = v0 + amp*sin(2pi (t + x/c)/period): the pattern moves toward decreasing x (upstream) at speed c."""
    t = np.arange(n_t)[:, None] * DT
    x = np.arange(n_x)[None, :] * DX
    return v0 + amp * np.sin(2 * np.pi * (t + x / c) / period)


def test_orient_flips_when_col0_downstream():
    v = np.arange(12.0).reshape(2, 6)
    out = orient_and_trim(v, 4, True)
    assert out.shape == (2, 4)
    assert list(out[0]) == [3, 2, 1, 0]
    assert list(orient_and_trim(v, 4, False)[0]) == [0, 1, 2, 3]


def test_fill_runs_short_filled_long_left_and_edges_left():
    a = np.array([np.nan, 1, np.nan, 3, np.nan, np.nan, np.nan, 7, np.nan])
    out = _fill_runs(a, 2)
    assert out[2] == pytest.approx(2.0)          # short interior gap filled linearly
    assert np.isnan(out[4:7]).all()              # run of 3 > max_gap stays whole, not half-filled
    assert np.isnan(out[0]) and np.isnan(out[-1])  # edge runs untouched


def test_fill_gaps_reports_filled_mask():
    v = np.full((10, 6), 5.0)
    v[3, 2] = np.nan
    f, was = fill_gaps(v, 2, 2)
    assert f[3, 2] == pytest.approx(5.0) and was[3, 2] and was.sum() == 1


def test_uniform_field_leader_moves_at_field_speed():
    f = make_field(np.full((3600, 187), 25.0))
    t, x, v = virtual_leader(f, 100.0, 0.0, 1.0)
    assert np.allclose(np.diff(x), 25.0)
    assert x[-1] > f.x_max - 2 * 25.0            # runs to the downstream edge
    assert np.allclose(v, 25.0)


def test_leader_raises_on_hole():
    v = np.full((3600, 187), 25.0)
    v[40:60, 80:100] = np.nan
    with pytest.raises(ValueError):
        virtual_leader(make_field(v), 100.0, 0.0, 1.0)


def test_leader_follows_time_varying_speed():
    # v depends on t only: exact solution x(t) = integral of v
    n_t, n_x = 3600, 187
    t = np.arange(n_t)[:, None] * DT
    v = 20.0 + 5.0 * np.sin(2 * np.pi * t / 600.0) + np.zeros((1, n_x))
    f = make_field(v)
    tt, xx, _ = virtual_leader(f, 0.0, 0.0, 1.0)
    exact = 20.0 * tt + 5.0 * 600.0 / (2 * np.pi) * (1 - np.cos(2 * np.pi * tt / 600.0))
    assert np.max(np.abs(xx - exact)) < 1.0      # Heun: sub-metre over several minutes


def test_wave_stats_recover_known_wave():
    f = make_field(traveling_wave(period=600.0, amp=3.0, c=5.6))
    s = wave_stats(f)
    assert s.period_s == pytest.approx(600.0, rel=0.05)
    assert s.wave_speed_ms == pytest.approx(5.6, rel=0.05)
    assert s.amplitude_ms == pytest.approx(3.0 / np.sqrt(2), rel=0.05)  # std of a sine: amp/sqrt(2)


def test_trailing_field_mean_ignores_missing_and_uses_window():
    from platoonwave.wavex import mean_speed_lookup, trailing_field_mean
    v = np.tile(np.arange(10.0)[:, None], (1, 4))          # speed = row index, same in every column
    v[5, 2] = np.nan
    f = make_field(v)
    m = trailing_field_mean(f, window_s=3 * DT)            # 3 rows
    assert m[6, 0] == pytest.approx((4 + 5 + 6) / 3)
    assert m[6, 2] == pytest.approx((4 + 6) / 2)           # the missing entry is skipped, not counted as zero
    assert m[0, 0] == 0.0                                   # shorter window at the start
    look = mean_speed_lookup(f, 3 * DT)
    assert look(6 * DT, -50.0) == pytest.approx(m[6, 0])   # positions before the segment clamp to x = 0