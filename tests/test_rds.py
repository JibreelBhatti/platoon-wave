"""Tests for the detector-station (RDS) speed source in wavex.py."""
import numpy as np
import pandas as pd
import pytest

from platoonwave.config import MI_TO_M, MPH_TO_MS, RDSStations
from platoonwave.wavex import SpeedField, align_stations, load_rds, station_lookup, station_speed

# the two rows of the 62.1W station at one update, from 2024-07-09
ROW_A = ("{'3920': ['R3G-00I24-62.1W (499)- Lane1', 58.0, 7.0, 6.0], '3921': ['R3G-00I24-62.1W (499)- Lane2', 80.0, "
         "6.0, 4.0], '3922': ['R3G-00I24-62.1W (499)- Lane3', 72.0, 8.0, 14.0], '3923': ['R3G-00I24-62.1W (499)- "
         "Lane4', 69.0, 8.0, 11.0]}")
ROW_B = "{'4123': ['R3G-00I24-62.1W (499)- Lane5', 58.0, 8.0, 11.0]}"


def test_station_speed_weights_lanes_by_volume_across_rows():
    v, vol = station_speed([ROW_A, ROW_B])
    assert vol == 46.0
    assert v == pytest.approx((58 * 6 + 80 * 4 + 72 * 14 + 69 * 11 + 58 * 11) / 46)


def test_station_speed_skips_the_other_direction_and_missing_speeds():
    east = "{'1': ['R3G-00I24-62.1E (500)- Lane1', 30.0, 5.0, 50.0], '2': ['R3G-00I24-62.1W (499)- Lane1', 0.0, 0, 9]}"
    v, vol = station_speed([east, ROW_B])
    assert v == pytest.approx(58.0) and vol == 11.0
    assert station_speed([east]) == (None, 0.0)


def write_rds(path, records):
    """records: (seconds after 6:00, mile marker, speed mph) -> a csv in the archive's layout."""
    rows = []
    for t, mm, mph in records:
        stamp = (pd.Timestamp("2024-07-09 06:00:00") + pd.Timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S")
        lanes = {"1": [f"R3G-00I24-{mm:.1f}W (1)- Lane1", float(mph), 8.0, 10.0]}
        rows.append({"link_update_time": stamp + ".045959-05:00", "speed": mph, "occupancy": 8.0, "volume": 10.0,
                     "smooth_speed": mph, "smooth_occupancy": 8.0, "milemarker": mm, "lane_dict_text": str(lanes)})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_load_rds_measures_time_from_six_and_keeps_the_study_range(tmp_path):
    write_rds(tmp_path / "d.csv", [(30, 60.0, 50.0), (30, 80.0, 50.0), (-60, 60.0, 50.0), (60, 60.0, 40.0)])
    st = load_rds("2024-07-09", RDSStations(data_dir=tmp_path, milepost_min=55, milepost_max=66),
                  path=tmp_path / "d.csv")
    assert list(st.mm) == [60.0] and list(st.t_s) == [30.0, 60.0]       # 5:59 and mile 80 dropped
    np.testing.assert_allclose(st.v[:, 0], [50 * MPH_TO_MS, 40 * MPH_TO_MS])


def synthetic_field(n_t=1800, n_x=187, seed=0):
    """A non-periodic wave pattern travelling upstream at 5.6 m/s (12.5 mph)."""
    rng = np.random.default_rng(seed)
    dt, dx = 4.0, 0.02 * MI_TO_M
    base = pd.Series(rng.normal(size=n_t + 400)).rolling(20, min_periods=1, center=True).mean().to_numpy()
    tau = np.arange(n_t + 400) * dt
    t = np.arange(n_t)[:, None] * dt
    x = np.arange(n_x)[None, :] * dx
    v = 20.0 + 6.0 * np.interp(t + 800.0 + x / 5.6, tau, base)        # downstream (larger x) sees it first
    return SpeedField(v=v, dt_s=dt, dx_m=dx, date="2024-07-09", frac_filled=0.0, frac_hole=0.0)


def test_alignment_recovers_the_grid_mile_markers_and_lookup_matches_stations(tmp_path):
    field = synthetic_field()
    mm_x0 = 62.30                                       # mile marker of x = 0; westbound, so x runs to lower miles
    stations = [59.2, 60.0, 60.7, 61.5, 62.1]
    rng = np.random.default_rng(1)
    recs = []
    for t in np.arange(30.0, field.t_max, 30.0):
        for mm in stations:
            j = int(round((mm_x0 - mm) * MI_TO_M / field.dx_m))
            i = int(t // field.dt_s)
            v = field.v[max(0, i - 7): i + 1, j].mean() + rng.normal(0, 0.3)
            recs.append((t, mm, v / MPH_TO_MS))
    write_rds(tmp_path / "d.csv", recs)
    rds = RDSStations(data_dir=tmp_path, milepost_min=55, milepost_max=66)
    st = load_rds("2024-07-09", rds, path=tmp_path / "d.csv")
    fit = align_stations(field, st, rds, offsets=np.arange(60.5, 64.5, 0.01))
    assert fit["mm_x0"] == pytest.approx(mm_x0, abs=0.03) and fit["score"] > 0.9

    look = station_lookup(st, fit["mm_x0"], fit["downstream_sign"], window_s=180.0)
    t = 3000.0
    x_station = (fit["mm_x0"] - 60.7) * MI_TO_M
    k = np.searchsorted(st.t_s, t, side="right")
    recent = st.v[(st.t_s > t - 180.0) & (st.t_s <= t), list(st.mm).index(60.7)]
    assert k > 0 and look(t, x_station) == pytest.approx(recent.mean(), rel=0.02)
    mid = look(t, (fit["mm_x0"] - 60.35) * MI_TO_M)                  # halfway between 60.0 and 60.7
    ends = (look(t, (fit["mm_x0"] - 60.0) * MI_TO_M), look(t, x_station))
    assert min(ends) - 1e-9 <= mid <= max(ends) + 1e-9


def test_lookup_never_returns_nan_before_the_first_report_or_in_gaps():
    from platoonwave.wavex import StationSpeeds
    st = StationSpeeds(mm=np.array([60.0, 61.0]), t_s=np.array([30.0, 60.0, 400.0]),
                       v=np.array([[10.0, 12.0], [11.0, np.nan], [20.0, 22.0]]))
    look = station_lookup(st, 62.0, -1.0, window_s=60.0)
    assert look(0.0, 0.0) == pytest.approx(12.0)              # before 6:00:30: the first report
    assert np.isfinite(look(300.0, 0.0))                      # 300 s: reports older than 120 s, last good row
    assert look(400.0, 1.5 * MI_TO_M) == pytest.approx(21.0)  # mile 60.5, halfway between the stations