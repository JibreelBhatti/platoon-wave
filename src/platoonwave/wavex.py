"""WaveX lane-1 speed field: loading, cleaning, wave statistics, virtual leaders.

Pipeline (each step is one function so it can be tested alone):

    load_speed_matrix   csv  -> (T, X) array in m/s, NaN = missing, column 0 = file's first column
    orient_and_trim     keep the first n_usable columns and flip so that index increases downstream
    fill_gaps           fill short NaN runs by linear interpolation (time first, then space)
    build_field         the three steps above, wrapped in a SpeedField
    wave_stats          amplitude, period, wave speed of the stop-and-go pattern
    virtual_leader      integrate dx/dt = v(x, t) from a starting point: a vehicle that moves with the traffic

Coordinates after orient_and_trim: x = j * dx_m runs UPSTREAM -> DOWNSTREAM, t = i * dt_s.
Units: SI everywhere inside this module (m, s, m/s).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from platoonwave.config import MI_TO_M, MPH_TO_MS, WAVEX, WaveXGrid


# ---------------------------------------------------------------------------
# loading and cleaning
# ---------------------------------------------------------------------------
def matrix_path(date: str, grid: WaveXGrid = WAVEX) -> Path:
    return grid.motion_dir / date / "lane_1_speed_matrix.csv"


def load_speed_matrix(date: str, grid: WaveXGrid = WAVEX) -> np.ndarray:
    """Read one day. The first csv row is a header of column indices, not data. Returns m/s."""
    a = pd.read_csv(matrix_path(date, grid), header=0).to_numpy(dtype=float)
    if a.shape != (grid.n_times, grid.n_positions):
        raise ValueError(f"{date}: expected shape {(grid.n_times, grid.n_positions)}, got {a.shape}")
    return a * grid.speed_to_ms


def list_dates(grid: WaveXGrid = WAVEX) -> list[str]:
    """Dates (YYYY-MM-DD) that have a lane-1 speed matrix under motion_dir, sorted."""
    return sorted(
        d.name for d in grid.motion_dir.iterdir()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d.name) and (d / "lane_1_speed_matrix.csv").exists()
    )


def usable_columns(v: np.ndarray, max_nan: float = 0.15) -> int:
    """Number of leading columns before the first column with more than max_nan missing."""
    bad = np.where(np.isnan(v).mean(axis=0) > max_nan)[0]
    return int(bad[0]) if len(bad) else v.shape[1]


def orient_and_trim(v: np.ndarray, n_usable: int, col0_is_downstream: bool) -> np.ndarray:
    """Keep the first n_usable columns; flip so that increasing column index points downstream."""
    v = v[:, :n_usable]
    return v[:, ::-1].copy() if col0_is_downstream else v.copy()


def _fill_runs(a: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill interior NaN runs of length <= max_gap by linear interpolation. Longer runs stay NaN.

    (pandas' interpolate(limit=...) would fill the first max_gap points of a long run and leave
    the rest, which invents a half-filled gap, so the runs are handled explicitly here.)
    """
    out = a.copy()
    isn = np.isnan(a)
    if not isn.any():
        return out
    d = np.diff(np.concatenate(([0], isn.astype(int), [0])))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]          # run = a[start:end]
    for s, e in zip(starts, ends):
        if s == 0 or e == len(a) or (e - s) > max_gap:
            continue                                                  # edge runs / long runs stay NaN
        out[s:e] = np.interp(np.arange(s, e), [s - 1, e], [a[s - 1], a[e]])
    return out


def fill_gaps(v: np.ndarray, max_gap_t: int, max_gap_x: int) -> tuple[np.ndarray, np.ndarray]:
    """Fill short gaps in time (down each column), then in space (along each row).

    Returns (filled, was_filled) where was_filled marks the entries that were NaN before and are
    now numbers. Entries still NaN afterwards are real holes the caller must deal with.
    """
    f = np.apply_along_axis(_fill_runs, 0, v, max_gap_t)
    f = np.apply_along_axis(_fill_runs, 1, f, max_gap_x)
    return f, np.isnan(v) & ~np.isnan(f)


# ---------------------------------------------------------------------------
# the field
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SpeedField:
    v: np.ndarray        # (T, X) m/s, x increasing downstream, may still contain NaN holes
    dt_s: float
    dx_m: float
    date: str
    frac_filled: float   # fraction of entries filled by fill_gaps
    frac_hole: float     # fraction still NaN

    @property
    def n_t(self) -> int:
        return self.v.shape[0]

    @property
    def n_x(self) -> int:
        return self.v.shape[1]

    @property
    def t_max(self) -> float:
        return (self.n_t - 1) * self.dt_s

    @property
    def x_max(self) -> float:
        return (self.n_x - 1) * self.dx_m

    def speed_at(self, t: float, x: float) -> float:
        """Bilinear interpolation of the speed field. NaN if outside the grid or touching a hole."""
        if not (0.0 <= t <= self.t_max and 0.0 <= x <= self.x_max):
            return float("nan")
        fi, fj = t / self.dt_s, x / self.dx_m
        i, j = min(int(fi), self.n_t - 2), min(int(fj), self.n_x - 2)
        a, b = fi - i, fj - j
        c = self.v[i : i + 2, j : j + 2]
        return float((1 - a) * ((1 - b) * c[0, 0] + b * c[0, 1]) + a * ((1 - b) * c[1, 0] + b * c[1, 1]))


def build_field(
    date: str | None = None,
    grid: WaveXGrid = WAVEX,
    *,
    fill: bool = True,
    auto_trim: bool = False,
) -> SpeedField:
    """auto_trim=True picks the usable columns from this day's own missing data instead of grid.n_usable."""
    date = date or grid.date
    raw = load_speed_matrix(date, grid)
    n_use = usable_columns(raw) if auto_trim else grid.n_usable
    if grid.col0_is_downstream is None:
        raise ValueError("WAVEX.col0_is_downstream is undecided (None) in config.py: set it to True")
    v = orient_and_trim(raw, n_use, grid.col0_is_downstream)
    if fill:
        v, was = fill_gaps(v, grid.max_gap_t, grid.max_gap_x)
        frac_filled = float(was.mean())
    else:
        frac_filled = 0.0
    return SpeedField(
        v=v,
        dt_s=grid.dt_s,
        dx_m=grid.dx_mi * MI_TO_M,
        date=date,
        frac_filled=frac_filled,
        frac_hole=float(np.isnan(v).mean()),
    )


# ---------------------------------------------------------------------------
# wave statistics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WaveStats:
    amplitude_ms: float       # std of the speed fluctuation in the 2-15 min wave band (band-pass)
    period_s: float           # dominant period in the 2-15 min band (peak of the column-averaged spectrum)
    omega: float              # 2 pi / period, rad/s
    wave_speed_ms: float      # upstream propagation speed from the lag between two column blocks; NaN if the best lag sits at the search-window edge
    frac_congested: float     # fraction of entries below 30 mph

    @property
    def wave_speed_mph(self) -> float:
        return self.wave_speed_ms / MPH_TO_MS


def _block_series(v: np.ndarray, c0: int, c1: int) -> pd.Series:
    s = pd.DataFrame(v[:, c0:c1]).mean(axis=1).interpolate().bfill().ffill()   # pandas skips NaN without warning
    return s - s.rolling(450, center=True, min_periods=1).mean()


def wave_stats(
    field: SpeedField,
    *,
    expected_speed_mph: float = WAVEX.expected_wave_speed_mph,
    band_s: tuple[float, float] = (120.0, 900.0),
) -> WaveStats:
    v, dt = field.v, field.dt_s
    n = field.n_x
    mid = slice(n // 3, 2 * n // 3)

    # Wave band: periods from band_s[0] to band_s[1]. Slower swings (a whole congested hour) are not stop-and-go waves.
    # Work column by column: waves travel, so averaging columns first blurs them and biases the period.
    m = pd.DataFrame(v[:, mid]).interpolate().bfill().ffill().to_numpy()
    m = m - m.mean(axis=0)
    freq = np.fft.rfftfreq(len(m), d=dt)
    in_band = (freq > 1.0 / band_s[1]) & (freq < 1.0 / band_s[0])

    power = (np.abs(np.fft.rfft(m * np.hanning(len(m))[:, None], axis=0)) ** 2).mean(axis=1)   # mean over columns
    period = float(1.0 / freq[in_band][np.argmax(power[in_band])])

    spec = np.fft.rfft(m, axis=0)
    spec[~in_band] = 0.0                                     # ideal band-pass
    amp = float(np.fft.irfft(spec, n=len(m), axis=0).std())

    # downstream block leads; the upstream block sees the same pattern L rows later (L > 0).
    # Waves are quasi-periodic, so a correlation search over all lags can lock onto the wrong cycle.
    # Restrict L to speeds within +-30% of the literature value (a refinement, not independent detection;
    # the notebook's wide-window lag test is the independent check).
    up, down = (3, 23), (n - 26, n - 6)
    a_down, b_up = _block_series(v, *down), _block_series(v, *up)
    sep_m = ((sum(down) - sum(up)) / 2) * field.dx_m
    c_exp = expected_speed_mph * MPH_TO_MS
    lags = range(int(sep_m / (1.3 * c_exp * dt)), int(sep_m / (0.7 * c_exp * dt)) + 1)
    corr = [a_down.corr(b_up.shift(-L)) for L in lags]
    k = int(np.nanargmax(corr))
    L = list(lags)[k]
    # A peak at either edge of the window means the true peak is outside it or absent: report NaN, not the edge.
    c = sep_m / (L * dt) if 0 < k < len(corr) - 1 else float("nan")

    return WaveStats(
        amplitude_ms=amp,
        period_s=period,
        omega=2 * np.pi / period,
        wave_speed_ms=float(c),
        frac_congested=float(np.nanmean(v < 30 * MPH_TO_MS)),
    )


# ---------------------------------------------------------------------------
# virtual leaders
# ---------------------------------------------------------------------------
def virtual_leader(
    field: SpeedField,
    t0: float,
    x0: float = 0.0,
    h: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A vehicle that always travels at the local field speed: dx/dt = v(x, t).

    Heun (RK2) with step h seconds. Starts at (t0, x0) and stops when it leaves the field in
    x (downstream end) or t. Raises if it runs into a NaN hole so a bad trajectory is never
    used silently. Returns arrays (t, x, v) with v the speed at each point.
    """
    ts, xs, vs = [t0], [x0], []
    t, x = t0, x0
    while True:
        k1 = field.speed_at(t, x)
        if np.isnan(k1):
            if x > field.x_max or t > field.t_max:
                break
            raise ValueError(f"virtual leader hit a hole at t={t:.0f} s, x={x:.0f} m")
        vs.append(k1)
        k2 = field.speed_at(t + h, x + h * k1)
        if np.isnan(k2):
            tn, xn = t + h, x + h * k1
            if 0.0 <= tn <= field.t_max and 0.0 <= xn <= field.x_max:
                raise ValueError(f"virtual leader hit a hole near t={tn:.0f} s, x={xn:.0f} m")
            break                                  # next point is outside the grid: end here
        x += 0.5 * h * (k1 + k2)
        t += h
        ts.append(t)
        xs.append(x)
    ts, xs = np.array(ts[: len(vs)]), np.array(xs[: len(vs)])
    return ts, xs, np.array(vs)


def virtual_leaders(
    field: SpeedField,
    n: int,
    *,
    seed: int = 0,
    min_duration_s: float = 120.0,
    h: float = 1.0,
) -> list[dict]:
    """n leaders entering at the upstream end at random times; keeps only the ones that cross cleanly.

    Entry times are drawn so the leader can finish before the day ends (t0 <= t_max - 20 min).
    Leaders hitting a hole are skipped, and the number skipped is returned in each dict's 'skipped'
    count of the last attempt so the caller can report how many were dropped.
    """
    rng = np.random.default_rng(seed)
    out, skipped = [], 0
    while len(out) < n and skipped < 20 * n:
        t0 = float(rng.uniform(0.0, field.t_max - 1200.0))
        try:
            t, x, v = virtual_leader(field, t0, 0.0, h)
        except ValueError:
            skipped += 1
            continue
        if t[-1] - t[0] < min_duration_s:
            skipped += 1
            continue
        out.append({"t0": t0, "t": t, "x": x, "v": v, "skipped": skipped})
    return out


# ---------------------------------------------------------------------------
# detector-style mean speed (input for the lead-truck controller)
# ---------------------------------------------------------------------------
def trailing_field_mean(field: SpeedField, window_s: float) -> np.ndarray:
    """Mean speed over the last window_s seconds at every grid point, ignoring missing entries.

    This is what a roadside detector at that position would report as the recent average speed.
    """
    n = max(1, int(round(window_s / field.dt_s)))
    v = np.nan_to_num(field.v, nan=0.0)
    ok = (~np.isnan(field.v)).astype(float)
    cv = np.vstack([np.zeros((1, field.n_x)), np.cumsum(v, axis=0)])
    co = np.vstack([np.zeros((1, field.n_x)), np.cumsum(ok, axis=0)])
    k = np.arange(1, field.n_t + 1)
    lo = np.maximum(0, k - n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (cv[k] - cv[lo]) / (co[k] - co[lo])


def mean_speed_lookup(field: SpeedField, window_s: float):
    """Callable (t, x) -> trailing mean speed at that time and place, x clamped to the segment."""
    m = trailing_field_mean(field, window_s)

    def vbar(t: float, x: float) -> float:
        i = min(max(int(round(t / field.dt_s)), 0), field.n_t - 1)
        j = min(max(int(round(x / field.dx_m)), 0), field.n_x - 1)
        val = m[i, j]
        if np.isnan(val):                       # fall back to the mean across the segment at that time
            val = np.nanmean(m[i])
        return float(val)

    return vbar