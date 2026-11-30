"""Shared set-up for the queue experiments (s9c_reach.py, s10_penetration.py).

The experiments put a long queue of vehicles behind an I-24 virtual leader and compare the fuel
of every vehicle between two runs that differ only in which trucks absorb. Each run is set up
the same way:

  * the absorber uses the design wave of the WaveX weekday sweep (design_wave, absorber_params);
  * the queue is a random mix of cars and trucks in the I-24 truck share (composition);
  * after its crossing the virtual leader speeds up gently to V_CLEAR, above the critical
    speed of both vehicle types, until every wave has left the queue (extend_leader). The
    absorber's mean-speed estimate then follows the leader's own speed (vbar_with_extension);
  * each vehicle's fuel is counted over the whole run, and the two runs are compared at equal
    distance travelled (equal_distance_saving). Both runs start at the same speed and end
    cruising at V_CLEAR, so the only remaining difference is how far each vehicle went.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import config
from .controller import AbsorberParams, pi_gains, safe_swing
from .energy import MILE

MPH = config.MPH_TO_MS
V_CLEAR = 25.0          # m/s, leader's speed after its crossing (above both critical speeds)
A_CLEAR = 0.3           # m/s^2, gentle acceleration to V_CLEAR
CLEAR_S_PER_VEHICLE = 3.0   # s for the speed-up to travel back one vehicle (generous)
CLEAR_SETTLE_S = 600.0      # s for the queue to settle after the speed-up has reached its end


def design_wave() -> tuple[float, float]:
    """Amplitude (m/s) and angular frequency (1/s) of the median midweek WaveX wave."""
    sw = pd.read_csv(config.TABLES / "s0c_wavex_sweep.csv")
    wk = sw[sw["dow"].isin(["Tue", "Wed", "Thu"]) & ~sw["holiday"]]
    return float(np.sqrt(2) * wk["amplitude_ms"].median()), float(2 * np.pi / wk["period_s"].median())


def absorber_params(amp: float, omega: float, switched: bool = False) -> AbsorberParams:
    """The always-on (or switched) absorber of Section 7, designed for the given wave."""
    ab = config.ABSORBER
    k_g, k_i = pi_gains(ab.omega_n_over_omega * omega, ab.zeta) if ab.integral else (ab.k_g_over_omega * omega, 0.0)
    return AbsorberParams(rho=ab.rho_design, k_g=k_g, k_i=k_i, t_min=ab.t_min, tau_v=ab.tau_v,
                          swing_budget=float(safe_swing(amp, omega, ab.rho_design, k_g, ab.t_min, k_i)),
                          vbar_window_s=ab.vbar_window_s,
                          v_switch=ab.v_switch_mph * MPH if switched else None,
                          switch_band=ab.switch_band_mph * MPH)


def composition(n: int, truck_share: float, rng: np.random.Generator) -> list:
    """Random sequence of CAR and TRUCK parameter sets, front to back."""
    return [config.TRUCK if r < truck_share else config.CAR for r in rng.random(n)]


def extend_leader(lt: np.ndarray, lx: np.ndarray, n_behind: int) -> tuple[np.ndarray, np.ndarray]:
    """Continue the virtual leader after its crossing: accelerate at A_CLEAR to V_CLEAR, then cruise.

    Position and speed are continuous at the join. The extension lasts long enough for the speed-up
    to travel back through n_behind vehicles and for the queue to settle. (Extending at a crawl
    instead would let a long, string-unstable queue manufacture new waves out of tiny differences.)
    """
    v_last = (lx[-1] - lx[-2]) / (lt[-1] - lt[-2])
    t_ramp = abs(V_CLEAR - v_last) / A_CLEAR
    t_pad = t_ramp + CLEAR_S_PER_VEHICLE * n_behind + CLEAR_SETTLE_S
    tau = np.arange(1.0, t_pad + 1.0, 1.0)
    v = np.where(tau < t_ramp, v_last + np.sign(V_CLEAR - v_last) * A_CLEAR * tau, V_CLEAR)
    x = lx[-1] + np.cumsum(np.r_[0.5 * (v_last + v[0]), 0.5 * (v[1:] + v[:-1])])
    return np.r_[lt, lt[-1] + tau], np.r_[lx, x]


def vbar_with_extension(vbar_fn: Callable[[float, float], float], et: np.ndarray, ex: np.ndarray,
                        t_data_end: float, window_s: float) -> Callable[[float, float], float]:
    """The absorber's mean-speed estimate, blending after the data ends into the leader's own trailing mean.

    Inside the data window this is vbar_fn (the detector-style estimate from the WaveX field). Beyond
    it the field has nothing to say, so over one window length the estimate moves to the trailing mean
    of the extended leader's speed, which is what a detector would read once traffic clears.
    """
    grid = np.arange(et[0], et[-1] + 1e-9, 1.0)
    v = np.gradient(np.interp(grid, et, ex), 1.0)
    c = np.r_[0.0, np.cumsum(v)]
    k = np.arange(1, len(v) + 1)
    n = int(window_s)
    trailing = (c[k] - c[np.maximum(k - n, 0)]) / np.minimum(k, n)

    def vbar(t: float, x: float) -> float:
        if t <= t_data_end:
            return vbar_fn(t, x)
        w = min((t - t_data_end) / window_s, 1.0)
        return (1.0 - w) * vbar_fn(t_data_end, x) + w * float(np.interp(t, grid, trailing))

    return vbar


def equal_distance_saving(gal_base, dist_base_m, gal, dist_m, gal_per_mi_cruise):
    """Fuel saved by a run relative to a base run, compared at the same distance travelled.

    gal, dist_m          fuel and distance travelled (end minus start position) of the vehicle
    gal_base, dist_base_m  the same vehicle in the base run
    gal_per_mi_cruise    the vehicle's fuel per mile at its final cruising speed in this run
    A vehicle that travelled less than in the base run is charged cruising fuel for the shortfall;
    one that travelled more is credited for the excess. Works elementwise on arrays and Series.
    """
    return gal_base - (gal + (dist_base_m - dist_m) / MILE * gal_per_mi_cruise)