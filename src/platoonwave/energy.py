"""Road-load energy, fuel and CO2 for prescribed speed traces (Block E/I).

For a vehicle of mass m on a level road, the power at the wheels is
    P(t) = v [ m a + m g C_rr + 1/2 rho_air CdA (1 - beta chi(t)) v^2 ]
where beta is the fractional drag reduction while coupled (chi = 1). A conventional engine supplies
only positive wheel power; braking dissipates energy that is not recovered. With a constant
tank-to-wheel efficiency eta, the fuel energy is the positive wheel work divided by eta:
    E_fuel = (1/eta) * sum( max(P, 0) dt ),   gallons = E_fuel / LHV,   CO2 = gallons * factor.

Affine variant (more conservative for smoothing): an engine also burns fuel just to run, so
    fuel rate = b + max(P, 0) / (eta_inc * LHV),
with b the idle rate. eta_inc is recalibrated (affine()) so that fuel use at a steady v_ref is unchanged;
only low-speed and stop-and-go fuel use differ. Smoothing does not reduce b * time, so percentage savings shrink.

The drag reduction beta is calibrated so that full-time coupling at the reference speed reproduces the
team fuel saving delta_ref used in the economics (Section 5): delta_ref = beta * P_aero / (P_aero + P_roll).

Savings decompose over four scenarios on the same traffic (2 x 2 factorial):
    A ordinary lead, no platoon   B ordinary lead, platoon   C absorber, no platoon   D absorber, platoon
    coupling S_C = Y_A - Y_B, smoothing S_S = Y_A - Y_C, interaction S_I = Y_B + Y_C - Y_A - Y_D,
    total S_T = Y_A - Y_D = S_C + S_S + S_I.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from .config import ECON, ENERGY, DIESEL_KG_CO2_PER_GAL, GASOLINE_KG_CO2_PER_GAL, V_REF

G = 9.81
MILE = 1609.344


@dataclass(frozen=True)
class VehicleEnergy:
    mass_kg: float
    cda_m2: float
    c_rr: float
    efficiency: float          # tank-to-wheel
    mj_per_gal: float          # lower heating value of the fuel
    kg_co2_per_gal: float
    air_density: float = 1.2
    idle_gal_per_h: float = 0.0   # affine fuel model: fuel burned per hour regardless of power (0 = proportional model)

    def __post_init__(self):
        if min(self.mass_kg, self.cda_m2, self.efficiency, self.mj_per_gal) <= 0 or self.c_rr < 0 or self.idle_gal_per_h < 0:
            raise ValueError("energy parameters must be positive")


TRUCK_ENERGY = VehicleEnergy(ENERGY.mass_kg, ENERGY.cda_m2, ENERGY.c_rr, ENERGY.engine_efficiency,
                             ENERGY.diesel_mj_per_gal, DIESEL_KG_CO2_PER_GAL, ENERGY.air_density)
CAR_ENERGY = VehicleEnergy(mass_kg=1_600.0, cda_m2=0.70, c_rr=0.010, efficiency=0.25,   # [ASSUMED] midsize car
                           mj_per_gal=120.4, kg_co2_per_gal=GASOLINE_KG_CO2_PER_GAL)    # gasoline LHV [VERIFY greet]



def wheel_power(v, a, veh: VehicleEnergy, beta=0.0):
    """Power at the wheels (W). beta may be a scalar or an array (drag reduction while coupled)."""
    v = np.asarray(v, dtype=float)
    a = np.asarray(a, dtype=float)
    aero = 0.5 * veh.air_density * veh.cda_m2 * (1.0 - np.asarray(beta, dtype=float)) * v**2
    return v * (veh.mass_kg * a + veh.mass_kg * G * veh.c_rr + aero)


def trip_energy(v, a, dt: float, veh: VehicleEnergy, beta=0.0) -> dict:
    """Energy, fuel and CO2 over a uniformly sampled trace."""
    p = wheel_power(v, a, veh, beta)
    pos = float(np.sum(np.maximum(p, 0.0)) * dt)
    hours = len(np.asarray(v)) * dt / 3600.0
    gallons = pos / veh.efficiency / (veh.mj_per_gal * 1e6) + veh.idle_gal_per_h * hours
    miles = float(np.sum(v) * dt / MILE)
    return {
        "wheel_pos_J": pos,
        "brake_J": float(np.sum(np.maximum(-p, 0.0)) * dt),
        "miles": miles,
        "gallons": gallons,
        "co2_kg": gallons * veh.kg_co2_per_gal,
        "gal_per_100mi": 100 * gallons / miles if miles > 0 else np.nan,
    }

def steady_gal_per_mile(veh: VehicleEnergy, v: float) -> float:
    """Fuel per mile at constant speed v (m/s > 0)."""
    e = trip_energy(np.full(10, float(v)), np.zeros(10), 1.0, veh)
    return e["gallons"] / e["miles"]

def affine(veh: VehicleEnergy, idle_gal_per_h: float, v_ref: float = V_REF) -> VehicleEnergy:
    """Affine version of a proportional model, with the same fuel use at a steady v_ref.

    Steady v_ref: P / (eta LHV) = b + P / (eta_inc LHV)  =>  eta_inc = P / (P / eta - b LHV).
    """
    p_ref = float(wheel_power(v_ref, 0.0, veh))
    b_watts = idle_gal_per_h * veh.mj_per_gal * 1e6 / 3600.0
    if b_watts >= p_ref / veh.efficiency:
        raise ValueError("idle fuel rate exceeds the fuel rate at v_ref")
    eta_inc = p_ref / (p_ref / veh.efficiency - b_watts)
    return replace(veh, efficiency=eta_inc, idle_gal_per_h=idle_gal_per_h)


# Affine versions with idle fuel: heavy-duty truck 0.8 gal/h [SRC doe_idle]; midsize car 0.2 gal/h
# [SRC doe_idle: 2.0 L sedans 0.16-0.17 gal/h, 4.6 L sedan about twice that].
TRUCK_ENERGY_AFFINE = affine(TRUCK_ENERGY, ENERGY.idle_gal_per_h)
CAR_ENERGY_AFFINE = affine(CAR_ENERGY, 0.20)


def calibrate_beta(veh: VehicleEnergy = TRUCK_ENERGY, v_ref: float = V_REF,
                   delta_ref: float = ECON.savings_coupled) -> float:
    """Drag reduction that makes full-time coupling at v_ref save delta_ref of fuel (level road, steady speed)."""
    p_aero = 0.5 * veh.air_density * veh.cda_m2 * v_ref**3
    p_roll = veh.mass_kg * G * veh.c_rr * v_ref
    return delta_ref * (p_aero + p_roll) / p_aero


def acceleration(v: np.ndarray, dt: float) -> np.ndarray:
    """Acceleration from a speed trace (central differences), for traces recorded without it."""
    return np.gradient(np.asarray(v, dtype=float), dt)


def factorial(y_a: float, y_b: float, y_c: float, y_d: float) -> dict:
    """Coupling, smoothing and interaction savings of a cost Y (fuel, CO2) over the four scenarios."""
    s_c, s_s = y_a - y_b, y_a - y_c
    s_i = y_b + y_c - y_a - y_d
    return {"coupling": s_c, "smoothing": s_s, "interaction": s_i, "total": y_a - y_d}


def beta_trace(chi: np.ndarray, beta: Optional[float] = None) -> np.ndarray:
    """beta while coupled, 0 otherwise."""
    b = calibrate_beta() if beta is None else beta
    return b * np.asarray(chi, dtype=float)