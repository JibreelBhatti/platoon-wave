"""
Every number that more than one module or script uses lives here, so a
sensitivity run changes one value in one place.

Tags on each value
------------------
[SRC key]     Taken from a source. ``key`` matches an entry in docs/sources.md.
[ASSUMED]     My modelling assumption. Covered by the sensitivity runs (Block J)
              and stated as an assumption in the write-up.
[VERIFY key]  Found earlier but not re-checked. Re-check before citing it.
[DECIDE X]    Not chosen yet. Set during Block X. Left as ``None`` so code that
              uses it before it is chosen fails loudly (see ``require_decided``).

Groups that a sensitivity run might vary are frozen dataclasses. Make a
variant with ``dataclasses.replace``, e.g.::

    from dataclasses import replace
    high_fuel = replace(ECON, fuel_cost_per_mi=ECON_RANGES["fuel_cost_per_mi"][1])
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType

from platoonwave.idm import IDMParams

# ---------------------------------------------------------------------------
# Paths (repo root = two levels above src/platoonwave/)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
FIGURES = REPO_ROOT / "results" / "figures"
TABLES = REPO_ROOT / "results" / "tables"

# ---------------------------------------------------------------------------
# Unit conversions (exact by definition)
# ---------------------------------------------------------------------------
MI_TO_M = 1609.344
FT_TO_M = 0.3048
MPH_TO_MS = 0.44704
KMH_TO_MS = 1 / 3.6
GRAVITY = 9.81  # m/s^2

# ---------------------------------------------------------------------------
# Vehicles (IDM parameters)
# ---------------------------------------------------------------------------
# Cars: the IDMParams defaults, identical to the E1 baseline that was
# validated against linear theory.  [SRC treiber2000]
CAR = IDMParams()

# Human-driven trucks (uncoupled, or no equipment). Truck column of Table 1
# in Kesting, Treiber & Helbing (2010): v0 85 km/h, T 2.0 s, s0 4 m,
# a 0.7 m/s^2, b 2.0 m/s^2, delta 4.  [SRC kesting2010]
# Length: tractor + 53 ft trailer is roughly 21-23 m.  [ASSUMED]
TRUCK = IDMParams(
    v0=85 * KMH_TO_MS,
    T=2.0,
    s0=4.0,
    a=0.7,
    b=2.0,
    delta=4.0,
    length=22.0,
)

# ---------------------------------------------------------------------------
# Traffic composition on the study segment
# ---------------------------------------------------------------------------
TDOT_ANTIOCH_TRUCKS_PER_DAY = 23_288    # [SRC tdot2025]
TDOT_ANTIOCH_VEHICLES_PER_DAY = 77_630  # [SRC tdot2025]
TRUCK_SHARE = TDOT_ANTIOCH_TRUCKS_PER_DAY / TDOT_ANTIOCH_VEHICLES_PER_DAY  # ~0.300
PLATOON_SIZE = 2  # locked scope: 2-truck platoons only


# ---------------------------------------------------------------------------
# Simulation settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SimSettings:
    dt: float = 0.1               # s; E1 showed a small bias only near the stability boundary
    record_every: int = 10        # store every 10th step (1 s) to keep sweeps light
    n_seeds: int = 20             # [DECIDE F] confirm after timing one run
    base_seed: int = 20261128
    adoption_levels: tuple[float, ...] = tuple(round(0.1 * i, 1) for i in range(11))
    configurations: tuple[str, ...] = ("none", "own_lead", "all_adopters")


SIM = SimSettings()


# ---------------------------------------------------------------------------
# WaveX lane-1 speed field
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WaveXGrid:
    speed_matrix_file: Path = DATA_RAW / "wavex" / "lane_1_speed_matrix.csv"
    dt_s: float = 4.0             # one row per 4 s
    dx_mi: float = 0.02           # one column per 0.02 mi
    n_times: int = 3600
    n_positions: int = 215
    speed_to_ms: float = MI_TO_M  # file stores mi/s; multiply to get m/s
    col0_is_downstream: bool | None = None  # [DECIDE C] check in a notebook first
    # Orientation check: stop-and-go waves on I-24 W move upstream at
    # about 12-13 mph, so wave stripes must slope against traffic.
    expected_wave_speed_mph: float = 12.5   # [SRC gloudemans2023]
    lane_amplitude_ratio: float = 1.0       # r; [DECIDE lane check] 1.0 until measured


WAVEX = WaveXGrid()


@dataclass(frozen=True)
class RDSStations:
    data_dir: Path = DATA_RAW / "wavex" / "rds"
    milepost_min: float = 53.0
    milepost_max: float = 70.1
    direction: str = "westbound"
    update_s: float = 30.0


RDS = RDSStations()


# ---------------------------------------------------------------------------
# Economics (Q1 payback, Q4 incentive)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Economics:
    fuel_cost_per_mi: float = 0.482        # f, $/mi, 2025 average  [SRC atri2026]
    eligible_miles_per_yr: float = 65_000  # M, platoon-eligible highway miles  [ASSUMED]
    # delta: team-average fuel saved while coupled. The lead saves less than
    # the follower, which matters for who agrees to lead.
    savings_coupled: float = 0.04          # [SRC nacfe2016, lammert2014 low end]
    equipment_cost: float = 1_050          # K, $ per truck  [SRC nacfe2016 low]
    payback_required_yr: float = 1.5       # P_req  [SRC sujan2022]
    # Only the annualised break-even u* uses these two, not the payback rule.
    discount_rate: float = 0.07            # i  [ASSUMED]
    equipment_life_yr: int = 5             # n  [ASSUMED]
    # Recurring costs. Zero in the base case, varied in sensitivity.
    operating_cost_per_mi: float = 0.0     # c_op  [ASSUMED]
    coordination_cost_per_yr: float = 0.0  # c_coord  [ASSUMED]
    lead_penalty_per_yr: float = 0.0       # c_lead  [ASSUMED]
    hassle_cost_per_yr: float = 0.0        # H  [ASSUMED]


ECON = Economics()

# (low, high) for the payback band and the sensitivity runs. Read-only.
ECON_RANGES = MappingProxyType({
    "savings_coupled": (0.04, 0.07),          # [SRC nacfe2016]
    "equipment_cost": (1_050, 2_800),         # [SRC nacfe2016]
    "payback_required_yr": (0.8, 1.5),        # [SRC sujan2022]; 0.8 ~ 10-month mean
    "fuel_cost_per_mi": (0.482, 0.482 * 1.6), # high: diesel up ~60% since 2025  [SRC fleetowner2026]
})


# ---------------------------------------------------------------------------
# Truck energy model (Block E; revisit when fitting the drafting curve)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TruckEnergy:
    mass_kg: float = 30_000           # loaded class 8 (federal cap 80,000 lb = 36,287 kg)  [ASSUMED]
    cda_m2: float = 6.0               # drag area, Cd ~0.6 x frontal area ~10 m^2  [ASSUMED]
    c_rr: float = 0.006               # rolling resistance  [ASSUMED]
    air_density: float = 1.2          # kg/m^3  [ASSUMED]
    engine_efficiency: float = 0.40   # fuel energy -> wheel energy  [ASSUMED]
    diesel_mj_per_gal: float = 135.6  # lower heating value  [VERIFY greet]
    # A check target, not an input: full-time coupling should reproduce this.
    target_team_savings: tuple[float, float] = (0.037, 0.064)  # [SRC lammert2014]


ENERGY = TruckEnergy()

# ---------------------------------------------------------------------------
# Emissions
# ---------------------------------------------------------------------------
DIESEL_KG_CO2_PER_GAL = 10.21   # [SRC epa_hub2025]
GASOLINE_KG_CO2_PER_GAL = 8.78  # [SRC epa_hub2025]


# ---------------------------------------------------------------------------
# Controller and platoon rules: chosen in Blocks D and E
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AbsorberRules:
    """Wave-absorbing lead truck (Block D)."""
    target_window_s: float | None = None  # moving-average window for target speed  [DECIDE D]
    k_p: float | None = None              # proportional gain  [DECIDE D]
    k_i: float | None = None              # integral gain  [DECIDE D]
    gap_max: float | None = None          # g_cut: most gap the lead may open  [DECIDE D]
    gap_min: float | None = None          # g_safe: override below this  [DECIDE D]


@dataclass(frozen=True)
class PlatoonRules:
    """Follower rule, coupling state machine and cut-ins (Block E)."""
    follower_s0: float | None = None      # a_F = k_s(g - s0 - h v) + k_v dv  [DECIDE E]
    follower_h: float | None = None       # time gap, s  [DECIDE E]
    k_s: float | None = None              # [DECIDE E]
    k_v: float | None = None              # [DECIDE E]
    decouple_gap: float | None = None     # coupling breaks above this gap, m  [DECIDE E]
    recouple_time_s: float | None = None  # time to re-form after a break  [DECIDE E]
    cutin_rate_ref: float | None = None   # lambda at the reference gap, 1/s  [DECIDE E]
    cutin_gap_ref: float | None = None    # reference gap for lambda(g), m  [DECIDE E]


ABSORBER = AbsorberRules()
PLATOON = PlatoonRules()


def require_decided(group) -> None:
    """Raise if any field of a config group is still None.

    Call at the top of code that needs the group, e.g.
    ``require_decided(PLATOON)`` in platoon.py.
    """
    missing = [f.name for f in fields(group) if getattr(group, f.name) is None]
    if missing:
        raise ValueError(
            f"{type(group).__name__} still has undecided values: {', '.join(missing)}"
        )