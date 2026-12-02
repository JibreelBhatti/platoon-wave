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

# Reference speed for the platooning saving delta_ref (paper Sec. 5). Lammert
# tested at 55-70 mph, NACFE quotes about 60 mph and Peloton 64 mph, so 65 mph
# sits inside the range where the savings figures were measured.  [ASSUMED]
V_REF = 65 * MPH_TO_MS  # m/s, about 29.06

# ---------------------------------------------------------------------------
# Vehicles (IDM parameters)
# ---------------------------------------------------------------------------
# Cars: the IDMParams defaults, identical to the E1 baseline that was
# validated against linear theory.  [SRC treiber2000]
CAR = IDMParams()

# Human-driven trucks (uncoupled, or no equipment). Parameters follow the truck
# column of Table 1 in Kesting, Treiber & Helbing (2010): T 2.0 s, s0 4 m,
# a 0.7 m/s^2, b 2.0 m/s^2, delta 4.  [SRC kesting2010]
# Desired speed: Kesting's 85 km/h is a German truck limit. On a US interstate
# trucks run near the reference speed, and with 85 km/h (52.8 mph) the speed
# factor kappa could never exceed (23.6/29.1)^2 = 0.66 even in free flow.
# So v0 = V_REF here.  [ASSUMED] Replace if you find an I-24 truck free-flow speed.
# Length: tractor + 53 ft trailer is roughly 21-23 m.  [ASSUMED]
TRUCK = IDMParams(
    v0=V_REF,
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
    motion_dir: Path = DATA_RAW / "wavex" / "MOTION"   # <motion_dir>/<date>/lane_1_speed_matrix.csv
    date: str = "2024-07-09"      # [VERIFIED C] chosen day
    n_usable: int = 187           # [VERIFIED C] leading columns with <15% missing (3.74 mi)
    max_gap_t: int = 5            # [DECIDE C] fill NaN runs up to 5 rows (20 s) in time
    max_gap_x: int = 5            # [DECIDE C] ... and up to 5 columns (0.1 mi) in space
    dt_s: float = 4.0             # one row per 4 s
    dx_mi: float = 0.02           # one column per 0.02 mi
    n_times: int = 3600
    n_positions: int = 215
    speed_to_ms: float = MI_TO_M  # file stores mi/s; multiply to get m/s
    col0_is_downstream: bool | None = True  # [VERIFIED C] col 0 = downstream; notebook lag test, waves ~12 mph upstream
    # Orientation check: stop-and-go waves on I-24 W move upstream at
    # about 12-13 mph, so wave stripes must slope against traffic.
    expected_wave_speed_mph: float = 12.5   # [SRC gloudemans2023]
    lane_amplitude_ratio: float = 1.0       # r; NOT USED by any script. Ji et al. 2024 (one day, 2022): ~0.8 for
                                            # lanes 3-4 vs HOV. Lane 1 has the larger waves, so 1.0 is the generous
                                            # end, not the conservative one; the day check (checks/check_days.py)
                                            # brackets the lane effect with smaller-wave days instead.


WAVEX = WaveXGrid()


def day_suffix(date: str | None) -> str:
    """Output suffix for a day other than the base day WAVEX.date ('' for the base day, so base outputs keep their names)."""
    return "" if date is None or date == WAVEX.date else f"_{date}"


def leaders_path(date: str | None = None) -> Path:
    """Virtual leaders of one day, written by s0c_wavex.py. The base day keeps the original file name, so every
    existing script reads the same file as before; other days get their own file instead of overwriting it."""
    return DATA_PROCESSED / f"virtual_leaders{day_suffix(date)}.parquet"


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
    """Inputs to the payback model (paper Sec. 5). Symbols in brackets."""
    fuel_cost_per_mi: float = 0.482         # [f_ref] $/mi, 2025 average  [SRC atri2026]
    annual_miles: float = 110_000           # [M] mi/yr per tractor  [SRC nacfe2016 p.59]
    # delta_ref: team-average fuel saved PER COUPLED MILE at v_ref. NACFE's
    # calculator uses 7.5% (follower) and 3% (lead), 50/50, so 5.25%.
    # Do NOT use NACFE's "about 4%": that already includes a 75% platooning share.
    savings_coupled: float = 0.0525         # [delta_ref]  [SRC nacfe2016 p.45, p.59]
    v_ref: float = V_REF                    # [v_ref] m/s  [ASSUMED, see V_REF]
    equipment_cost: float = 1_050           # [K] $/truck, platooning-specific  [SRC nacfe2016 p.59]
    payback_required_yr: float = 1.5        # [P_req] fleet mean expectation, 18 months  [SRC sujan2022, citing the ATRI survey for FHWA DATP]
    discount_rate: float = 0.07             # [i]  [ASSUMED]
    equipment_life_yr: int = 5              # [n]  [ASSUMED]
    # Recurring costs. R = c_op*M + c_coord + c_lead + H.
    operating_cost_per_mi: float = 0.0      # [c_op] per mile of ALL operation
    coordination_cost_per_yr: float = 200.0 # [c_coord] subscription  [SRC nacfe2016 p.59]
    lead_penalty_per_yr: float = 0.0        # [c_lead]  [ASSUMED]
    hassle_cost_per_yr: float = 100.0       # [H] maintenance $50 + training $50  [SRC nacfe2016 p.59]
    # Driver incentive, paid per COUPLED mile. It is not part of R because it
    # scales with uptime. economics.delta_net() subtracts it from delta_ref.
    # [DECIDE B] whether the base case nets it out. NACFE's calculator does.
    coupled_mile_cost: float = 0.0075       # $/coupled mi  [SRC nacfe2016 p.59]
    # Smoothing (Block F): the absorber's own fuel saving on congested miles, independent of uptime.
    congested_share: float = 0.10           # [s] share of annual miles in congested stop-and-go  [ASSUMED, constructed:
                                            #     one 28-mi SMART-corridor peak pass/day ~ 0.06, two ~ 0.13; range 0.05-0.25]
    smoothing_gal_per_mi: float = 0.0085    # [g_s] gal saved per congested mile, lead truck, affine model  [SIM s9]
    fuel_economy_mpg: float = 7.0           # [mpg_ref] energy model at v_ref; diesel price p = f_ref * mpg_ref ($3.37/gal)  [SIM energy]


ECON = Economics()

# (low, high) for the payback band and the sensitivity runs. Read-only.
ECON_RANGES = MappingProxyType({
    # low: Lammert team minimum; high: NACFE closed-track pair average (7.0%)
    "savings_coupled": (0.037, 0.07),           # [SRC lammert2014, nacfe2016 p.39]
    # 1,050 = platooning-specific; 2,800 adds collision avoidance ($1,500) and
    # adaptive cruise control ($250) for fleets that lack them.
    "congested_share": (0.05, 0.25),            # [ASSUMED] see Economics.congested_share
    "smoothing_gal_per_mi": (0.0085, 0.0117),   # [SIM s9] lead truck affine .. pair proportional
    "equipment_cost": (1_050, 2_800),           # [SRC nacfe2016 p.59]
    "payback_required_yr": (0.8, 1.5),          # 0.8 = owner-operator mean (10 mo), 1.5 = fleet mean (18 mo)  [SRC sujan2022]
    "fuel_cost_per_mi": (0.482, 0.482 * 1.6),   # high: diesel up ~60% since 2025  [SRC fleetowner2026]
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
    idle_gal_per_h: float = 0.8       # [SRC doe_idle] heavy-duty truck idle fuel rate (affine fuel model)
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
    """Wave-absorbing lead truck (Block D). Closed forms and simulation in controller.py."""
    rho_levels: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7)  # [DECIDE D] from the D1 table
    k_g_over_omega: float = 0.2        # [DECIDE D] k_g = 0.2*omega; offset -(1-rho)eps/k_g (D4)
    omega_n_over_omega: float = 0.2    # [DECIDE D] with integral action: gap-loop natural frequency omega_n = 0.2*omega
    zeta: float = 0.7                  # [DECIDE D] gap-loop damping ratio; k_g = 2 zeta omega_n, k_i = omega_n^2
    t_min: float = 1.1                 # [SRC fhwa_datp] shortest ACC time-gap setting in the DATP trucks, s
    tau_v: float = 2.0                 # [ASSUMED] speed-tracking time constant, s
    vbar_window_s: float = 180.0       # [ASSUMED] trailing window for the mean-speed estimate, s
    vbar_round_mph: float | None = None  # None = exact estimate; 10 with clip (30, 70) mimics deployed VSL
    cutin_rate_safe: float = 1 / 3600  # [ASSUMED] cut-ins per second at the safe gap; range 0.5-4 per hour
    cutin_ell: float = 50.0            # [ASSUMED] m; risk x e per ell of excess gap; range 25-100
    rho_design: float = 0.8            # [DECIDE D] knee of the cut-in trade-off (s7, PI, cut-ins on)
    v_switch_mph: float = 42.5     # [DECIDE D] absorb only above this local mean speed (midpoint of v_off, v_on; E3)
    switch_band_mph: float = 2.0   # [ASSUMED] hysteresis band around v_switch
    integral: bool = True              # [DECIDE D] PI carried forward: same absorption, robust to biased v_bar


@dataclass(frozen=True)
class PlatoonRules:
    """Two-truck platoon: CACC follower, coupling state machine, inter-truck cut-ins (Block E).

    Inter-truck cut-ins reuse ABSORBER.cutin_rate_safe and ABSORBER.cutin_ell on the follower's
    margin g - s0 - t_min * v (Section 7 model).
    """
    h: float = 0.6                        # [SRC fhwa_datp] CACC time gap, short end of 0.6-1.8 s
    k_s: float = 0.2                      # [ASSUMED] gap gain, 1/s^2 (E1: string stable for any positive gains when k_a = 1)
    k_v: float = 0.6                      # [ASSUMED] speed gain, 1/s
    k_a: float = 1.0                      # [DECIDE E] feedforward of the lead truck's acceleration (CACC)
    v_off: float = 40 * MPH_TO_MS         # [SRC peloton2019] platoon dissolves below 40 mph; 35 mph sensitivity [SRC peloton_tops]
    v_on: float = 45 * MPH_TO_MS          # [ASSUMED] re-form threshold (hysteresis)
    t_form: float = 30.0                  # [ASSUMED] s continuously above v_on before re-forming
    h_aero: float = 0.84                  # [SRC fdot_datp] drafting counts (chi = 1) when engaged and gap <= h_aero * v (80 ft at 65 mph)
    cutter_stay_mean_s: float = 60.0      # [ASSUMED] mean stay of a cutter between the trucks
    cutter_exit_ell: float | None = None  # [ASSUMED] None = constant exit rate; else exit rate x e per ell metres the cutter's gap ahead shrinks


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

# ---------------------------------------------------------------------------
# Block H: partner matching and adoption (paper Sec. 10)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Matching:
    """Inputs to the matching and adoption model (s11_matching.py). Symbols in brackets."""
    corridor_mi: float = 133.0               # [L] I-24, exit 52 (I-40, Nashville) to I-75 (Chattanooga)  [SRC tdot_ramps, interstate_guide]
    vehicles_per_day: float = 35_740.0       # two-way AADT, I-24 exits 143-152, 2017  [SRC aaroads_i24, citing TDOT]
    truck_share: float = 0.25                # combination trucks; FHWA rural interstates 18%, I-24 (IL/KY) 28.7%  [SRC fhwa_tc3, mafc_i24]
    platoonable_share: float = 0.557         # [psi] share of miles suitable for platooning  [SRC lammert2018]
    lead_slow_max_mph: float = 5.0           # [dv_L,max] lead truck's largest slow-down  [ASSUMED; Liang et al. 2016 allow 10 km/h]
    headroom_mph: tuple = (0.0, 3.0, 5.0)    # how much faster than 65 mph a follower can go (TN limit 70)  [SRC fhwa_fff2013]
    headroom_probs: tuple = (0.23, 0.26, 0.51)  # governed <=65 / 66-70 / >70 or none  [SRC ccj2022]
    time_cost_per_h: float = 85.0            # [c_h] ATRI 2025 non-fuel $1.854/mi x 45.7 mph (ATRI's own $/h conversion)  [SRC atri2026]
    follower_time_value_per_h: float = 0.0   # credit for the follower's earlier arrival  [DECIDE: none, see matching.py]
    follower_share: float = 7.5 / 10.5       # [phi_F] follower's share of the pair saving: NACFE 7.5% vs 3%  [SRC nacfe2016]
    n_large_fleets: int = 10                 # fleets large enough to find partners among their own trucks  [ASSUMED]
    large_share_range: tuple = (0.0025, 0.05)  # their shares of corridor trucks, log-spaced  [ASSUMED; top fleets ~0.6% nationally, ttnews2025]
    s_small_range: tuple = (0.05, 0.25)      # [s] congested share among small carriers  [ASSUMED, = ECON_RANGES]
    u_cong: float = 0.267                    # coupling uptime in congestion, absorbing lead  [SIM s8]
    congested_mi: float = 35.4               # Nashville SMART 28 mi + Chattanooga bottleneck 7.4 mi  [SRC tdot_smart, tdot_bottleneck2022]
    peak_hours: float = 4.0                  # congested hours a day, per direction  [ASSUMED, WaveX 6-10 am]
    congestion_days_per_yr: float = 260.0    # days with the peak: weekdays  [ASSUMED; WaveX is a weekday]
    reach_depth: int = 100                   # vehicles counted in Experiment A's public saving  [DECIDE, Sec. 9]
    public_day_factor: float = 0.802         # public saving on the median-amplitude day / 9 July: 1.292 / 1.610 kg per
                                             #     platoon-mile (results/tables/check_days.csv). 9 July is the largest-wave
                                             #     day; scaling to the median day is the conservative choice  [SIM check_days, DECIDE D3]
    min_trucks: int = 20_000                 # trucks simulated per table point (precision)
    # Carriers outside the large fleets (Sec. 10). Owner-operators run old trucks and want fast payback.
    owner_operator_share: float = 0.17       # ~350,000 owner-operators [SRC ooida_facts] of ~2.1M active freight tractors [SRC oliverwyman2025]
    oo_older_share: float = 0.85             # their trucks: 12 yr old on average; AEB 10%, adaptive cruise 20%  [SRC ooida2022 pp.28, 49]
    fleet_older_share: float = 0.15          # [ASSUMED] for-hire fleet trucks average 3.6 yr [SRC atri2026, via fleetowner2026];
                                             #     collision mitigation + ACC standard on main highway models since 2016-19 [SRC fleetowner2016, truckinginfo_t680]
    adas_cost: float = 1_750                 # an older truck's first purchase: collision avoidance $1,500 + ACC $250  [SRC nacfe2016 p.59]
    payback_oo_yr: float = 0.8               # owner-operator mean, 10 months  [SRC sujan2022]

    @property
    def trucks_per_dir_day(self) -> float:
        return self.vehicles_per_day * self.truck_share / 2


MATCH = Matching()

# (low, high) for the sensitivity runs (s11b). Read-only.
MATCH_RANGES = MappingProxyType({
    "corridor_mi": (60.0, 133.0),            # shorter shared distance: trucks entering or leaving midway
    "truck_share": (0.18, 0.29),             # FHWA national rural .. I-24 IL/KY
    "platoonable_share": (0.40, 0.70),       # around NREL's 0.557
    "lead_slow_max_mph": (2.0, 10.0),
    "p_no_headroom": (0.23, 0.85),           # share of followers that cannot speed up: CCJ poll .. ATRI large fleets
    "time_cost_per_h": (60.0, 120.0),
    "follower_share": (0.5, 0.75),           # NREL 2.7-5.3% lead vs 2.8-9.7% follower
    "large_share_scale": (0.5, 2.0),         # multiplies every large fleet's share
    "u_cong": (0.15, 0.31),                  # s8 speed bands
    # carrier types (Sec. 10)
    "owner_operator_share": (0.12, 0.20),    # 350k of 2.97M Class 8 tractors .. of 2.1M active freight tractors
    "oo_older_share": (0.70, 0.90),          # around OOIDA's 10% AEB / 20% ACC  [SRC ooida2022]
    "fleet_older_share": (0.0, 0.40),        # [ASSUMED]
    "payback_oo_yr": (0.6, 1.2),             # [ASSUMED] around the 10-month mean
    # uncertainty in the kit and in fleets' payback rule (not carrier differences: those are modelled)
    "kit_cost": (525.0, 2_100.0),            # V2V retrofit alone ~$450-550/truck [SRC usdot_v2v_retrofit] .. 2x NACFE [ASSUMED]
    "payback_fleet_yr": (1.0, 2.0),          # [ASSUMED] around the 18-month fleet mean
    "congestion_days_per_yr": (200.0, 365.0),  # [ASSUMED] fewer peak days .. every day (accounting only)
})