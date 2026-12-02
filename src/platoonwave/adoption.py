"""Adoption with partner matching (Block H, paper Sec. 10): who equips, where adoption settles, and
what a one-time incentive buys.

Pipeline (H5-H9):
  1. Value tables. The matching simulation (matching.py) gives, for an equipped truck, its mean pair
     value, fuel saved and coupled share per corridor trip as a function of how dense equipped trucks
     are. Two kinds of table cover the four variants (VARIANTS):
       coop      every truck may pair cooperatively with every other at density rho. This is
                 cross-fleet matching with a sharing agreement (V3) at the corridor's equipped share,
                 and also within-fleet matching (V1) at one fleet's own equipped share: the same
                 calculation, because a fleet's trucks always cooperate.
       cross     at density a, a share q of the equipped trucks belong to one fleet (they
                 cooperate among themselves); every other truck is from a different fleet. Pairs
                 across fleets follow one of two rules (matching.py): follower-only (the leader
                 never slows; pessimistic bound) or selfish (each truck acts for itself, with no
                 payments). Both are built from the same arrivals, so they differ only in the rule.
  2. Decisions. A truck's net benefit is N = drafting + smoothing - R. Drafting comes from the
     tables; smoothing is s M p g_s(a), where g_s(a) is Experiment B's private advantage at
     corridor adoption a. A large fleet equips all its corridor trucks or none (it captures its own
     partner effect). Other trucks decide one at a time and differ in congested share s; they are
     split into other fleets and owner-operators (own payback rule), each part modern or older.
     An older truck's first purchase also needs collision avoidance and adaptive cruise; a
     replacement truck has both, so it pays only the kit K. Anyone equips if
     (cost - rebate) / N <= the required payback. The public benefit never enters.
  3. Equilibria. Best responses are repeated until nothing changes: today from no adoption (low);
     at replacement costs from no adoption (later) and from full adoption (high). If later and
     high differ there is a tipping point.
  4. Incentive. A rebate ($ per truck that equips) applies at today's costs until adoption settles,
     then is withdrawn. The smallest rebate after which adoption stays at the high equilibrium at
     replacement costs, unaided, is the one-time incentive (the self-sustaining test). Its CO2 is
     counted against the no-policy path (later), so adoption that replacement brings anyway is not
     credited to the rebate.
  5. Accounting (separate from decisions): private drafting and smoothing fuel, the public CO2 from
     Experiments A x B, incentive cost and cost per tonne, per truck-year.
  6. Corridor totals (Block I): the same sources counted on the corridor itself, in tonnes a year,
     and the kit cost below which adoption sustains itself (the target for a one-time programme).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Optional

import numpy as np
import pandas as pd

from .matching import COOPERATIVE, FOLLOWER_ONLY, SELFISH, PairEconomics, arrivals, build_value_table, greedy_match

STATS = ("value", "fuel", "paired", "coupled")


# ---------------------------------------------------------------------------
# 1. Value tables
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Corridor:
    pe: PairEconomics
    headroom: tuple[float, ...]             # m/s above cruise, per class
    headroom_probs: tuple[float, ...]
    eligible_per_day: float                 # Lambda * psi: trucks a day, one direction, that could platoon
    hour_weights: Optional[tuple[float, ...]] = None


def _pool_stats(rng, corridor: Corridor, table, density: float, own_share: Optional[float],
                min_trucks: int, min_days: int, max_days: int, cross_rule: int = SELFISH) -> dict:
    """Mean per-truck stats for one pool. own_share None: one fleet (all cooperate). Else a pool where a
    share own_share is one fleet and every other truck is a fleet of its own, paired by cross_rule."""
    per_day = corridor.eligible_per_day * density
    days = int(np.clip(np.ceil(min_trucks / max(per_day, 1e-9)), min_days, max_days))
    t = arrivals(rng, per_day, days, corridor.hour_weights)
    n = len(t)
    h = rng.choice(len(corridor.headroom), size=n, p=np.asarray(corridor.headroom_probs) / sum(corridor.headroom_probs))
    if own_share is None:
        fleet, rule, own = np.zeros(n, int), COOPERATIVE, np.ones(n, bool)
    else:
        own = rng.random(n) < own_share
        fleet = np.where(own, -1, np.arange(n))          # own fleet -1, everyone else a fleet of one
        rule = cross_rule
    m = greedy_match(t, fleet, h, table, rule)
    L = corridor.pe.corridor_m
    stats = {}
    for name, mask in (("own", own), ("other", ~own)):
        if mask.any():
            stats[name] = {"value": m["value"][mask].mean(), "fuel": m["fuel"][mask].mean(),
                           "paired": (m["partner"][mask] >= 0).mean(), "coupled": m["coupled_m"][mask].mean() / L,
                           "n": int(mask.sum())}
    return stats


@dataclass
class Tables:
    densities: np.ndarray                    # coop table densities (with 0)
    coop: dict                               # stat -> array over densities
    v2_densities: np.ndarray                 # cross-fleet table densities (with 0)
    v2_q: np.ndarray                         # own-fleet shares
    v2_own: dict                             # rule -> stat -> (n_a, n_q), for FOLLOWER_ONLY and SELFISH
    v2_other: dict
    meta: dict = field(default_factory=dict)

    def coop_at(self, stat: str, rho: float) -> float:
        return float(np.interp(rho, self.densities, self.coop[stat]))

    def v2_at(self, group: str, stat: str, a: float, q: float, rule: int = SELFISH) -> float:
        arr = (self.v2_own if group == "own" else self.v2_other)[rule][stat]
        col = np.array([np.interp(a, self.v2_densities, arr[:, j]) for j in range(len(self.v2_q))])
        return float(np.interp(q, self.v2_q, col))


def build_tables(corridor: Corridor, seed, densities=None, v2_densities=None, v2_q=None,
                 min_trucks: int = 20_000, min_days: int = 5, max_days: int = 5_000) -> Tables:
    """Run the matching simulation on a grid of densities (H4-H5). Seeded: same inputs, same tables."""
    table = build_value_table(corridor.pe, corridor.headroom)
    densities = np.asarray(densities if densities is not None else np.geomspace(1e-3, 1.0, 16))
    v2_densities = np.asarray(v2_densities if v2_densities is not None else
                              (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0))
    v2_q = np.asarray(v2_q if v2_q is not None else (0.0, 0.05, 0.15, 0.3, 0.6, 1.0))
    coop = {s: np.zeros(len(densities) + 1) for s in STATS}
    for k, rho in enumerate(densities, start=1):
        st = _pool_stats(np.random.default_rng([*seed, 41, k]), corridor, table, rho, None,
                         min_trucks, min_days, max_days)["own"]
        for s in STATS:
            coop[s][k] = st[s]
    own, other = {}, {}
    for rule in (FOLLOWER_ONLY, SELFISH):
        own[rule] = {s: np.zeros((len(v2_densities) + 1, len(v2_q))) for s in STATS}
        other[rule] = {s: np.zeros((len(v2_densities) + 1, len(v2_q))) for s in STATS}
        for i, a in enumerate(v2_densities, start=1):
            for j, q in enumerate(v2_q):
                # same seed for both rules: same trucks and headroom, only the rule differs
                st = _pool_stats(np.random.default_rng([*seed, 43, i, j]), corridor, table, a, q,
                                 min_trucks, min_days, max_days, cross_rule=rule)
                src_own = st["own"] if "own" in st else st["other"]      # q = 0: an own truck pairs like anyone else
                src_other = st["other"] if "other" in st else st["own"]
                for s in STATS:
                    own[rule][s][i, j], other[rule][s][i, j] = src_own[s], src_other[s]
    return Tables(np.r_[0.0, densities], coop, np.r_[0.0, v2_densities], v2_q, own, other,
                  meta={"max_gap_s": table.max_gap_s})


# ---------------------------------------------------------------------------
# 2-5. Decisions, equilibria, incentive, accounting
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Curves:
    """Experiments A and B, as functions of corridor adoption a (share of trucks equipped)."""
    shares: np.ndarray
    gs_gal_per_mi: np.ndarray            # private smoothing advantage, gal per congested mile
    public_shape: np.ndarray             # public saving per absorber, relative to the first absorbers
    public_kg_per_absorber_mi: float     # Experiment A base case

    def gs(self, a: float) -> float:
        return float(np.interp(a, self.shares, self.gs_gal_per_mi))

    def public(self, a: float) -> float:
        return self.public_kg_per_absorber_mi * float(np.interp(a, self.shares, self.public_shape))


def curves_from_tables(s10_summary: pd.DataFrame, s9c_cumulative: pd.DataFrame, kg_per_gal: float,
                       depth: int = 100) -> Curves:
    """Experiment B's private advantage and diminishing returns; Experiment A's level at `depth`.

    Private advantage at share a: CO2 saved per absorbing truck minus per non-absorbing truck,
    converted to gallons. At a = 1 there are no non-absorbing trucks; the last value is held.
    """
    d = s10_summary.sort_values("share")
    n_trucks = float(d["n_absorbing"].iloc[-1]) / float(d["share"].iloc[-1])
    n_other = n_trucks - d["n_absorbing"]
    with np.errstate(divide="ignore", invalid="ignore"):
        adv = (d["kg_abs"] / d["n_absorbing"] - d["kg_other"] / n_other) / kg_per_gal
    adv = adv.where(n_other > 0.5).ffill().to_numpy()
    shape = (d["kg_per_absorber"] / d["kg_per_absorber"].iloc[0]).to_numpy()
    level = float(s9c_cumulative.loc[s9c_cumulative["depth"] == depth, "kg_per_platoon_mi"].iloc[0])
    return Curves(d["share"].to_numpy(float), adv, shape, level)


FIRST, REPLACEMENT = "first", "replacement"


@dataclass(frozen=True)
class Segment:
    """Trucks outside the large fleets, deciding one truck at a time."""
    name: str
    share: float                          # share of eligible corridor trucks
    payback_yr: Optional[float] = None    # required payback; None: Money.payback_yr (fleets)
    older_share: float = 0.0              # share without collision avoidance and adaptive cruise


@dataclass(frozen=True)
class Population:
    large_shares: tuple[float, ...]       # each large fleet's share of eligible corridor trucks
    s_large: float                        # congested share of a large fleet's miles
    s_small: tuple[float, float]          # other carriers' congested shares, uniform on this range
    segments: tuple[Segment, ...] = ()    # () means one segment of fleet trucks, all modern

    @property
    def small_share(self) -> float:
        return 1.0 - sum(self.large_shares)

    @cached_property
    def types(self) -> tuple[tuple[float, Optional[float], bool], ...]:
        """(share of corridor trucks, required payback or None, older) for each kind of small-carrier truck."""
        segs = self.segments or (Segment("fleets", self.small_share),)
        if abs(sum(s.share for s in segs) - self.small_share) > 1e-9:
            raise ValueError("segments must cover every truck outside the large fleets")
        return tuple((s.share * w, s.payback_yr, older) for s in segs
                     for older, w in ((False, 1.0 - s.older_share), (True, s.older_share)) if w > 0)

    @cached_property
    def type_weights(self) -> np.ndarray:
        return np.array([w for w, _, _ in self.types])


@dataclass(frozen=True)
class Money:
    annual_miles: float
    platoonable_share: float
    corridor_mi: float
    price: float
    recurring: float                      # R, $/yr
    equipment: float                      # K, the platooning kit: what every truck pays, and all a replacement pays
    payback_yr: float                     # fleets' required payback
    life_yr: int
    kg_per_gal: float
    u_cong: float                         # coupling uptime in congestion (s8)
    adas_cost: float = 0.0                # extra for an older truck's first purchase: collision avoidance + ACC

    @property
    def trips_per_year(self) -> float:
        """Corridor-length trips a year on which a truck could platoon."""
        return self.annual_miles * self.platoonable_share / self.corridor_mi


@dataclass
class State:
    large: np.ndarray                     # 0/1 per large fleet
    small: np.ndarray                     # share equipped, per kind of small-carrier truck (Population.types)

    def adoption(self, pop: Population) -> float:
        return float(np.dot(pop.large_shares, self.large) + np.dot(pop.type_weights, self.small))

    def copy(self) -> "State":
        return State(self.large.copy(), self.small.copy())


class AdoptionModel:
    """Fleet decisions and their consequences for one variant (a key of VARIANTS).

    Two cost phases. FIRST: today's purchase, where an older truck also needs collision avoidance and
    adaptive cruise (Money.adas_cost). REPLACEMENT: once trucks are replaced, every truck pays only the
    kit, because new tractors come with both. Adoption sustains itself if it holds in the REPLACEMENT
    phase without any subsidy.
    """

    def __init__(self, variant: str, tables: Tables, pop: Population, curves: Curves, money: Money):
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant, self.t, self.pop, self.c, self.m = variant, tables, pop, curves, money

    # --- per-truck drafting stats (per corridor trip) ------------------------------------------
    def _large_stat(self, i: int, a_with: float, stat: str) -> float:
        f = self.pop.large_shares[i]
        if self.variant == "within":
            return self.t.coop_at(stat, f)
        if self.variant == "cross_coop":
            return self.t.coop_at(stat, a_with)
        return self.t.v2_at("own", stat, a_with, min(1.0, f / max(a_with, 1e-12)), CROSS_RULE[self.variant])

    def _small_stat(self, a: float, stat: str) -> float:
        if self.variant == "within":
            return 0.0
        if self.variant == "cross_coop":
            return self.t.coop_at(stat, a)
        return self.t.v2_at("other", stat, a, 0.0, CROSS_RULE[self.variant])

    # --- decisions -------------------------------------------------------------------------------
    def cost(self, older: bool, phase: str) -> float:
        """What a truck pays to equip, before any rebate."""
        return self.m.equipment + (self.m.adas_cost if older and phase == FIRST else 0.0)

    def _required(self, rebate: float, older: bool = False, payback: Optional[float] = None,
                  phase: str = FIRST) -> float:
        """Net annual benefit needed to meet the payback rule, after a rebate of `rebate` dollars."""
        return max(self.cost(older, phase) - rebate, 0.0) / (payback if payback is not None else self.m.payback_yr)

    def net_large(self, i: int, a_with: float) -> float:
        m = self.m
        draft = m.trips_per_year * self._large_stat(i, a_with, "value")
        smooth = self.pop.s_large * m.annual_miles * m.price * self.c.gs(a_with)
        return draft + smooth - m.recurring

    def small_share_adopting(self, a: float, rebate: float, phase: str = FIRST) -> np.ndarray:
        """Share equipping, per kind of small-carrier truck: those whose congested share s is high enough."""
        m = self.m
        draft = m.trips_per_year * self._small_stat(a, "value")
        per_s = m.annual_miles * m.price * self.c.gs(a)           # smoothing value per unit of s
        lo, hi = self.pop.s_small
        out = np.empty(len(self.pop.types))
        for j, (_, payback, older) in enumerate(self.pop.types):
            gap = self._required(rebate, older, payback, phase) + m.recurring - draft
            s_star = gap / per_s if per_s > 0 else (-np.inf if gap <= 0 else np.inf)
            out[j] = np.clip((hi - s_star) / (hi - lo), 0.0, 1.0)
        return out

    def best_response(self, st: State, rebate: float, phase: str = FIRST) -> State:
        new = st.copy()
        need = self._required(rebate, phase=phase)                  # large fleets: young trucks, fleet payback
        for i in np.argsort(self.pop.large_shares)[::-1]:          # largest fleets first
            f = self.pop.large_shares[i]
            a_with = new.adoption(self.pop) - f * new.large[i] + f
            new.large[i] = 1.0 if self.net_large(i, a_with) >= need else 0.0
        target = self.small_share_adopting(new.adoption(self.pop), rebate, phase)
        new.small = 0.5 * new.small + 0.5 * target
        return new

    def equilibrium(self, start: State, rebate: float = 0.0, phase: str = FIRST, max_iter: int = 500,
                    tol: float = 1e-6) -> State:
        st = start.copy()
        for _ in range(max_iter):
            nxt = self.best_response(st, rebate, phase)
            if np.array_equal(nxt.large, st.large) and np.max(np.abs(nxt.small - st.small), initial=0.0) < tol:
                return nxt
            st = nxt
        return st

    def none(self) -> State:
        return State(np.zeros(len(self.pop.large_shares)), np.zeros(len(self.pop.types)))

    def everyone(self) -> State:
        return State(np.ones(len(self.pop.large_shares)), np.ones(len(self.pop.types)))

    # --- incentive -------------------------------------------------------------------------------
    def rebate_cost(self, st: State, rebate: float) -> float:
        """Rebate paid per eligible corridor truck: every truck that equips gets it, up to its own cost."""
        large = float(np.dot(self.pop.large_shares, st.large)) * min(rebate, self.cost(False, FIRST))
        small = sum(w * x * min(rebate, self.cost(older, FIRST))
                    for (w, _, older), x in zip(self.pop.types, st.small))
        return large + small

    def incentive(self, tol: float = 0.01) -> dict:
        """Smallest one-time rebate ($ per truck that equips today) after which adoption stays high unaided.

        low     today, no policy (FIRST costs, from no adoption)
        later   no policy, once older trucks have been replaced (REPLACEMENT costs, from no adoption)
        high    the most adoption that sustains itself (REPLACEMENT costs, from everyone)
        A rebate works if adoption reached with it today (FIRST costs) then holds at REPLACEMENT costs
        without it. Zero if no rebate is needed (adoption starts alone, or replacement gets there).
        """
        low = self.equilibrium(self.none(), phase=FIRST)
        later = self.equilibrium(self.none(), phase=REPLACEMENT)
        high = self.equilibrium(self.everyone(), phase=REPLACEMENT)
        pop = self.pop
        a_high = high.adoption(pop)
        out = {"a_low": low.adoption(pop), "a_low_later": later.adoption(pop), "a_high": a_high,
               "tipping": a_high - later.adoption(pop) > tol, "low": low, "later": later, "high": high}

        def lands_high(r):
            during = self.equilibrium(self.none(), rebate=r, phase=FIRST)
            after = self.equilibrium(during, phase=REPLACEMENT)
            return after.adoption(pop) >= a_high - tol, during, after

        ok, during, after = lands_high(0.0)
        if ok:
            out.update(rebate=0.0, a_subsidized=np.nan, cost_per_corridor_truck=0.0, final=after)
            return out
        r_max = self.cost(True, FIRST)
        ok, during, after = lands_high(r_max)
        if not ok:
            out.update(rebate=np.inf, a_subsidized=during.adoption(pop), cost_per_corridor_truck=np.nan,
                       final=after)
            return out
        lo, hi = 0.0, r_max
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            if lands_high(mid)[0]:
                hi = mid
            else:
                lo = mid
        ok, during, after = lands_high(hi)
        out.update(rebate=hi, a_subsidized=during.adoption(pop), final=after,
                   cost_per_corridor_truck=self.rebate_cost(during, hi))
        return out

    def kit_threshold(self, level: float = 0.5, start: str = "everyone", k_max: float = 10_000.0,
                      iters: int = 30) -> float:
        """Highest kit cost K at which adoption at replacement costs (no subsidy) reaches `level`.

        start "everyone": adoption sustains itself once reached; "none": it also starts unaided.
        Returns 0 if no K works and k_max if every K up to k_max does.
        """
        def reaches(k: float) -> bool:
            m = AdoptionModel(self.variant, self.t, self.pop, self.c, replace(self.m, equipment=k))
            st = m.everyone() if start == "everyone" else m.none()
            return m.equilibrium(st, phase=REPLACEMENT).adoption(self.pop) >= level

        if not reaches(0.0):
            return 0.0
        if reaches(k_max):
            return k_max
        lo, hi = 0.0, k_max
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if reaches(mid) else (lo, mid)
        return lo

    # --- accounting (never used in decisions) --------------------------------------------------
    def co2_per_corridor_truck(self, st: State) -> dict:
        """Annual tonnes CO2 saved per eligible corridor truck (equipped or not), by source."""
        m, pop, a = self.m, self.pop, st.adoption(self.pop)
        groups: list[tuple[float, float, Optional[int]]] = [
            (pop.large_shares[i] * st.large[i], pop.s_large, i) for i in range(len(pop.large_shares))]
        lo, hi = pop.s_small
        for (w, _, _), x in zip(pop.types, st.small):
            if x > 0:
                groups.append((w * x, hi - 0.5 * x * (hi - lo), None))  # adopters are those with the highest s
        draft = smooth = public = 0.0
        for w, s, i in groups:
            if w == 0:
                continue
            fuel = self._large_stat(i, a, "fuel") if i is not None else self._small_stat(a, "fuel")
            paired = self._large_stat(i, a, "paired") if i is not None else self._small_stat(a, "paired")
            draft += w * m.trips_per_year * fuel * m.kg_per_gal
            smooth += w * s * m.annual_miles * self.c.gs(a) * m.kg_per_gal
            absorbers = 1.0 - 0.5 * paired * m.u_cong                   # only the leader of a pair absorbs
            public += w * s * m.annual_miles * self.c.public(a) * absorbers
        return {"drafting_t": draft / 1000, "smoothing_t": smooth / 1000, "public_t": public / 1000,
                "total_t": (draft + smooth + public) / 1000, "adoption": a}


# ---------------------------------------------------------------------------
# 6. Corridor totals (Block I): CO2 saved on the corridor itself, not per truck-year
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Traffic:
    """Traffic on the study corridor, for totals. Trucks are assumed spread evenly over the day."""
    trucks_per_dir_day: float             # all combination trucks, one direction
    platoonable_share: float              # psi: share of corridor trips on which a truck could platoon
    corridor_mi: float
    congested_mi: float                   # miles with stop-and-go waves during the peak
    peak_share: float                     # share of a day's trucks that meet the peak (peak hours / 24)
    congestion_days: float                # days a year with the peak (weekdays)
    gal_per_mi_cruise: float              # truck fuel at cruise, for the corridor's total truck CO2

    @property
    def congested_truck_mi_yr(self) -> float:
        return 2 * self.congestion_days * self.trucks_per_dir_day * self.peak_share * self.congested_mi

    @property
    def eligible_trips_yr(self) -> float:
        return 2 * 365 * self.trucks_per_dir_day * self.platoonable_share


def corridor_totals(model: AdoptionModel, st: State, traffic: Traffic) -> dict:
    """Tonnes of CO2 a year saved on the corridor, by source, and as a share of its truck CO2.

    drafting   every eligible corridor trip of an equipped truck saves the table's fuel per trip
    own        every equipped truck in the peak saves Experiment B's private smoothing advantage
    public     every absorbing truck-mile in the peak saves Experiment A's public saving, scaled by
               Experiment B's diminishing returns. Only the leader of a coupled pair absorbs, and only
               platoon-eligible trips pair, so a share psi * paired * u_cong / 2 do not absorb.
    Equipped trucks are a share a of all corridor trucks (the same carriers drive every trip).
    """
    m, pop, a = model.m, model.pop, st.adoption(model.pop)
    fuel_trip = paired = 0.0                                          # adoption-weighted over equipped trucks
    for i, w in enumerate(np.asarray(pop.large_shares) * st.large):
        if w > 0:
            fuel_trip += w * model._large_stat(i, a, "fuel")
            paired += w * model._large_stat(i, a, "paired")
    w_small = float(np.dot(pop.type_weights, st.small))
    if w_small > 0:
        fuel_trip += w_small * model._small_stat(a, "fuel")
        paired += w_small * model._small_stat(a, "paired")
    paired = paired / a if a > 0 else 0.0
    draft_kg = traffic.eligible_trips_yr * fuel_trip * m.kg_per_gal
    equipped_cong_mi = a * traffic.congested_truck_mi_yr
    own_kg = equipped_cong_mi * model.c.gs(a) * m.kg_per_gal
    absorbing_mi = equipped_cong_mi * (1.0 - 0.5 * traffic.platoonable_share * paired * m.u_cong)
    public_kg = absorbing_mi * model.c.public(a)
    truck_kg = 2 * 365 * traffic.trucks_per_dir_day * traffic.corridor_mi * traffic.gal_per_mi_cruise * m.kg_per_gal
    total = draft_kg + own_kg + public_kg
    return {"drafting_t": draft_kg / 1000, "own_t": own_kg / 1000, "public_t": public_kg / 1000,
            "total_t": total / 1000, "share_of_truck_co2": total / truck_kg, "truck_co2_t": truck_kg / 1000}


# ---------------------------------------------------------------------------
# Set-up from config (shared by s11_matching.py and the sensitivity runs)
# ---------------------------------------------------------------------------
def setup_from_config(match=None, econ=None, hour_weights=None) -> tuple[Corridor, Population, Money]:
    """Corridor, fleet population and money terms from config.MATCH and config.ECON."""
    from . import config, economics
    from .energy import TRUCK_ENERGY_AFFINE, steady_gal_per_mile

    mt = match if match is not None else config.MATCH
    e = econ if econ is not None else config.ECON
    mph = config.MPH_TO_MS
    price = e.fuel_cost_per_mi * e.fuel_economy_mpg
    delta = e.savings_coupled                      # the driver incentive is charged per coupled mile in PairEconomics
    u_bar = 1.0 - (mt.congested_mi / mt.corridor_mi) * (mt.peak_hours / 24.0) * (1.0 - mt.u_cong)
    pe = PairEconomics(v=e.v_ref, corridor_m=mt.corridor_mi * 1609.344,
                       gal_per_mi=lambda v: steady_gal_per_mile(TRUCK_ENERGY_AFFINE, v),
                       price=price, time_cost_per_s=mt.time_cost_per_h / 3600.0,
                       delta_lead=2 * delta * (1 - mt.follower_share), delta_follow=2 * delta * mt.follower_share,
                       u_bar=u_bar, coupled_cost_per_mi=e.coupled_mile_cost,
                       lead_slow_max=mt.lead_slow_max_mph * mph,
                       follower_time_value=mt.follower_time_value_per_h / 3600.0)
    corridor = Corridor(pe, tuple(h * mph for h in mt.headroom_mph), tuple(mt.headroom_probs),
                        mt.trucks_per_dir_day * mt.platoonable_share, hour_weights)
    lo, hi = mt.large_share_range
    large = tuple(float(f) for f in np.geomspace(lo, hi, mt.n_large_fleets))
    rest = 1.0 - sum(large)
    oo = min(mt.owner_operator_share, rest)
    segments = (Segment("fleets", rest - oo, None, mt.fleet_older_share),
                Segment("owner-operators", oo, mt.payback_oo_yr, mt.oo_older_share))
    pop = Population(large, e.congested_share, tuple(mt.s_small_range), segments)
    recurring = economics.recurring_cost(e.annual_miles, e.operating_cost_per_mi, e.coordination_cost_per_yr,
                                         e.lead_penalty_per_yr, e.hassle_cost_per_yr)
    money = Money(e.annual_miles, mt.platoonable_share, mt.corridor_mi, price, recurring, e.equipment_cost,
                  e.payback_required_yr, e.equipment_life_yr, config.DIESEL_KG_CO2_PER_GAL, mt.u_cong,
                  mt.adas_cost)
    return corridor, pop, money


def traffic_from_config(match=None, econ=None) -> Traffic:
    """Corridor traffic for the totals, from config.MATCH and config.ECON."""
    from . import config

    mt = match if match is not None else config.MATCH
    e = econ if econ is not None else config.ECON
    return Traffic(mt.trucks_per_dir_day, mt.platoonable_share, mt.corridor_mi, mt.congested_mi,
                   mt.peak_hours / 24.0, mt.congestion_days_per_yr, 1.0 / e.fuel_economy_mpg)


# ---------------------------------------------------------------------------
# Every variant for one set of inputs (s11_matching.py, s11b_sensitivity.py)
# ---------------------------------------------------------------------------
VARIANTS = {"within": "Own fleet only",
            "cross_follower": "Any fleet, follower catches up alone",
            "cross_selfish": "Any fleet, each truck acts for itself",
            "cross_coop": "Any fleet, benefit shared"}
CROSS_RULE = {"cross_follower": FOLLOWER_ONLY, "cross_selfish": SELFISH}   # rule for pairs across fleets
BUSINESS_DAY = (1, 1, 1, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 6, 6, 5, 4, 3, 3, 2, 2, 2, 1, 1)  # [ASSUMED] hourly weights


def evaluate_variants(match=None, econ=None, peaked: bool = False, seed=None, verbose: bool = True,
        b_file: str = "s10_penetration_summary.csv", gs_scale: float = 1.0,
        public_scale: float = 1.0) -> tuple[pd.DataFrame, dict]:
    """Tables, then every variant's equilibria and incentive. Returns (summary, extras).

    b_file        Experiment B summary to read (e.g. the noise-0.1 run for the structural variant)
    gs_scale      multiplies Experiment B's private smoothing advantage (sensitivity)
    public_scale  multiplies Experiment A's public saving per absorber (sensitivity; accounting only)
                  on top of config.MATCH.public_day_factor, which moves the 9 July saving to the median day
    """
    from . import config

    mt = match if match is not None else config.MATCH
    corridor, pop, money = setup_from_config(mt, econ, BUSINESS_DAY if peaked else None)
    traffic = traffic_from_config(mt, econ)
    base = curves_from_tables(pd.read_csv(config.TABLES / b_file),
                              pd.read_csv(config.TABLES / "s9c_reach_cumulative_noise0.2.csv"),
                              money.kg_per_gal, mt.reach_depth)
    curves = Curves(base.shares, base.gs_gal_per_mi * gs_scale, base.public_shape,
                    base.public_kg_per_absorber_mi * mt.public_day_factor * public_scale)
    t0 = time.time()
    tables = build_tables(corridor, seed if seed is not None else [config.SIM.base_seed, 11],
                          min_trucks=mt.min_trucks)
    if verbose:
        print(f"value tables built in {time.time() - t0:.0f} s; pairs can form up to "
              f"{tables.meta['max_gap_s'] / 60:.1f} min apart")
    rows, models, finals = [], {}, {}
    for v in VARIANTS:
        model = AdoptionModel(v, tables, pop, curves, money)
        inc = model.incentive()
        co2_low = model.co2_per_corridor_truck(inc["low"])
        co2_later = model.co2_per_corridor_truck(inc["later"])         # the no-policy counterfactual
        co2_final = model.co2_per_corridor_truck(inc["final"])
        extra_t = (co2_final["total_t"] - co2_later["total_t"]) * money.life_yr
        cost = inc["cost_per_corridor_truck"]
        corr = {lab: corridor_totals(model, inc[key], traffic)
                for lab, key in (("today", "low"), ("later", "later"), ("after", "final"))}
        rows.append({"variant": v, "a_low": inc["a_low"], "a_low_later": inc["a_low_later"],
                     "a_high": inc["a_high"], "tipping": inc["tipping"],
                     "rebate_usd": inc["rebate"], "rebate_share_of_K": inc["rebate"] / money.equipment,
                     "a_during_rebate": inc["a_subsidized"], "a_after": inc["final"].adoption(pop),
                     "cost_per_corridor_truck": cost,
                     "co2_t_per_truck_yr_low": co2_low["total_t"], "co2_t_per_truck_yr_later": co2_later["total_t"],
                     "co2_t_per_truck_yr_after": co2_final["total_t"],
                     "co2_after_drafting": co2_final["drafting_t"], "co2_after_smoothing": co2_final["smoothing_t"],
                     "co2_after_public": co2_final["public_t"],
                     "extra_t_per_truck_life": extra_t,
                     "usd_per_tonne": cost / extra_t if extra_t > 0 and cost > 0 and np.isfinite(cost) else np.nan,
                     **{f"corridor_kt_{lab}": c["total_t"] / 1000 for lab, c in corr.items()},
                     **{f"corridor_kt_after_{k[:-2]}": corr["after"][k] / 1000
                        for k in ("drafting_t", "own_t", "public_t")},
                     "corridor_share_of_truck_co2_after": corr["after"]["share_of_truck_co2"],
                     "corridor_truck_co2_kt": corr["after"]["truck_co2_t"] / 1000,
                     "kit_threshold_sustain": model.kit_threshold(start="everyone"),
                     "kit_threshold_start": model.kit_threshold(start="none"),
                     "large_fleets_equipped_low": int(inc["low"].large.sum()),
                     "large_fleets_equipped_after": int(inc["final"].large.sum())})
        models[v], finals[v] = model, inc["final"]
    return pd.DataFrame(rows), {"tables": tables, "models": models, "finals": finals, "pop": pop, "money": money,
                                "curves": curves, "traffic": traffic}