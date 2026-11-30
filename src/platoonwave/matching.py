"""Partner matching on a long-haul corridor (Block H, paper Sec. 10).

Equipped trucks enter one direction of a corridor of length L at random times. Two of them can
form a two-truck platoon if the rear truck catches up with the front one before the corridor ends
and the pair gains more from drafting over the remaining distance than the catch-up costs.

Catch-up (H2). A front truck A and a rear truck B enter dt apart, so B starts d = v*dt behind.
A slows by dv_L, B speeds up by dv_F (at most its headroom). They close at dv_L + dv_F, merge
after T = d / (dv_L + dv_F) at x_m = (v + dv_F) T from the entry (A has driven x_L = (v - dv_L) T,
and d + x_L = x_m), and drive coupled for D = L - x_m.

Value (H3). Over D the leader saves the share delta_L of its cruise fuel and the follower delta_F,
times the traffic uptime u_bar. Catch-up costs the follower fuel at the higher speed and saves the
leader a little at the lower one. Time: the leader loses x_L/(v - dv_L) - x_L/v, valued at c_h,
because its schedule is set. The follower gains x_m/v - x_m/(v + dv_F), but by default that gain is
not credited: a fleet that cruises at v has already judged that driving faster is not worth it to
them, so arriving earlier is not a benefit of platooning (follower_time_value > 0 credits it).
Each coupled mile costs the driver incentive.

Pairing rules (the three variants of Sec. 10):
    cooperative     the pair chooses dv_L and dv_F to maximize the sum of both values
                    (one fleet, or different fleets that share the benefit)
    follower-only   the leader keeps its speed; the follower alone decides, on its own value
                    (different fleets without an agreement). The leader gets its saving for free.

Matching (H4). Trucks are taken in order of entry. Each unmatched truck pairs with the unmatched
truck behind it, among the next few within reach, that gives the largest positive pair value.
`optimal_matching_value` gives the exact maximum for checking this greedy rule.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import networkx as nx

MILE = 1609.344


@dataclass(frozen=True)
class PairEconomics:
    """Everything the value of one pair depends on. Speeds in m/s, distances in m, money in $."""
    v: float                                    # cruise speed
    corridor_m: float                           # L, shared distance
    gal_per_mi: Callable[[float], float]        # g(v): steady fuel per mile at speed v
    price: float                                # $/gal
    time_cost_per_s: float                      # c_h, $/s of truck time
    delta_lead: float                           # share of cruise fuel the leader saves while coupled
    delta_follow: float                         # same, follower
    u_bar: float = 1.0                          # traffic uptime over the coupled distance
    coupled_cost_per_mi: float = 0.0            # driver incentive per coupled mile, per truck
    lead_slow_max: float = 5 * 0.44704          # dv_L upper bound
    dv_step: float = 0.25 * 0.44704             # grid step for dv_L and dv_F
    follower_time_value: float = 0.0            # $/s credited for the follower's earlier arrival (default none)


def pair_terms(gap_s, dv_l: float, dv_f: float, pe: PairEconomics) -> dict:
    """Value and fuel of a pair for given speed changes; vectorized over gap_s (seconds).

    Infeasible pairs (no closing speed with a positive gap, or merging after the corridor ends)
    get value -inf and fuel 0.
    """
    gap = np.atleast_1d(np.asarray(gap_s, dtype=float))
    v = pe.v
    d = v * gap
    closing = dv_l + dv_f
    with np.errstate(divide="ignore", invalid="ignore"):
        t_catch = np.where(d > 0, d / closing if closing > 0 else np.inf, 0.0)
    x_m = (v + dv_f) * t_catch
    x_l = (v - dv_l) * t_catch
    coupled = pe.corridor_m - x_m
    ok = np.isfinite(t_catch) & (coupled > 0)
    coupled = np.where(ok, coupled, 0.0)
    x_m, x_l = np.where(ok, x_m, 0.0), np.where(ok, x_l, 0.0)

    g0 = pe.gal_per_mi(v)
    coupled_mi = coupled / MILE * pe.u_bar
    lead_gal = g0 * coupled_mi * pe.delta_lead - x_l / MILE * (pe.gal_per_mi(v - dv_l) - g0)
    follow_gal = g0 * coupled_mi * pe.delta_follow - x_m / MILE * (pe.gal_per_mi(v + dv_f) - g0)
    lead_time_lost = x_l / (v - dv_l) - x_l / v
    follow_time_gained = x_m / v - x_m / (v + dv_f)
    incentive = pe.coupled_cost_per_mi * coupled_mi
    lead_val = pe.price * lead_gal - pe.time_cost_per_s * lead_time_lost - incentive
    follow_val = pe.price * follow_gal + pe.follower_time_value * follow_time_gained - incentive
    neg = np.full_like(gap, -np.inf)
    return {"lead_val": np.where(ok, lead_val, neg), "follow_val": np.where(ok, follow_val, neg),
            "lead_gal": np.where(ok, lead_gal, 0.0), "follow_gal": np.where(ok, follow_gal, 0.0),
            "coupled_m": coupled}


@dataclass(frozen=True)
class ValueTable:
    """Best pair value on a 1-second grid of entry gaps, for each follower headroom and rule.

    Arrays have shape (n_headroom, n_gap). Rule 0 is cooperative, rule 1 follower-only.
    """
    gap_step_s: float
    total: np.ndarray        # (2, n_h, n_gap) value used to choose a partner: sum of both
    lead_val: np.ndarray
    follow_val: np.ndarray
    lead_gal: np.ndarray
    follow_gal: np.ndarray
    coupled_m: np.ndarray
    acceptable: np.ndarray   # (2, n_h, n_gap) bool: cooperative sum > 0, or follower value > 0

    @property
    def max_gap_s(self) -> float:
        return self.gap_step_s * (self.total.shape[-1] - 1)


def build_value_table(pe: PairEconomics, headroom: tuple[float, ...], gap_step_s: float = 1.0) -> ValueTable:
    """Tabulate the best speed changes for every gap and headroom (H3 maximized over dv_L, dv_F).

    The largest useful gap is the one a pair could still close before the corridor ends at the
    largest closing speed; beyond it no pair is feasible.
    """
    dv_max = pe.lead_slow_max + max(headroom)
    max_gap = pe.corridor_m * dv_max / (pe.v + max(headroom)) / pe.v
    gaps = np.arange(0.0, max_gap + gap_step_s, gap_step_s)
    lead_grid = np.arange(0.0, pe.lead_slow_max + 1e-9, pe.dv_step)
    keys = ("lead_val", "follow_val", "lead_gal", "follow_gal", "coupled_m")
    out = {k: np.zeros((2, len(headroom), len(gaps))) for k in keys}
    total = np.full((2, len(headroom), len(gaps)), -np.inf)
    accept = np.zeros((2, len(headroom), len(gaps)), dtype=bool)
    for ih, h in enumerate(headroom):
        follow_grid = np.arange(0.0, h + 1e-9, pe.dv_step)
        for rule in (0, 1):
            leads = lead_grid if rule == 0 else np.array([0.0])
            for dl in leads:
                for df in follow_grid:
                    terms = pair_terms(gaps, dl, df, pe)
                    tot = terms["lead_val"] + terms["follow_val"]
                    score = tot if rule == 0 else terms["follow_val"]          # what the decider maximizes
                    better = score > np.where(rule == 0, total[rule, ih], out["follow_val"][rule, ih])
                    better |= ~np.isfinite(total[rule, ih]) & np.isfinite(score)
                    for k in keys:
                        out[k][rule, ih] = np.where(better, terms[k], out[k][rule, ih])
                    total[rule, ih] = np.where(better, tot, total[rule, ih])
            ok = np.isfinite(total[rule, ih])
            accept[rule, ih] = ok & ((total[rule, ih] > 0) if rule == 0 else (out["follow_val"][rule, ih] > 0))
    return ValueTable(gap_step_s, total, **out, acceptable=accept)


def greedy_match(t, fleet, headroom_idx, table: ValueTable, cross_rule: int, k_candidates: int = 4) -> dict:
    """Pair trucks in order of entry (H4).

    t             entry times (s), sorted
    fleet         fleet label per truck (int); trucks of the same fleet always cooperate
    headroom_idx  index into the table's headroom classes, per truck
    cross_rule    rule for trucks of different fleets: 0 cooperative, 1 follower-only
    Returns per-truck arrays: partner index (-1 if none), value to the truck, fuel saved, coupled metres.
    For cooperative pairs the two trucks share the pair value equally (one owner, or a sharing
    agreement); for follower-only pairs each keeps its own value.
    """
    n = len(t)
    partner = np.full(n, -1)
    value = np.zeros(n)
    fuel = np.zeros(n)
    coupled = np.zeros(n)
    step, max_gap = table.gap_step_s, table.max_gap_s
    for i in range(n):
        if partner[i] >= 0:
            continue
        best_j, best_score, best_rule, best_k = -1, 0.0, 0, 0
        seen = 0
        for j in range(i + 1, n):
            gap = t[j] - t[i]
            if gap > max_gap:
                break
            if partner[j] >= 0:
                continue
            seen += 1
            rule = 0 if fleet[i] == fleet[j] else cross_rule
            k = int(round(gap / step))
            h = headroom_idx[j]
            if table.acceptable[rule, h, k] and table.total[rule, h, k] > best_score:
                best_j, best_score, best_rule, best_k = j, table.total[rule, h, k], rule, k
            if seen >= k_candidates:
                break
        if best_j >= 0:
            j, h, k, rule = best_j, headroom_idx[best_j], best_k, best_rule
            partner[i], partner[j] = j, i
            if rule == 0:
                value[i] = value[j] = 0.5 * table.total[0, h, k]
            else:
                value[i], value[j] = table.lead_val[1, h, k], table.follow_val[1, h, k]
            fuel[i], fuel[j] = table.lead_gal[rule, h, k], table.follow_gal[rule, h, k]
            coupled[i] = coupled[j] = table.coupled_m[rule, h, k]
    return {"partner": partner, "value": value, "fuel": fuel, "coupled_m": coupled}


def optimal_matching_value(t, fleet, headroom_idx, table: ValueTable, cross_rule: int) -> float:
    """Exact maximum total pair value over all matchings (for checking greedy_match on small samples)."""
    g = nx.Graph()
    n = len(t)
    for i in range(n):
        for j in range(i + 1, n):
            gap = t[j] - t[i]
            if gap > table.max_gap_s:
                break
            rule = 0 if fleet[i] == fleet[j] else cross_rule
            k, h = int(round(gap / table.gap_step_s)), headroom_idx[j]
            if table.acceptable[rule, h, k]:
                g.add_edge(i, j, weight=float(table.total[rule, h, k]))
    m = nx.max_weight_matching(g)
    return float(sum(g[a][b]["weight"] for a, b in m))


def arrivals(rng: np.random.Generator, per_day: float, days: int, hour_weights=None) -> np.ndarray:
    """Sorted entry times (s) of a Poisson stream with per_day trucks a day, flat or hourly profile."""
    n = rng.poisson(per_day * days)
    if hour_weights is None:
        times = rng.uniform(0.0, 86_400.0 * days, n)
    else:
        w = np.asarray(hour_weights, float) / np.sum(hour_weights)
        hours = rng.choice(24 * days, size=n, p=np.tile(w, days) / days)
        times = 3600.0 * hours + rng.uniform(0.0, 3600.0, n)
    return np.sort(times)