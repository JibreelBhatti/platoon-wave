"""Tests for matching.py: catch-up kinematics, pair value, matching."""
from dataclasses import replace

import numpy as np
import pytest

from platoonwave.matching import (
    COOPERATIVE, FOLLOWER_ONLY, MILE, SELFISH, PairEconomics, arrivals, build_value_table, greedy_match,
    optimal_matching_value, pair_terms,
)

V = 29.0576                                   # 65 mph


def air_only(**kw) -> PairEconomics:
    """Fuel per distance proportional to v^2 (air drag only), as in Liang et al. (2016), Sec. IV-B."""
    base = PairEconomics(v=V, corridor_m=200_000.0, gal_per_mi=lambda v: (v / V) ** 2, price=1.0,
                         time_cost_per_s=0.0, delta_lead=0.0, delta_follow=0.32, lead_slow_max=0.0)
    return replace(base, **kw)


def break_even_ratio(pe, dv_f):
    """Largest corridor/gap ratio at which a follower-only catch-up at dv_f just breaks even."""
    gaps = np.linspace(1.0, 4000.0, 400_000)
    val = pair_terms(gaps, 0.0, dv_f, pe)["follow_val"]
    last_positive = gaps[np.where(val > 0)[0].max()]
    return pe.corridor_m / (V * last_positive)


def test_catch_up_kinematics():
    """d + x_L = x_m, and the pair drives coupled for L - x_m."""
    pe = air_only(lead_slow_max=3.0)
    gap, dl, df = 60.0, 1.0, 2.0
    t_catch = V * gap / (dl + df)
    x_m = (V + df) * t_catch
    r = pair_terms(gap, dl, df, pe)
    assert r["coupled_m"][0] == pytest.approx(pe.corridor_m - x_m)
    assert V * gap + (V - dl) * t_catch == pytest.approx(x_m)


def test_reproduces_liang_pure_catch_up():
    """Air-drag-only fuel and a 32% drag cut: best to drive about 30% faster, break-even ratio ~12.5.

    Liang et al. (2016) report both. Their ratio counts distance from the merge-free start and so is
    one less than ours (their footnote 2): ours - 1 should match their 12.5 to within a few percent.
    """
    pe = air_only()
    ks = np.linspace(0.1, 0.6, 51)
    ratios = np.array([break_even_ratio(pe, k * V) for k in ks])
    closed = (1 + ks) / ks * (1 + ((1 + ks) ** 2 - 1) / 0.32)
    np.testing.assert_allclose(ratios, closed, rtol=2e-3)
    assert ks[ratios.argmin()] == pytest.approx(0.30, abs=0.02)
    assert ratios.min() - 1 == pytest.approx(12.5, rel=0.03)


def test_no_catch_up_needed_for_trucks_entering_together():
    pe = air_only(delta_lead=0.03, delta_follow=0.075)
    r = pair_terms(0.0, 0.0, 0.0, pe)
    assert r["coupled_m"][0] == pytest.approx(pe.corridor_m)
    assert r["follow_gal"][0] == pytest.approx(0.075 * pe.corridor_m / MILE)


def test_value_falls_with_gap_and_rises_with_headroom():
    """With rolling resistance in the fuel and the leader's time priced, a wider gap is never worth more."""
    pe = air_only(gal_per_mi=lambda v: 0.08 + 0.07 * (v / V) ** 2, price=3.37, time_cost_per_s=85 / 3600,
                  delta_lead=0.03, delta_follow=0.075, lead_slow_max=5 * 0.44704, corridor_m=133 * MILE)
    tab = build_value_table(pe, headroom=(0.0, 3 * 0.44704, 5 * 0.44704))
    for rule in (0, 1):
        for ih in range(3):
            v = tab.total[rule, ih]
            v = v[np.isfinite(v)]
            assert np.all(np.diff(v) <= 1e-9)                           # farther apart, less value
    coop = tab.total[0]
    both = np.isfinite(coop[0]) & np.isfinite(coop[2])
    assert np.all(coop[2][both] >= coop[0][both] - 1e-9)                # more headroom never hurts
    assert not tab.acceptable[1, 0, 1:].any()                           # no headroom, no lead help: gap 0 only


def test_greedy_is_close_to_optimal():
    pe = air_only(delta_lead=0.03, delta_follow=0.075, lead_slow_max=5 * 0.44704, corridor_m=133 * MILE)
    tab = build_value_table(pe, headroom=(0.0, 3 * 0.44704, 5 * 0.44704))
    rng = np.random.default_rng(1)
    for rule in (COOPERATIVE, FOLLOWER_ONLY, SELFISH):
        t = arrivals(rng, per_day=800, days=1)[:300]
        fleet = rng.integers(0, 3, len(t))
        h = rng.integers(0, 3, len(t))
        g = greedy_match(t, fleet, h, tab, cross_rule=rule)
        got = sum(tab.total[0 if fleet[i] == fleet[j] else rule, h[j], int(round(t[j] - t[i]))]
                  for i, j in enumerate(g["partner"]) if j > i)
        best = optimal_matching_value(t, fleet, h, tab, rule)
        assert got >= 0.9 * best


def test_pairs_are_mutual_and_values_add_up():
    pe = air_only(delta_lead=0.03, delta_follow=0.075, lead_slow_max=5 * 0.44704, corridor_m=133 * MILE)
    tab = build_value_table(pe, headroom=(0.0, 5 * 0.44704))
    rng = np.random.default_rng(2)
    t = arrivals(rng, per_day=500, days=2)
    fleet, h = np.zeros(len(t), int), rng.integers(0, 2, len(t))
    g = greedy_match(t, fleet, h, tab, cross_rule=0)
    p = g["partner"]
    paired = p >= 0
    assert np.all(p[p[paired]] == np.where(paired)[0])               # i's partner's partner is i
    assert np.all(g["value"][~paired] == 0) and np.all(g["value"][paired] > 0)


def test_arrivals_rate_and_profile():
    rng = np.random.default_rng(3)
    t = arrivals(rng, per_day=1000, days=30)
    assert len(t) / 30 == pytest.approx(1000, rel=0.03) and np.all(np.diff(t) >= 0)
    w = np.r_[np.zeros(12), np.ones(12)]                            # afternoon only
    t2 = arrivals(rng, per_day=1000, days=5, hour_weights=w)
    assert np.all((t2 % 86_400) >= 12 * 3600)


def realistic():
    return air_only(gal_per_mi=lambda v: 0.08 + 0.07 * (v / V) ** 2, price=3.37, time_cost_per_s=85 / 3600,
                    delta_lead=0.03, delta_follow=0.075, lead_slow_max=5 * 0.44704, corridor_m=133 * MILE)


def test_selfish_choices_are_best_responses():
    """The follower's speed-up is its best reply to the leader's slow-down, and the leader's slow-down
    is best for the leader given that reply (a refusal by either side counts as zero)."""
    pe = realistic()
    headroom = (0.0, 3 * 0.44704)
    tab = build_value_table(pe, headroom)
    lead_grid = np.arange(0.0, pe.lead_slow_max + 1e-9, pe.dv_step)
    for ih, h in enumerate(headroom):
        follow_grid = np.arange(0.0, h + 1e-9, pe.dv_step)
        for gap in (0, 10, 40, 90, 150, 220, 400):
            if not tab.acceptable[SELFISH, ih, gap]:
                continue
            dl, df = tab.lead_slow[SELFISH, ih, gap], tab.follow_fast[SELFISH, ih, gap]
            f_now = [pair_terms(gap, dl, x, pe)["follow_val"][0] for x in follow_grid]
            assert pair_terms(gap, dl, df, pe)["follow_val"][0] == pytest.approx(max(f_now))
            lead_best = 0.0
            for x in lead_grid:
                f = [pair_terms(gap, x, y, pe)["follow_val"][0] for y in follow_grid]
                k = int(np.argmax(f))
                if f[k] > 0:
                    lead_best = max(lead_best, pair_terms(gap, x, follow_grid[k], pe)["lead_val"][0])
            assert tab.lead_val[SELFISH, ih, gap] == pytest.approx(lead_best)


def test_selfish_pairs_are_voluntary_and_bounded_by_cooperation():
    tab = build_value_table(realistic(), headroom=(0.0, 3 * 0.44704, 5 * 0.44704))
    acc = tab.acceptable[SELFISH]
    assert np.all(tab.lead_val[SELFISH][acc] >= 0) and np.all(tab.follow_val[SELFISH][acc] > 0)
    assert np.all(tab.total[SELFISH][acc] <= tab.total[COOPERATIVE][acc] + 1e-9)      # sharing can only add
    assert np.all(acc[tab.acceptable[FOLLOWER_ONLY]])          # whatever forms without the leader still forms


def test_selfish_leader_slows_only_when_no_platoon_would_form_otherwise():
    """Speed-limited follower: the leader slows for short gaps (otherwise it saves nothing), not long ones.
    A follower that closes the gap alone: with these costs the leader never slows for it."""
    tab = build_value_table(realistic(), headroom=(0.0, 3 * 0.44704, 5 * 0.44704))
    assert tab.acceptable[SELFISH, 0, 1:60].all() and not tab.acceptable[SELFISH, 0, 200:].any()
    assert np.all(tab.lead_slow[SELFISH, 0, 1:60] > 0)
    for ih in (1, 2):
        alone = tab.acceptable[FOLLOWER_ONLY, ih]
        assert np.all(tab.lead_slow[SELFISH, ih][alone] == 0)