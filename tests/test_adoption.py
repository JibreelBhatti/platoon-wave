"""Tests for adoption.py: tables, decisions, equilibria, incentive and accounting."""
import numpy as np
import pandas as pd
import pytest

from dataclasses import replace

from platoonwave.adoption import (
    FIRST, REPLACEMENT, AdoptionModel, Corridor, Curves, Money, Population, Segment, Tables, build_tables,
    curves_from_tables,
)
from platoonwave.matching import FOLLOWER_ONLY, MILE, SELFISH, PairEconomics

MPH = 0.44704
V = 65 * MPH
MONEY = Money(annual_miles=110_000, platoonable_share=0.557, corridor_mi=133, price=3.37, recurring=300,
              equipment=1_050, payback_yr=1.5, life_yr=5, kg_per_gal=10.21, u_cong=0.267)
POP = Population(large_shares=(0.05, 0.02, 0.01), s_large=0.10, s_small=(0.05, 0.25))


def corridor(lam=2_500.0):
    pe = PairEconomics(v=V, corridor_m=133 * MILE, gal_per_mi=lambda v: 0.08 + 0.063 * (v / V) ** 2,
                       price=3.37, time_cost_per_s=85 / 3600, delta_lead=0.03, delta_follow=0.075,
                       lead_slow_max=5 * MPH)
    return Corridor(pe, (0.0, 3 * MPH, 5 * MPH), (0.23, 0.26, 0.51), lam)


def toy_tables(value_per_trip):
    """Tables where the drafting value per trip is value_per_trip(density), same for every variant."""
    d = np.r_[0.0, np.geomspace(1e-3, 1, 16)]
    coop = {"value": np.array([value_per_trip(x) for x in d]), "fuel": np.zeros(len(d)),
            "paired": np.zeros(len(d)), "coupled": np.zeros(len(d))}
    v2d, q = np.r_[0.0, 0.5, 1.0], np.array([0.0, 1.0])
    own = {r: {k: np.zeros((3, 2)) for k in coop} for r in (FOLLOWER_ONLY, SELFISH)}
    other = {r: {k: np.zeros((3, 2)) for k in coop} for r in (FOLLOWER_ONLY, SELFISH)}
    return Tables(d, coop, v2d, q, own, other)


def flat_curves(gs):
    return Curves(np.array([0.0, 1.0]), np.array([gs, gs]), np.array([1.0, 1.0]), 2.65)


def test_tables_are_reproducible_and_density_helps():
    c = corridor()
    a = build_tables(c, seed=[1], densities=(0.01, 0.1, 0.5, 1.0), v2_densities=(0.5,), v2_q=(0.0, 1.0),
                     min_trucks=4_000)
    b = build_tables(c, seed=[1], densities=(0.01, 0.1, 0.5, 1.0), v2_densities=(0.5,), v2_q=(0.0, 1.0),
                     min_trucks=4_000)
    np.testing.assert_array_equal(a.coop["value"], b.coop["value"])
    assert a.coop["paired"][0] == 0 and np.all(np.diff(a.coop["paired"]) > 0)     # more trucks, more partners
    # a cross-fleet pool where every truck is in one fleet is the cooperative pool, under either rule
    for rule in (FOLLOWER_ONLY, SELFISH):
        assert a.v2_own[rule]["paired"][1, 1] == pytest.approx(np.interp(0.5, a.densities, a.coop["paired"]),
                                                               abs=0.03)
    # among strangers, a leader acting for itself never leaves fewer trucks paired than a passive one
    assert a.v2_other[SELFISH]["paired"][1, 0] >= a.v2_other[FOLLOWER_ONLY]["paired"][1, 0] - 0.01


def test_no_tipping_when_smoothing_alone_pays_everyone():
    # g_s = 0.1: smoothing alone is worth s x $37,070 a year, so even s = 0.05 clears the $1,000 needed
    m = AdoptionModel("cross_coop", toy_tables(lambda x: 0.0), POP, flat_curves(0.1), MONEY)
    inc = m.incentive()
    assert not inc["tipping"] and inc["a_low"] == pytest.approx(1.0)


def test_partner_effect_creates_a_tipping_point_and_the_rebate_is_minimal():
    # drafting worth up to ~$30 a trip at full density; smoothing alone too small to pay
    m = AdoptionModel("cross_coop", toy_tables(lambda x: 30.0 * x), POP, flat_curves(0.002), MONEY)
    inc = m.incentive()
    assert inc["tipping"] and inc["a_low"] < 0.05 and inc["a_high"] > 0.9
    assert 0 < inc["rebate"] <= MONEY.equipment                              # dollars per truck
    during = m.equilibrium(m.none(), rebate=inc["rebate"] - 20)             # $20 less: falls back
    assert m.equilibrium(during).adoption(POP) < inc["a_high"] - 0.01


def test_within_fleet_ignores_other_fleets():
    m = AdoptionModel("within", toy_tables(lambda x: 30.0 * x), POP, flat_curves(0.0), MONEY)
    assert m.net_large(0, 1.0) == m.net_large(0, 0.05)                    # only the fleet's own density counts
    assert np.all(m.small_share_adopting(1.0, 0.0) == 0.0)                  # small carriers cannot self-match


def test_nobody_equipped_saves_nothing():
    m = AdoptionModel("cross_coop", toy_tables(lambda x: 30.0 * x), POP, flat_curves(0.01), MONEY)
    assert m.co2_per_corridor_truck(m.none())["total_t"] == 0.0


def test_curves_reproduce_experiment_b_by_hand():
    """Deterministic s10 run: private advantage 0.0155 gal/mi at 5%, 0.0082 at 50%; value 0.71 of the first."""
    s10 = pd.DataFrame({"share": [0.05, 0.1, 0.25, 0.3, 0.5, 1.0],
                        "n_absorbing": [1.415, 3.145, 7.825, 9.465, 15.255, 30.45],
                        "kg_abs": [0.296, 0.750, 2.809, 3.744, 7.496, 18.800],
                        "kg_other": [1.472, 2.879, 5.430, 5.935, 6.195, 0.0],
                        "kg_per_absorber": [1.528, 1.409, 1.280, 1.242, 1.087, 0.746]})
    s9c = pd.DataFrame({"depth": [10, 100], "kg_per_platoon_mi": [0.61, 2.65]})
    c = curves_from_tables(s10, s9c, kg_per_gal=10.21)
    assert c.gs(0.05) == pytest.approx(0.0155, abs=2e-4) and c.gs(0.5) == pytest.approx(0.0082, abs=2e-4)
    assert c.gs(1.0) == c.gs(0.5)                                          # held at full adoption
    assert c.public(0.5) == pytest.approx(2.65 * 1.087 / 1.528)



def test_each_cross_fleet_variant_reads_its_own_rule():
    t = toy_tables(lambda x: 0.0)
    t.v2_other[FOLLOWER_ONLY]["value"][:] = 1.0
    t.v2_other[SELFISH]["value"][:] = 5.0
    curves = flat_curves(0.0)
    assert AdoptionModel("cross_follower", t, POP, curves, MONEY)._small_stat(0.5, "value") == 1.0
    assert AdoptionModel("cross_selfish", t, POP, curves, MONEY)._small_stat(0.5, "value") == 5.0
    with pytest.raises(ValueError):
        AdoptionModel("cross_unknown", t, POP, curves, MONEY)


def older_population(older_share=1.0, payback=None):
    return Population(large_shares=(0.05,), s_large=0.10, s_small=(0.05, 0.25),
                      segments=(Segment("fleets", 0.95, payback, older_share),))


def test_segments_must_cover_every_small_carrier_truck():
    with pytest.raises(ValueError):
        _ = Population((0.05,), 0.1, (0.05, 0.25), (Segment("fleets", 0.5),)).types


def test_older_trucks_wait_for_replacement_and_the_rebate_is_not_credited_with_it():
    """Smoothing pays for the kit ($1,050) but not for kit + collision avoidance + ACC ($2,800).
    Older trucks stay out today and join at replacement, with no rebate needed."""
    money = replace(MONEY, adas_cost=1_750)
    pop = older_population()
    m = AdoptionModel("cross_coop", toy_tables(lambda x: 0.0), pop, flat_curves(0.1), money)
    assert m.cost(True, FIRST) == 2_800 and m.cost(True, REPLACEMENT) == m.cost(False, FIRST) == 1_050
    inc = m.incentive()
    assert inc["a_low"] < inc["a_low_later"] and inc["a_low_later"] == pytest.approx(inc["a_high"])
    assert not inc["tipping"] and inc["rebate"] == 0.0 and inc["cost_per_corridor_truck"] == 0.0


def test_a_shorter_required_payback_means_fewer_trucks_equip():
    m_fleet = AdoptionModel("cross_coop", toy_tables(lambda x: 0.0), older_population(0.0), flat_curves(0.02), MONEY)
    m_oo = AdoptionModel("cross_coop", toy_tables(lambda x: 0.0), older_population(0.0, 0.8), flat_curves(0.02),
                         MONEY)
    fleet, oo = m_fleet.small_share_adopting(0.5, 0.0)[0], m_oo.small_share_adopting(0.5, 0.0)[0]
    assert 0 < oo < fleet < 1


def test_rebate_paid_to_each_truck_is_capped_at_its_own_cost():
    money = replace(MONEY, adas_cost=1_750)
    m = AdoptionModel("cross_coop", toy_tables(lambda x: 0.0), older_population(0.5), flat_curves(0.0), money)
    st = m.everyone()
    # large fleet 5% and modern half of the rest capped at $1,050; older half gets the full $2,000
    assert m.rebate_cost(st, 2_000) == pytest.approx(0.05 * 1_050 + 0.475 * 1_050 + 0.475 * 2_000)



def toy_traffic(**kw):
    from platoonwave.adoption import Traffic
    base = dict(trucks_per_dir_day=4_000.0, platoonable_share=0.5, corridor_mi=100.0, congested_mi=20.0,
                peak_share=0.25, congestion_days=250.0, gal_per_mi_cruise=1 / 7)
    base.update(kw)
    return Traffic(**base)


def test_corridor_totals_match_a_hand_calculation():
    """Everyone equipped; 0.5 gal saved per trip, half the trucks paired, flat smoothing and public curves."""
    from platoonwave.adoption import corridor_totals
    t = toy_tables(lambda x: 0.0)
    t.coop["fuel"][:] = 0.5
    t.coop["paired"][:] = 0.5
    m = AdoptionModel("cross_coop", t, POP, flat_curves(0.01), MONEY)
    tr = toy_traffic()
    out = corridor_totals(m, m.everyone(), tr)
    trips = 2 * 365 * 4_000 * 0.5
    cong = 2 * 250 * 4_000 * 0.25 * 20
    assert out["drafting_t"] == pytest.approx(trips * 0.5 * 10.21 / 1000)
    assert out["own_t"] == pytest.approx(cong * 0.01 * 10.21 / 1000)
    assert out["public_t"] == pytest.approx(cong * (1 - 0.5 * 0.5 * 0.5 * 0.267) * 2.65 / 1000)
    assert out["total_t"] == pytest.approx(out["drafting_t"] + out["own_t"] + out["public_t"])
    truck_t = 2 * 365 * 4_000 * 100 / 7 * 10.21 / 1000
    assert out["share_of_truck_co2"] == pytest.approx(out["total_t"] / truck_t)


def test_corridor_totals_are_zero_with_no_adoption():
    from platoonwave.adoption import corridor_totals
    m = AdoptionModel("cross_coop", toy_tables(lambda x: 1.0), POP, flat_curves(0.01), MONEY)
    assert corridor_totals(m, m.none(), toy_traffic())["total_t"] == 0.0


def test_kit_threshold_is_payback_times_net_benefit():
    """Smoothing only, no partner effect: a truck nets N = s M p g_s - R, so adoption reaches 50% exactly
    when K <= P x N at the congested share s that splits the trucks in half."""
    m = AdoptionModel("cross_coop", toy_tables(lambda x: 0.0), POP, flat_curves(0.01), MONEY)
    large = sum(POP.large_shares)                           # large fleets have s = 0.10, below s_needed
    s_needed = 0.25 - (0.5 / (1 - large)) * 0.20           # small-carrier s at which half of all trucks equip
    n = s_needed * MONEY.annual_miles * MONEY.price * 0.01 - MONEY.recurring
    assert n > 0
    assert m.kit_threshold(level=0.5) == pytest.approx(MONEY.payback_yr * n, rel=1e-3)
    assert m.kit_threshold(level=0.5, start="none") == pytest.approx(MONEY.payback_yr * n, rel=1e-3)


def test_public_day_factor_is_below_one_and_matches_check_days():
    """The public saving is moved from 9 July (largest waves) to the median day: conservative, so < 1,
    and equal to check_days.py's ratio when that table exists."""
    from platoonwave import config
    f = config.MATCH.public_day_factor
    assert 0.5 < f < 1.0
    path = config.TABLES / "check_days.csv"
    if not path.exists():
        pytest.skip("check_days.csv not generated (scripts/checks/check_days.py)")
    d = pd.read_csv(path).set_index("case")
    assert f == pytest.approx(float(d.loc["median", "public100_vs_base"]), abs=0.005)