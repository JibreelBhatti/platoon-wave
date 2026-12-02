"""Tests for platoonwave.economics (paper Sec. 5).

Three kinds of check:
  1. algebra: the thresholds invert the payback and NPV definitions,
  2. identities the paper proves (ordering of thresholds, P at break-even),
  3. published numbers: NACFE's payback calculator (2016, p. 59).
"""

import math
import random

import pytest

from platoonwave import economics as ec


# ---------------------------------------------------------------- capital recovery factor
def test_crf_known_values():
    # $10,000 over 10 years at 8% costs about $1,490 a year (paper example)
    assert ec.annualized_capital_cost(10_000, 0.08, 10) == pytest.approx(1490.3, abs=0.1)
    assert ec.crf(0.07, 5) == pytest.approx(0.243891, abs=1e-6)


def test_crf_zero_rate_is_one_over_n():
    assert ec.crf(0.0, 5) == pytest.approx(0.2)


def test_crf_is_continuous_at_zero_rate():
    assert ec.crf(1e-9, 5) == pytest.approx(0.2, rel=1e-6)
    assert ec.crf(1e-15, 5) == pytest.approx(0.2, rel=1e-6)


def test_annualization_identity():
    """K equals the discounted sum of its annualized payments (Eq. annualization)."""
    k, i, n = 1_050.0, 0.07, 5
    k_ann = ec.annualized_capital_cost(k, i, n)
    assert sum(k_ann / (1 + i) ** t for t in range(1, n + 1)) == pytest.approx(k)


def test_crf_rejects_bad_inputs():
    with pytest.raises(ValueError):
        ec.crf(-0.01, 5)
    with pytest.raises(ValueError):
        ec.crf(0.07, 0)


# ---------------------------------------------------------------- payback
def test_payback_matches_definition():
    assert ec.payback_years(0.5, k=1_000, phi=3_000, r=500) == pytest.approx(1_000 / 1_000)


def test_payback_infinite_when_savings_do_not_exceed_recurring_costs():
    assert ec.payback_years(0.1, k=1_000, phi=3_000, r=300) == math.inf   # equal
    assert ec.payback_years(0.05, k=1_000, phi=3_000, r=300) == math.inf  # below


def test_payback_threshold_inverts_payback():
    k, p_req, phi, r = 1_050, 1.5, 2_000, 300
    u = ec.u_eff_pay(k, p_req, phi, r)
    assert ec.payback_years(u, k, phi, r) == pytest.approx(p_req)
    assert ec.payback_years(u * 1.01, k, phi, r) < p_req
    assert ec.payback_years(u * 0.99, k, phi, r) > p_req


def test_hand_calculation_checks():
    """The three checks from the Block B setup (f = 0.482, M = 65,000, P_req = 1.5)."""
    f, m = 0.482, 65_000
    phi_4 = ec.reference_savings(0.04, f, m)
    phi_7 = ec.reference_savings(0.07, f, m)
    assert ec.u_eff_pay(1_050, 1.5, phi_4, 0) == pytest.approx(0.559, abs=0.001)
    assert ec.u_eff_pay(1_050, 1.5, phi_7, 0) == pytest.approx(0.319, abs=0.001)
    assert ec.u_eff_pay(2_800, 1.5, phi_4, 0) > 1.0   # infeasible even at 100% uptime


def test_threshold_infinite_without_savings():
    assert ec.u_eff_pay(1_050, 1.5, phi=0.0, r=0.0) == math.inf
    assert ec.u_eff_breakeven(1_050, 0.07, 5, phi=-5.0, r=0.0) == math.inf


def test_threshold_clipped_at_zero_when_costs_are_negative():
    # an uptime-independent saving larger than the capital charge: pays at any uptime
    assert ec.u_eff_pay(1_050, 1.5, phi=2_000, r=-5_000) == 0.0


def test_max_equipment_price_inverts_threshold():
    phi, r, p_req, u = 2_000.0, 300.0, 1.5, 0.6
    k_max = ec.max_equipment_price(u, p_req, phi, r)
    assert ec.u_eff_pay(k_max, p_req, phi, r) == pytest.approx(u)
    assert ec.max_equipment_price(0.05, p_req, phi, r) == 0.0   # savings below recurring costs


# ---------------------------------------------------------------- break-even and NPV
def test_npv_zero_at_breakeven_and_signs_around_it():
    k, i, n, phi, r = 1_050, 0.07, 5, 2_000, 300
    u = ec.u_eff_breakeven(k, i, n, phi, r)
    assert ec.npv(u, k, phi, r, i, n) == pytest.approx(0.0, abs=1e-9)
    assert ec.npv(u * 1.05, k, phi, r, i, n) > 0
    assert ec.npv(u * 0.95, k, phi, r, i, n) < 0


def test_npv_matches_explicit_discounting():
    k, i, n, phi, r, u = 1_050, 0.07, 5, 2_000, 300, 0.6
    explicit = -k + sum((phi * u - r) / (1 + i) ** t for t in range(1, n + 1))
    assert ec.npv(u, k, phi, r, i, n) == pytest.approx(explicit)


def test_operating_breakeven():
    assert ec.u_eff_operating_breakeven(phi=2_000, r=300) == pytest.approx(0.15)


# ---------------------------------------------------------------- identities from the paper
def test_p_crit_example_from_paper():
    assert ec.p_crit(0.08, 10) == pytest.approx(6.71, abs=0.01)
    assert ec.p_crit(0.07, 5) == pytest.approx(4.10, abs=0.01)
    assert ec.p_crit(0.0, 7) == pytest.approx(7.0)


def test_payback_at_breakeven_equals_p_crit():
    k, i, n, phi, r = 1_050, 0.07, 5, 2_000, 300
    u = ec.u_eff_breakeven(k, i, n, phi, r)
    assert ec.payback_years(u, k, phi, r) == pytest.approx(ec.p_crit(i, n))


def test_ordering_depends_only_on_p_req_i_n():
    """u*_pay > u* exactly when P_req < P_crit, whatever K, R and Phi are."""
    rng = random.Random(0)
    for _ in range(500):
        k = rng.uniform(100, 5_000)
        r = rng.uniform(0, 1_000)
        phi = rng.uniform(500, 5_000)
        p_req = rng.uniform(0.3, 8.0)
        i = rng.uniform(0.0, 0.2)
        n = rng.randint(2, 12)
        pay = ec.u_eff_pay(k, p_req, phi, r)
        be = ec.u_eff_breakeven(k, i, n, phi, r)
        if math.isclose(p_req, ec.p_crit(i, n), rel_tol=1e-9):
            continue
        assert (pay > be) == (p_req < ec.p_crit(i, n)) == ec.payback_is_stricter(p_req, i, n)


def test_required_uptime_is_the_larger_threshold():
    rng = random.Random(1)
    for _ in range(200):
        k, r = rng.uniform(100, 5_000), rng.uniform(0, 500)
        phi, p_req = rng.uniform(800, 5_000), rng.uniform(0.5, 6.0)
        i, n = rng.uniform(0.0, 0.15), rng.randint(2, 10)
        expected = max(ec.u_eff_breakeven(k, i, n, phi, r), ec.u_eff_pay(k, p_req, phi, r))
        assert ec.u_eff_required(k, p_req, i, n, phi, r) == pytest.approx(expected)


def test_payback_band_width_matches_closed_form():
    k, p_req, i, n, phi, r = 1_050, 1.5, 0.07, 5, 2_000, 300
    lo, hi = ec.payback_band(k, p_req, i, n, phi, r)
    assert hi - lo == pytest.approx(k / phi * (1 / p_req - ec.crf(i, n)))


# ---------------------------------------------------------------- physical uptime and feasibility
def test_physical_uptime_needed_and_feasibility():
    assert ec.physical_uptime_needed(0.4, 0.8) == pytest.approx(0.5)
    assert ec.feasible(0.4, 0.8)
    assert not ec.feasible(0.9, 0.8)           # would need 112.5% uptime
    assert not ec.feasible(0.2, 0.0)           # no coupled speed value at all


# ---------------------------------------------------------------- published numbers: NACFE (2016), p. 59
# Inputs from NACFE's payback calculator: 110,000 mi/yr per tractor, 7 mpg, $3.00/gal,
# follower saves 7.5% and leader 3% (50/50 split, so 5.25%), $0.0075 per platooned mile
# driver incentive, $200 subscription + $50 maintenance + $50 training per year.
# Scenario 1 adds $500/yr repair and insurance savings. Published paybacks:
# 23.4, 13.4 and 24.0 months.
NACFE_F = 3.00 / 7.0       # $/mi
NACFE_M = 110_000
NACFE_DELTA = ec.delta_net(0.0525, NACFE_F, 0.0075)   # 0.035 once the incentive is netted out
NACFE_PHI = ec.reference_savings(NACFE_DELTA, NACFE_F, NACFE_M)
NACFE_R = ec.recurring_cost(NACFE_M, c_coord=200, h=100)


def test_nacfe_delta_net():
    assert NACFE_DELTA == pytest.approx(0.035)
    assert NACFE_PHI == pytest.approx(1_650.0)


@pytest.mark.parametrize(
    "label, u, k, r, months",
    [
        ("scenario 1: 75% platooning, full equipment, repair savings", 0.75, 2_800, NACFE_R - 500, 23.4),
        ("scenario 2: 75% platooning, technology already bought", 0.75, 1_050, NACFE_R, 13.4),
        ("scenario 3: 50% platooning, technology already bought", 0.50, 1_050, NACFE_R, 24.0),
    ],
)
def test_reproduces_nacfe_payback(label, u, k, r, months):
    assert 12 * ec.payback_years(u, k, NACFE_PHI, r) == pytest.approx(months, abs=0.05), label


# ---------------------------------------------------------------- bundle
def test_thresholds_bundle_is_consistent():
    t = ec.thresholds(1_050, 1.5, 0.07, 5, phi=2_000.0, r=300.0)
    assert t.u_required == max(t.u_breakeven, t.u_pay)
    assert t.payback_stricter == (t.u_pay > t.u_breakeven)
    assert t.k_ann == pytest.approx(1_050 * ec.crf(0.07, 5))
    assert t.feasible_at_kappa_1 == (t.u_required <= 1.0)



# ---------------------------------------------------------------- smoothing savings (Block F)
def test_smoothing_savings_formula_and_validation():
    assert ec.smoothing_savings(0.1, 110_000, 0.0085, 3.37) == pytest.approx(0.1 * 110_000 * 0.0085 * 3.37)
    with pytest.raises(ValueError):
        ec.smoothing_savings(1.5, 110_000, 0.0085, 3.37)


def test_smoothing_off_reproduces_original_thresholds():
    a = ec.thresholds_from_config()
    b = ec.thresholds_from_config(include_smoothing=False)
    assert a == b
    assert a.u_breakeven == pytest.approx(0.2839, abs=1e-3)


def test_smoothing_lowers_every_threshold_by_s_over_phi():
    from platoonwave import config
    e = config.ECON
    s_sm = ec.smoothing_savings(e.congested_share, e.annual_miles, e.smoothing_gal_per_mi,
                                e.fuel_cost_per_mi * e.fuel_economy_mpg)
    a = ec.thresholds_from_config()
    b = ec.thresholds_from_config(include_smoothing=True)
    assert b.r == pytest.approx(a.r - s_sm)
    assert b.u_pay == pytest.approx(max(0.0, a.u_pay - s_sm / a.phi))
    assert b.u_breakeven == pytest.approx(max(0.0, a.u_breakeven - s_sm / a.phi))
    assert b.u_operating == pytest.approx(max(0.0, a.u_operating - s_sm / a.phi))


def test_large_smoothing_saving_clips_thresholds_at_zero():
    from dataclasses import replace
    from platoonwave import config
    t = ec.thresholds_from_config(replace(config.ECON, congested_share=1.0), include_smoothing=True)
    assert t.u_operating == 0.0 and t.u_breakeven == 0.0



def test_smoothing_saving_scales_with_fuel_price():
    from dataclasses import replace
    from platoonwave import config
    base = ec.thresholds_from_config(include_smoothing=True)
    dear = ec.thresholds_from_config(replace(config.ECON, fuel_cost_per_mi=2 * config.ECON.fuel_cost_per_mi),
                                     include_smoothing=True)
    plain = ec.thresholds_from_config()
    s_base = plain.r - base.r
    assert ec.thresholds_from_config(replace(config.ECON, fuel_cost_per_mi=2 * config.ECON.fuel_cost_per_mi)).r - dear.r \
        == pytest.approx(2 * s_base)

# ---------------------------------------------------------------- driver incentive per coupled mile
def test_incentive_at_kappa_one_reproduces_the_netted_saving():
    """Phi(1) = delta*f*M - c*M equals the earlier reference_savings(delta_net(...)): $1,958.55."""
    from platoonwave import config
    e = config.ECON
    old = ec.reference_savings(ec.delta_net(e.savings_coupled, e.fuel_cost_per_mi, e.coupled_mile_cost),
                               e.fuel_cost_per_mi, e.annual_miles)
    new = ec.reference_savings_net(e.savings_coupled, e.fuel_cost_per_mi, e.annual_miles, e.coupled_mile_cost, 1.0)
    assert new == pytest.approx(old) == pytest.approx(1_958.55)
    assert ec.thresholds_from_config(kappa=1.0) == ec.thresholds_from_config()


def test_incentive_is_charged_per_physical_coupled_mile():
    """Net saving at physical uptime u: delta*f*M*u*kappa - c*M*u, whatever kappa is."""
    d, f, m, c, kappa, u = 0.0525, 0.482, 110_000, 0.0075, 0.865, 0.4
    phi = ec.reference_savings_net(d, f, m, c, kappa)
    assert phi == pytest.approx(2_783.55 - 825 / kappa)
    assert phi * (u * kappa) == pytest.approx(d * f * m * u * kappa - c * m * u)


def test_lower_kappa_raises_every_threshold():
    hi = ec.thresholds_from_config(kappa=1.0)
    lo = ec.thresholds_from_config(kappa=0.865)
    assert lo.phi < hi.phi
    assert lo.u_operating > hi.u_operating and lo.u_breakeven > hi.u_breakeven and lo.u_pay > hi.u_pay
    gross_hi = ec.thresholds_from_config(net_of_coupled_mile_cost=False, kappa=1.0)
    gross_lo = ec.thresholds_from_config(net_of_coupled_mile_cost=False, kappa=0.865)
    assert gross_hi == gross_lo                      # with no incentive, kappa does not enter Phi


def test_minimum_constant_speed_pays_back_exactly():
    """At (v/v_ref)^2 from the formula, a platoon coupled all year at that speed pays back in P_req."""
    d, f, m, c, k, p_req, r = 0.0525, 0.482, 110_000, 0.0075, 1_050, 1.5, 300
    ratio = ec.min_constant_speed_ratio_sq(k, p_req, d, f, m, r, c)
    net = d * f * m * ratio - c * m - r              # u = 1, kappa = ratio
    assert k / net == pytest.approx(p_req)
    assert ratio == pytest.approx((r + k / p_req + c * m) / (d * f * m))
