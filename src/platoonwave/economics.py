"""Payback and break-even economics for truck platooning (paper Sec. 5, Q1).

Everything here is a pure function of explicit numbers, so it can be tested
against hand calculations and reused by the payback script, the adoption model
and the sensitivity runs. Each function names the paper equation it implements.

Notation (paper -> argument name)
---------------------------------
u_eff          effective uptime, u * kappa                 u_eff
Phi            reference saving, delta_ref * f_ref * M     phi          ($/yr)
R              annual recurring costs                      r            ($/yr)
K              upfront equipment cost                      k            ($)
P_req          required simple payback                     p_req        (yr)
i, n           discount rate, equipment life               i, n
kappa          coupled-mileage-weighted speed factor       kappa
c              driver incentive per coupled mile           coupled_mile_cost ($/coupled mi)

Conventions
-----------
* "Uptime" arguments are effective uptime unless a name says physical.
  At kappa = 1 the two coincide.
* Thresholds can exceed 1. That means the criterion cannot be met even at
  100% effective uptime. Callers decide what to do with it (see ``feasible``).
* ``math.inf`` is returned, not an exception, for "never pays".
"""

from __future__ import annotations

import math
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Building blocks (Eqs. fuel-savings, recurring-costs, net-savings)
# ---------------------------------------------------------------------------
def delta_net(delta_ref: float, f_ref: float, coupled_mile_cost: float = 0.0) -> float:
    """Saving fraction after a per-coupled-mile cost, delta_ref - c/f_ref.

    A cost paid per coupled mile (for example a driver incentive) scales with
    uptime, so it cannot sit in R. It is netted from the saving instead.
    This is exact only at kappa = 1; use reference_savings_net for the general case.
    """
    if f_ref <= 0:
        raise ValueError("f_ref must be positive")
    return delta_ref - coupled_mile_cost / f_ref


def reference_savings(delta_ref: float, f_ref: float, annual_miles: float) -> float:
    """Phi = delta_ref * f_ref * M, in $/yr (Eq. reference-savings)."""
    if f_ref < 0 or annual_miles < 0:
        raise ValueError("f_ref and annual_miles must be nonnegative")
    return delta_ref * f_ref * annual_miles


def reference_savings_net(delta_ref: float, f_ref: float, annual_miles: float,
                          coupled_mile_cost: float = 0.0, kappa: float = 1.0) -> float:
    """Phi(kappa) = delta_ref*f_ref*M - c*M/kappa, in $/yr (Eq. fuel-savings with the incentive).

    The fuel saving scales with effective uptime u_eff = u*kappa, but a driver incentive is paid
    per physical coupled mile, u*M. Written per unit of effective uptime, the incentive is
    c*M*u = (c*M/kappa)*u_eff, so it lowers Phi by c*M/kappa. At kappa = 1 this equals
    reference_savings(delta_net(...)); at kappa < 1 the incentive weighs more, because each
    coupled mile earns less than a mile at v_ref but costs the same.
    """
    _check_positive(kappa=kappa)
    return reference_savings(delta_ref, f_ref, annual_miles) - coupled_mile_cost * annual_miles / kappa


def min_constant_speed_ratio_sq(k: float, p_req: float, delta_ref: float, f_ref: float,
                                annual_miles: float, r: float, coupled_mile_cost: float = 0.0) -> float:
    """Smallest (v/v_ref)^2 at which a platoon coupled all year at constant speed v pays back
    within P_req: (R + K/P_req + c*M) / (delta_ref*f_ref*M) (Appendix B, with the incentive).
    At constant speed kappa = (v/v_ref)^2 and u = 1, so N = delta*f*M*kappa - c*M - R.
    """
    _check_positive(p_req=p_req)
    return _ratio(r + k / p_req + coupled_mile_cost * annual_miles,
                  reference_savings(delta_ref, f_ref, annual_miles))


def recurring_cost(annual_miles: float, c_op: float = 0.0, c_coord: float = 0.0,
                   c_lead: float = 0.0, h: float = 0.0) -> float:
    """R = c_op*M + c_coord + c_lead + H, in $/yr (Eq. recurring-costs).

    A negative term is allowed. It stands for a saving that does not depend on
    uptime, such as the repair and insurance savings in NACFE's scenario 1.
    """
    return c_op * annual_miles + c_coord + c_lead + h


def annual_savings(u_eff: float, phi: float) -> float:
    """S = Phi * u_eff (Eq. fuel-savings)."""
    return phi * u_eff


def smoothing_savings(share: float, annual_miles: float, gal_per_mi: float, price_per_gal: float) -> float:
    """S_sm = s * M * g_s * p: annual fuel saving from driving smoothly on congested miles, in $/yr.

    It does not depend on uptime, so it enters every threshold as a negative recurring cost:
    N = Phi * u_eff + S_sm - R = Phi * u_eff - (R - S_sm).
    """
    if not 0 <= share <= 1 or annual_miles < 0 or gal_per_mi < 0 or price_per_gal < 0:
        raise ValueError("need 0 <= share <= 1 and non-negative miles, gal_per_mi, price")
    return share * annual_miles * gal_per_mi * price_per_gal


def net_savings(u_eff: float, phi: float, r: float) -> float:
    """N = Phi * u_eff - R (Eq. net-savings)."""
    return phi * u_eff - r


# ---------------------------------------------------------------------------
# Simple payback (Eq. payback)
# ---------------------------------------------------------------------------
def payback_years(u_eff: float, k: float, phi: float, r: float) -> float:
    """Simple payback K / (Phi*u_eff - R); infinite if savings do not exceed R."""
    n_s = net_savings(u_eff, phi, r)
    return k / n_s if n_s > 0 else math.inf


def u_eff_operating_breakeven(phi: float, r: float) -> float:
    """u*_op = R / Phi: the uptime at which savings just cover recurring costs."""
    return _ratio(r, phi)


def u_eff_pay(k: float, p_req: float, phi: float, r: float) -> float:
    """u*_pay = (R + K/P_req) / Phi (Eq. payback-threshold)."""
    _check_positive(p_req=p_req)
    return _ratio(r + k / p_req, phi)


def max_equipment_price(u_eff: float, p_req: float, phi: float, r: float) -> float:
    """Largest K a fleet accepts at this uptime: P_req * (Phi*u_eff - R), at least 0."""
    _check_positive(p_req=p_req)
    return max(0.0, p_req * net_savings(u_eff, phi, r))


# ---------------------------------------------------------------------------
# Annualized capital cost and break-even (Eqs. crf, annualization, economic-threshold)
# ---------------------------------------------------------------------------
def crf(i: float, n: float) -> float:
    """Capital recovery factor i(1+i)^n / ((1+i)^n - 1), and 1/n at i = 0.

    Written with log1p/expm1 so it stays accurate for tiny i, where the plain
    formula divides two nearly equal numbers.
    """
    if i < 0:
        raise ValueError("discount rate must be nonnegative")
    _check_positive(n=n)
    if i == 0:
        return 1.0 / n
    x = n * math.log1p(i)
    return i * math.exp(x) / math.expm1(x)


def annualized_capital_cost(k: float, i: float, n: float) -> float:
    """K_ann = K * CRF(i, n): the level yearly payment worth K today over n years."""
    return k * crf(i, n)


def u_eff_breakeven(k: float, i: float, n: float, phi: float, r: float) -> float:
    """u* = (R + K*CRF) / Phi (Eq. economic-threshold)."""
    return _ratio(r + annualized_capital_cost(k, i, n), phi)


def npv(u_eff: float, k: float, phi: float, r: float, i: float, n: float) -> float:
    """NPV = -K + (Phi*u_eff - R) / CRF (Eq. platoon-npv)."""
    return -k + net_savings(u_eff, phi, r) / crf(i, n)


# ---------------------------------------------------------------------------
# Comparing the two criteria (Eq. payback-condition, payback-band, combined)
# ---------------------------------------------------------------------------
def p_crit(i: float, n: float) -> float:
    """Critical payback 1/CRF: the simple payback of an investment at break-even."""
    return 1.0 / crf(i, n)


def payback_is_stricter(p_req: float, i: float, n: float) -> bool:
    """True when u*_pay > u*, which holds exactly when P_req < P_crit."""
    return p_req < p_crit(i, n)


def u_eff_required(k: float, p_req: float, i: float, n: float, phi: float, r: float) -> float:
    """max(u*, u*_pay) = (R + K*max(CRF, 1/P_req)) / Phi (Eq. combined-expanded)."""
    _check_positive(p_req=p_req)
    return _ratio(r + k * max(crf(i, n), 1.0 / p_req), phi)


def payback_band(k: float, p_req: float, i: float, n: float, phi: float, r: float) -> tuple[float, float]:
    """(u*, u*_pay): effective uptimes where NPV >= 0 but payback fails lie between them.

    Returns the interval in order (low, high). It is empty when the payback
    rule is not the stricter one, in which case low > high.
    """
    return u_eff_breakeven(k, i, n, phi, r), u_eff_pay(k, p_req, phi, r)


# ---------------------------------------------------------------------------
# Physical uptime and feasibility (Eqs. physical-payback-threshold, feasibility)
# ---------------------------------------------------------------------------
def physical_uptime_needed(u_eff_star: float, kappa: float) -> float:
    """u*(kappa) = u_eff* / kappa; infinite if kappa <= 0."""
    return u_eff_star / kappa if kappa > 0 else math.inf


def feasible(u_eff_star: float, kappa: float) -> bool:
    """True if some physical uptime <= 1 can reach the threshold at this kappa."""
    return physical_uptime_needed(u_eff_star, kappa) <= 1.0


# ---------------------------------------------------------------------------
# Convenience: all thresholds at once
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Thresholds:
    phi: float                 # $/yr at full reference-speed uptime
    r: float                   # $/yr
    k_ann: float               # $/yr
    p_crit: float              # yr
    u_operating: float         # u*_op
    u_breakeven: float         # u*
    u_pay: float               # u*_pay
    u_required: float          # max(u*, u*_pay)
    payback_stricter: bool
    feasible_at_kappa_1: bool  # can the requirement be met at 100% uptime?


def thresholds(k: float, p_req: float, i: float, n: float, phi: float, r: float) -> Thresholds:
    """Every threshold for one parameter set (effective uptime, kappa = 1 for feasibility)."""
    req = u_eff_required(k, p_req, i, n, phi, r)
    return Thresholds(
        phi=phi,
        r=r,
        k_ann=annualized_capital_cost(k, i, n),
        p_crit=p_crit(i, n),
        u_operating=u_eff_operating_breakeven(phi, r),
        u_breakeven=u_eff_breakeven(k, i, n, phi, r),
        u_pay=u_eff_pay(k, p_req, phi, r),
        u_required=req,
        payback_stricter=payback_is_stricter(p_req, i, n),
        feasible_at_kappa_1=feasible(req, 1.0),
    )


def thresholds_from_config(econ=None, *, net_of_coupled_mile_cost: bool = True,
                           include_smoothing: bool = False, kappa: float = 1.0) -> Thresholds:
    """Thresholds for a config.Economics instance (defaults to config.ECON).

    ``net_of_coupled_mile_cost`` charges the driver incentive per physical coupled
    mile, so Phi = Phi(kappa) (reference_savings_net). ``kappa`` is the speed factor of
    the coupled miles; at the default 1 this reproduces the earlier netting of delta_ref.
    ``include_smoothing`` adds the absorber's fuel saving on congested miles (Block F).
    It is subtracted from R, so Thresholds.r is then the net recurring cost R - S_sm.
    """
    from platoonwave import config  # imported here so this module stays dependency-free

    e = econ if econ is not None else config.ECON
    c = e.coupled_mile_cost if net_of_coupled_mile_cost else 0.0
    phi = reference_savings_net(e.savings_coupled, e.fuel_cost_per_mi, e.annual_miles, c, kappa)
    r = recurring_cost(e.annual_miles, e.operating_cost_per_mi, e.coordination_cost_per_yr,
                       e.lead_penalty_per_yr, e.hassle_cost_per_yr)
    if include_smoothing:
        price = e.fuel_cost_per_mi * e.fuel_economy_mpg      # $/gal consistent with f_ref
        r -= smoothing_savings(e.congested_share, e.annual_miles, e.smoothing_gal_per_mi, price)
    return thresholds(e.equipment_cost, e.payback_required_yr, e.discount_rate,
                      e.equipment_life_yr, phi, r)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _check_positive(**named: float) -> None:
    for name, value in named.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive")


def _ratio(numerator: float, phi: float) -> float:
    """numerator / Phi, clipped at 0, with inf when Phi <= 0 (no uptime can pay)."""
    if phi <= 0:
        return math.inf
    return max(0.0, numerator / phi)