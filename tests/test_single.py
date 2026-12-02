"""Tests for scripts/s11c_single.py: each design switches off exactly what it should."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import s11c_single as sc  # noqa: E402

from platoonwave import config  # noqa: E402


def test_combined_is_the_base_case():
    d = sc.designs()["combined"]
    assert d["match"] == config.MATCH and d["econ"] == config.ECON
    assert d["gs_scale"] == 1.0 and d["public_scale"] == 1.0


def test_platooning_only_has_no_smoothing_and_human_lead_uptime():
    d = sc.designs()["platooning_only"]
    assert d["gs_scale"] == 0.0 and d["public_scale"] == 0.0
    assert d["match"].u_cong == sc.U_CONG_HUMAN_LEAD > config.MATCH.u_cong      # absorbing costs a little uptime
    assert d["econ"] == config.ECON                                              # same kit, same fees


def test_absorbing_only_has_no_drafting_and_no_platooning_fees():
    for name in ("absorbing_only", "absorbing_free"):
        d = sc.designs()[name]
        e = d["econ"]
        assert e.savings_coupled == 0.0 and e.coordination_cost_per_yr == 0.0 and e.coupled_mile_cost == 0.0
        assert e.hassle_cost_per_yr == config.ECON.hassle_cost_per_yr          # maintenance and training remain
        assert d["gs_scale"] == 1.0 and d["public_scale"] == 1.0
    assert sc.designs()["absorbing_only"]["econ"].equipment_cost == config.ECON.equipment_cost
    assert sc.designs()["absorbing_free"]["econ"].equipment_cost == sc.FREE <= 1.0


def test_designs_do_not_change_the_global_config():
    before = (config.MATCH, config.ECON)
    sc.designs()
    assert (config.MATCH, config.ECON) == before


def test_sweep_runs_from_free_to_the_kit_price():
    p = sc.sweep_prices(1_050.0, 8)
    assert len(p) == 8 and p[0] == sc.FREE and p[-1] == 1_050.0 and (p[1:] > p[:-1]).all()


def test_break_even_interpolates_and_flags_the_ends():
    prices, saving = [0, 100, 200], [10.0, 6.0, 2.0]
    assert sc.break_even(prices, saving, 8.0) == 50.0          # halfway between 10 and 6
    assert sc.break_even(prices, saving, 11.0) != sc.break_even(prices, saving, 11.0)   # NaN: free falls short
    assert sc.break_even(prices, saving, 1.0) == float("inf")   # still enough at the highest price