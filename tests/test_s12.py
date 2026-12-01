"""Tests for scripts/s12_corridor.py: the learning-curve arithmetic and the quantile helper."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_path = Path(__file__).resolve().parents[1] / "scripts" / "s12_corridor.py"
_spec = importlib.util.spec_from_file_location("s12_corridor", _path)
assert _spec is not None and _spec.loader is not None
s12 = importlib.util.module_from_spec(_spec)
sys.modules["s12_corridor"] = s12
_spec.loader.exec_module(s12)


def test_learning_matches_the_progress_ratio():
    """One doubling at 84.3% takes the kit from K to 0.843 K; the flat base case needs about 0.68."""
    out = s12.learning(pd.Series([1000.0, 1050.0]), pd.Series([843.0, 934.8]))
    assert out["doublings"].iloc[0] == pytest.approx(1.0)
    assert out["fall"].iloc[0] == pytest.approx(0.157)
    assert out["multiple"].iloc[0] == pytest.approx(2.0)
    assert out["doublings"].iloc[1] == pytest.approx(np.log(934.8 / 1050) / np.log(0.843))


def test_learning_needs_nothing_when_the_kit_is_already_cheap_enough():
    out = s12.learning(pd.Series([900.0]), pd.Series([1000.0]))
    assert out["fall"].iloc[0] == 0.0 and out["doublings"].iloc[0] == 0.0 and out["multiple"].iloc[0] == 1.0


def test_learning_flags_a_threshold_no_price_reaches():
    out = s12.learning(pd.Series([1050.0]), pd.Series([0.0]))
    assert np.isnan(out["fall"].iloc[0]) and np.isnan(out["doublings"].iloc[0])


def test_quantiles_ignore_missing_draws():
    assert s12.q(pd.Series([np.nan, 1.0, 2.0, 3.0]))[1] == 2.0
    assert all(np.isnan(v) for v in s12.q(pd.Series([np.nan])))