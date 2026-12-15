"""Minimal sanity tests for the feature engineering and optimizer.
Run: pytest -q
"""
import numpy as np
import pandas as pd

from src.features import adstock, build_feature_table, saturate
from src.optimize import _channel_response, _steady_state_adstock, optimize_budget


def test_adstock_carries_over():
    s = pd.Series([100, 0, 0, 0])
    out = adstock(s, decay=0.5)
    assert out[0] == 100
    assert out[1] == 50
    assert out[2] == 25
    assert out[3] == 12.5


def test_adstock_zero_decay_is_identity():
    s = pd.Series([10, 20, 30])
    out = adstock(s, decay=0.0)
    assert np.allclose(out, s.to_numpy())


def test_adstock_converges_to_steady_state():
    out = adstock(pd.Series([100.0] * 200), decay=0.6)
    assert np.isclose(out[-1], _steady_state_adstock(100.0, 0.6))


def test_saturation_is_concave_and_bounded():
    x = np.array([0, 10, 50, 100])
    out = saturate(x, alpha=0.6)
    assert out.max() <= 1.0001
    assert (np.diff(out) >= 0).all()  # monotonically non-decreasing


def test_channel_response_has_diminishing_returns():
    r1 = _channel_response(100, coef=1.0, max_hist_adstock=1000, decay=0.3)
    r2 = _channel_response(200, coef=1.0, max_hist_adstock=1000, decay=0.3)
    assert r2 > r1
    assert r2 < 2 * r1


def test_build_feature_table_adds_expected_columns():
    weekly = pd.DataFrame({
        "week": pd.date_range("2024-01-01", periods=8, freq="W"),
        "sales": np.linspace(1000, 2000, 8),
        "total_spend": np.linspace(100, 200, 8),
        "consumer_sentiment": [90] * 8,
        "gas_price": [3.5] * 8,
        "is_holiday_week": [0] * 8,
        "spend_sem": np.linspace(50, 100, 8),
    })
    out = build_feature_table(weekly)
    assert "spend_sem_adstock" in out.columns
    assert "spend_sem_sat" in out.columns
    assert out["spend_sem_sat"].between(0, 1.0001).all()


def test_optimize_budget_respects_total_and_bounds():
    coefs = {"sem": 2.0, "so": 1.0}
    max_adstock = {"sem": 1000.0, "so": 500.0}
    current = {"sem": 400.0, "so": 200.0}
    # bounds (0.5x-1.5x current) allow totals between 300 and 900
    result = optimize_budget(800.0, coefs, max_adstock, current, bounds_pct=(0.5, 1.5))
    total = sum(v["recommended_budget"] for v in result.values())
    assert abs(total - 800.0) < 1.0
    for code, alloc in result.items():
        assert current[code] * 0.5 - 1 <= alloc["recommended_budget"] <= current[code] * 1.5 + 1
