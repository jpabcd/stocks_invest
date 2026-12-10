"""每日base、本金/买卖分离及周月执行的资金守恒。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dca_model.config import load_config, validate_config
from dca_model.portfolio import execution_schedule, simulate


def config():
    return load_config(Path(__file__).resolve().parents[1] / "dca_config.json")[0]


def test_default_is_daily_base_and_daily_execution():
    c = config()
    assert c["execution"]["frequency"] == "daily"
    assert c["execution"]["base_period"] == "trading_day"


@pytest.mark.parametrize("frequency", ["daily", "weekly", "monthly"])
def test_daily_funding_independent_of_trade_frequency(frequency):
    s = config()["execution"]
    s.update(frequency=frequency, base=100., fee_rate=0.)
    dates = pd.bdate_range("2025-01-01", periods=65)
    prices = pd.Series(100., index=dates)
    signals = pd.Series(.8, index=dates)
    curve, stats = simulate(prices, signals, s, 0.)
    assert curve.injection.iloc[0] == 0
    assert curve.injection.iloc[1:].eq(100).all()
    assert stats["contributions"] == 6400
    assert stats["funding_days"] == 64
    assert stats["execution_periods"] == len(execution_schedule(prices, signals.index, s))
    np.testing.assert_allclose(curve.contributions, np.arange(65) * 100)
    np.testing.assert_allclose(curve.profit, 0, atol=1e-8)
    np.testing.assert_allclose(curve.cumulative_buy, curve.amount.clip(lower=0).cumsum())
    np.testing.assert_allclose(curve.cumulative_sell, -curve.amount.clip(upper=0).cumsum())
    assert curve.cash.ge(-1e-8).all() and curve.equity.ge(-1e-8).all()


def test_old_missing_base_period_keeps_per_execution_funding():
    s = config()["execution"]
    s.pop("base_period")
    s.update(frequency="monthly", base=100.)
    dates = pd.bdate_range("2025-01-01", periods=65)
    prices = pd.Series(100., index=dates)
    weights = pd.Series(.8, index=dates)
    curve, stats = simulate(prices, weights, s, 0.)
    assert stats["contributions"] == stats["execution_periods"] * 100
    assert curve.injection.eq(0).sum() > 50


def test_no_signal_does_not_cancel_daily_savings_or_create_a_trade():
    s = config()["execution"]
    dates = pd.bdate_range("2025-01-01", periods=30)
    prices = pd.Series(100., index=dates)
    weights = pd.Series([.8], index=dates[10:11])
    curve, stats = simulate(prices, weights, s, 0.)
    assert stats["contributions"] == s["base"] * 29
    assert curve.amount.iloc[:11].eq(0).all()
    assert curve.amount.iloc[11] > 0
    assert curve.injection.iloc[1:].eq(s["base"]).all()


@pytest.mark.parametrize("frequency", ["daily", "weekly", "monthly"])
def test_daily_funding_cash_interest_full_fast_and_fixed_have_same_flows(frequency):
    s = config()["execution"]
    s.update(frequency=frequency, initial_cash=2000., fee_rate=0., execution_mode="target_weight")
    dates = pd.bdate_range("2024-01-01", periods=400)
    prices = pd.Series(100., index=dates)
    weights = pd.Series(0., index=dates)
    curve, stats = simulate(prices, weights, s, .05)
    fast, quick = simulate(prices, weights, s, .05, record=False)
    fixed, benchmark = simulate(prices, weights, s, .05, fixed=True)
    assert len(fast) == 2
    assert stats["xirr"] == pytest.approx(.05)
    for key in ("final_wealth", "contributions", "xirr", "fees", "annualized_twr"):
        assert quick[key] == pytest.approx(stats[key])
    pd.testing.assert_series_equal(curve.injection, fixed.injection)
    assert benchmark["contributions"] == stats["contributions"]
    assert fixed.cash.ge(-1e-8).all()


def test_cumulative_profit_excludes_new_principal_and_includes_costs():
    s = config()["execution"]
    dates = pd.bdate_range("2025-01-01", periods=30)
    prices = pd.Series(100., index=dates)
    curve, stats = simulate(prices, pd.Series(.8, index=dates), s, 0.)
    np.testing.assert_allclose(curve.profit, -curve.fee.cumsum(), atol=1e-8)
    assert stats["profit"] == pytest.approx(curve.profit.iloc[-1])
    assert curve.contributions.iloc[-1] > 0
    assert curve.profit.iloc[-1] < 0


def test_base_period_validation_and_legacy_load(tmp_path):
    c = config()
    c["execution"]["base_period"] = "calendar_month"
    with pytest.raises(ValueError, match="base_period"):
        validate_config(c)
    del c["execution"]["base_period"]
    c["execution"]["frequency"] = "monthly"
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    legacy, _ = load_config(path)
    assert "base_period" not in legacy["execution"]