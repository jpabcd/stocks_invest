"""1 元/交易日 固定标准、本金/买卖分离与超额指标校验。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dca_model.config import DAILY_BASE, load_config, validate_config
from dca_model.portfolio import execution_schedule, simulate
from dca_model.training import compare_metrics


def config():
    return load_config(Path(__file__).resolve().parents[1] / "dca_config.json")[0]


def test_standard_daily_base_is_fixed_one_yuan_and_config_has_no_base_knobs():
    c = config()
    assert DAILY_BASE == 1.0
    for forbidden in ("base", "base_period", "frequency", "execution_mode", "initial_cash", "initial_equity"):
        assert forbidden not in c["execution"]


@pytest.mark.parametrize("legacy_key,value", [
    ("base", 1000.0),
    ("base_period", "trading_day"),
    ("frequency", "monthly"),
    ("execution_mode", "target_weight"),
    ("initial_cash", 100.0),
])
def test_custom_base_or_legacy_frequency_is_strictly_rejected(legacy_key, value):
    c = config()
    c["execution"][legacy_key] = value
    with pytest.raises(ValueError, match="1 元/交易日"):
        validate_config(c)


def test_one_yuan_daily_funding_and_ledger_identities():
    s = config()["execution"]
    s["fee_rate"] = 0.0
    dates = pd.bdate_range("2025-01-01", periods=65)
    prices = pd.Series(100.0, index=dates)
    signals = pd.Series(0.8, index=dates)
    curve, stats = simulate(prices, signals, s)
    assert stats["daily_base"] == 1.0
    assert curve.injection.iloc[0] == 0.0
    assert curve.injection.iloc[1:].eq(1.0).all()
    assert stats["funding_days"] == 64
    assert stats["contributions"] == 64.0
    assert stats["execution_days"] == len(execution_schedule(prices, signals.index))
    np.testing.assert_allclose(curve.contributions, np.arange(65, dtype=float))
    np.testing.assert_allclose(curve.wealth, curve.cash + curve.equity)
    np.testing.assert_allclose(curve.profit, 0.0, atol=1e-10)
    np.testing.assert_allclose(curve.cumulative_buy, curve.amount.clip(lower=0).cumsum())
    np.testing.assert_allclose(curve.cumulative_sell, -curve.amount.clip(upper=0).cumsum())
    assert curve.cash.ge(-1e-10).all() and curve.equity.ge(-1e-10).all()


def test_no_signal_preserves_daily_one_yuan_savings_without_fake_trade():
    s = config()["execution"]
    dates = pd.bdate_range("2025-01-01", periods=30)
    prices = pd.Series(100.0, index=dates)
    weights = pd.Series([0.8], index=dates[10:11])
    curve, stats = simulate(prices, weights, s)
    assert stats["contributions"] == 29.0
    assert curve.amount.iloc[:11].eq(0).all()
    assert curve.amount.iloc[11] > 0
    assert curve.injection.iloc[1:].eq(1.0).all()


def test_cash_interest_and_fixed_dca_share_identical_one_yuan_flows():
    s = config()["execution"]
    s.update(fee_rate=0.0, cash_annual_rate=0.05)
    dates = pd.bdate_range("2024-01-01", periods=400)
    prices = pd.Series(100.0, index=dates)
    # 无任何交易信号时全部 1 元/天 入金留存现金，精确检验 5% 现金年化与快慢路径一致性。
    empty_signals = pd.Series(dtype=float)
    curve, stats = simulate(prices, empty_signals, s)
    fast, quick = simulate(prices, empty_signals, s, record=False)
    fixed, benchmark = simulate(prices, pd.Series(0.5, index=dates), s, fixed=True)
    assert len(fast) == 2
    assert stats["xirr"] == pytest.approx(0.05)
    assert stats["annualized_twr"] == pytest.approx(0.05)
    for key in ("final_wealth", "contributions", "xirr", "fees", "annualized_twr", "max_drawdown"):
        assert quick[key] == pytest.approx(stats[key])
    pd.testing.assert_series_equal(curve.injection, fixed.injection)
    assert benchmark["contributions"] == stats["contributions"] == 399.0
    assert fixed.cash.ge(-1e-10).all()


def test_cumulative_profit_and_comparison_metrics():
    s = config()["execution"]
    dates = pd.bdate_range("2025-01-01", periods=40)
    prices = pd.Series(np.linspace(100.0, 120.0, len(dates)), index=dates)
    signals = pd.Series(0.8, index=dates)
    p_curve, p_stats = simulate(prices, signals, s)
    f_curve, f_stats = simulate(prices, signals, s, fixed=True)
    comp = compare_metrics(p_stats, f_stats)
    assert comp["daily_base"] == 1.0
    assert comp["contributions"] == 39.0
    assert comp["excess_profit"] == pytest.approx(p_stats["profit"] - f_stats["profit"])
    assert comp["excess_wealth"] == pytest.approx(p_stats["final_wealth"] - f_stats["final_wealth"])
    assert comp["excess_total_return"] == pytest.approx(p_stats["total_return"] - f_stats["total_return"])
    np.testing.assert_allclose(p_curve.profit, p_curve.wealth - p_curve.contributions)
    np.testing.assert_allclose(f_curve.profit, f_curve.wealth - f_curve.contributions)