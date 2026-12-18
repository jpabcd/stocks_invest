"""1 元/交易日 持续定投调节逻辑、风控上限与原因码测试。"""

from pathlib import Path

import pandas as pd
import pytest

from dca_model.config import DAILY_BASE, load_config, validate_config
from dca_model.portfolio import order, simulate


def settings():
    c, _ = load_config(Path(__file__).resolve().parents[1] / "dca_config.json")
    return c["execution"]


def test_neutral_reference_continues_one_yuan_daily_dca():
    trade = order(1000.0, 1000.0, 0.5, settings())
    assert trade["daily_base"] == DAILY_BASE == 1.0
    assert trade["amount"] == pytest.approx(1.0)
    assert trade["multiple"] == pytest.approx(1.0)
    assert trade["action"] == "BUY"
    assert trade["reason"] == "dca_buy"


def test_continuous_tilt_is_monotonic_and_respects_one_yuan_caps():
    s = settings()
    trades = [order(100.0, 100.0, ref, s) for ref in (0.1, 0.45, 0.5, 0.55, 0.8)]
    amounts = [t["amount"] for t in trades]
    assert amounts == sorted(amounts)
    assert trades[1]["amount"] == pytest.approx(0.0)
    assert trades[1]["action"] == "HOLD"
    assert trades[2]["amount"] == pytest.approx(1.0)
    assert trades[3]["amount"] == pytest.approx(2.0)
    for trade in trades:
        q, fee = trade["amount"], trade["fee"]
        assert -1.0 <= q <= 2.0
        assert 100.0 - q - fee >= 0
        assert 100.0 + q >= 0
        assert (100.0 - q - fee) + (100.0 + q) == pytest.approx(200.0 - fee)


def test_no_allin_and_hard_max_weight_includes_fees():
    s = settings()
    trade = order(2.1, 7.9, 0.8, s)
    new_weight = (7.9 + trade["amount"]) / (10.0 - trade["fee"])
    assert new_weight <= 0.8 + 1e-12
    assert trade["amount"] < 2.1
    at_limit = order(2.0, 8.0, 0.8, s)
    assert at_limit["amount"] == 0.0
    assert at_limit["reason"] == "max_weight_limit"


@pytest.mark.parametrize("cash,equity,target,reason", [
    (0.0, 0.0, 0.5, "no_assets"),
    (2.0, 8.0, 0.8, "max_weight_limit"),
    (100.0, 0.0, 0.5, "dca_buy"),
    (0.0, 100.0, 0.1, "dca_sell"),
    (50.0, 55.0, 0.4738095238095238, "dca_balance"),
])
def test_execution_reasons_and_money_constraints(cash, equity, target, reason):
    trade = order(cash, equity, target, settings())
    assert trade["reason"] == reason
    assert cash - trade["amount"] - trade["fee"] >= -1e-12
    assert equity + trade["amount"] >= -1e-12


def test_long_simulation_keeps_investing_as_account_grows():
    s = settings()
    dates = pd.bdate_range("2020-01-01", periods=600)
    prices = pd.Series(100.0, index=dates)
    weights = pd.Series(0.5, index=dates)
    curve, stats = simulate(prices, weights, s)
    assert stats["contributions"] == 599.0
    assert curve.amount.iloc[-1] > 0
    assert curve.amount.max() <= 2.0


@pytest.mark.parametrize("field,value", [
    ("tilt_band", 0.0),
    ("tilt_band", 1.5),
    ("tilt_band", float("nan")),
    ("max_buy_multiple", 0.0),
    ("max_sell_multiple", 6.0),
])
def test_invalid_tilt_or_multiple_rejected(field, value):
    c, _ = load_config(Path(__file__).resolve().parents[1] / "dca_config.json")
    c["execution"][field] = value
    with pytest.raises(ValueError):
        validate_config(c)