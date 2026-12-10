"""持续定投与旧目标仓位再平衡的区别、限制和日志原因。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dca_model.attribution import evaluate_decisions, explain_decisions
from dca_model.config import load_config, validate_config
from dca_model.portfolio import order, simulate


def settings(mode="continuous_dca"):
    c, _ = load_config(Path(__file__).resolve().parents[1] / "dca_config.json")
    c["execution"].update(base=100., execution_mode=mode, dca_tilt_band=.05)
    return c["execution"]


def test_actual_reported_hold_is_deadband_not_a_pork_price_signal():
    cash, equity, target = 120222.69833035392, 133364.01722064914, .5
    old = order(cash, equity, target, settings("target_weight"))
    new = order(cash, equity, target, settings())
    assert old["amount"] == 0
    assert old["reason"] == "within_deadband"
    assert old["deadband_threshold"] == pytest.approx(12679.33577755)
    assert new["amount"] == pytest.approx(48.1782045966356)
    assert new["reason"] == "dca_buy"
    assert new["deadband_threshold"] == 0


def test_neutral_reference_continues_base_instead_of_pausing():
    trade = order(100000., 100000., .5, settings())
    assert trade["amount"] == 100
    assert trade["alpha"] == 0
    assert trade["reason"] == "dca_buy"


def test_continuous_signal_is_monotonic_and_all_caps_remain():
    s = settings()
    trades = [order(10000., 10000., target, s) for target in (.1, .3, .5, .7, .8)]
    amounts = [t["amount"] for t in trades]
    assert amounts == sorted(amounts)
    for trade in trades:
        q, fee = trade["amount"], trade["fee"]
        assert -100 <= q <= 200
        assert 10000 - q - fee >= 0
        assert 10000 + q >= 0
        assert 10000 - q - fee + 10000 + q == pytest.approx(20000 - fee)


def test_no_allin_and_hard_max_weight_includes_fees():
    s = settings()
    trade = order(210., 790., .8, s)
    new_weight = (790 + trade["amount"]) / (1000 - trade["fee"])
    assert new_weight <= .8 + 1e-12
    assert trade["amount"] < 210
    at_limit = order(200., 800., .8, s)
    assert at_limit["amount"] == 0
    assert at_limit["reason"] == "max_weight_limit"


@pytest.mark.parametrize("cash,equity,target,reason", [
    (0., 0., .5, "no_assets"), (0., 1000., 1., "max_weight_limit"),
    (10000., 0., .5, "dca_buy"), (0., 10000., .1, "dca_sell"),
])
def test_execution_reasons_and_money_constraints(cash, equity, target, reason):
    trade = order(cash, equity, target, settings())
    assert trade["reason"] == reason
    assert cash - trade["amount"] - trade["fee"] >= -1e-10
    assert equity + trade["amount"] >= -1e-10


def test_large_account_does_not_swallow_small_daily_base():
    s = settings()
    s.update(initial_cash=100000., initial_equity=100000.)
    dates = pd.bdate_range("2025-01-01", periods=100)
    prices = pd.Series(100., index=dates)
    weights = pd.Series(.5, index=dates)
    new, _ = simulate(prices, weights, s, 0.)
    old, _ = simulate(prices, weights, {**s, "execution_mode": "target_weight"}, 0.)
    assert new.amount.iloc[1:].gt(0).all()
    assert old.amount.eq(0).all()
    assert new.injection.equals(old.injection)
    assert new.amount.max() <= 200


def test_missing_mode_reproduces_legacy_amount_and_reason():
    s = settings()
    s.pop("execution_mode")
    assert order(500., 500., .51, s)["amount"] == 0
    assert order(500., 500., .51, s)["reason"] == "within_deadband"


def test_legacy_log_gets_reasons_without_changing_past_amounts_or_future_results():
    s = settings("target_weight")
    s.update(initial_cash=100000., initial_equity=100000.)
    dates = pd.bdate_range("2025-01-01", periods=120)
    prices = pd.Series(100., index=dates)
    curve, _ = simulate(prices, pd.Series(.5, index=dates), s, 0.)
    log, _ = evaluate_decisions(prices, pd.Series(.5, index=dates), s, 0., curve=curve)
    legacy = log.drop(columns=["execution_reason", "current_weight", "requested_amount", "injection", "cash_before", "equity_before", "deadband_threshold"])
    explained = explain_decisions(legacy, curve, s)
    pd.testing.assert_frame_equal(explained[legacy.columns], legacy)
    assert explained.execution_reason.eq("within_deadband").all()
    assert explained.injection.eq(100).all()
    assert explained.account_before.notna().all()
    assert explained.loc[explained.status.eq("pending"), "actual_wealth"].isna().all()


@pytest.mark.parametrize("field,value", [("execution_mode", "force_buy"), ("dca_tilt_band", 0), ("dca_tilt_band", float("nan"))])
def test_invalid_mode_or_tilt_scale_rejected(field, value):
    c, _ = load_config(Path(__file__).resolve().parents[1] / "dca_config.json")
    c["execution"][field] = value
    with pytest.raises(ValueError):
        validate_config(c)