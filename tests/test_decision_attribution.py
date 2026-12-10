"""决策延迟收益与反事实账户重放，不使用单日股票涨跌代替决策价值。"""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from dca_model.attribution import evaluate_decisions
from dca_model.portfolio import execution_schedule, funding_schedule, order, simulate


def settings():
    return {"frequency": "monthly", "base": 1000., "initial_cash": 10000., "initial_equity": 0.,
            "max_trade_fraction": .1, "max_buy_base_multiple": 2., "max_sell_base_multiple": 1.,
            "max_cash_buy_fraction": .25, "max_holding_sell_fraction": .1, "deadband": 0., "fee_rate": .001}


@pytest.mark.parametrize("action", ["buy", "sell"])
def test_single_trade_matches_analytic_future_gain_including_fee(action):
    dates = pd.bdate_range("2020-01-01", "2022-01-01")
    prices = pd.Series(np.linspace(100, 140 if action == "buy" else 60, len(dates)), index=dates)
    cfg = settings()
    if action == "sell":
        cfg.update(initial_cash=0., initial_equity=10000.)
    weights = pd.Series([.8 if action == "buy" else 0.], index=dates[:1])
    curve, _ = simulate(prices, weights, cfg, 0.)
    log, summary = evaluate_decisions(prices, weights, cfg, 0., curve=curve)
    for row in log.itertuples():
        expected = row.amount * (prices.loc[row.evaluation_date] / prices.iloc[1] - 1) - row.fee
        assert row.incremental_wealth == pytest.approx(expected)
        assert row.incremental_wealth > 0
        assert row.signal_date < row.decision_date < row.evaluation_date
    assert summary["trade_count"] == 1


def test_flat_asset_penalizes_trade_cost_not_injection():
    dates = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.Series(100., index=dates)
    weights = pd.Series([.8], index=dates[:1])
    log, _ = evaluate_decisions(prices, weights, settings(), 0.)
    np.testing.assert_allclose(log["incremental_wealth"], -log.iloc[0]["fee"])
    assert log.iloc[0]["account_before"] == 11000


def test_buy_can_lose_tomorrow_but_gain_after_three_months():
    dates = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.Series(150., index=dates)
    prices.iloc[:3] = [100., 100., 90.]
    weights = pd.Series([.8], index=dates[:1])
    log, _ = evaluate_decisions(prices, weights, settings(), 0.)
    assert prices.iloc[2] < prices.iloc[1]
    assert log.loc[log["horizon_months"].eq(3), "incremental_wealth"].iloc[0] > 0


def test_pending_is_null_and_hold_is_not_a_winning_trade():
    dates = pd.bdate_range("2020-01-01", periods=30)
    prices = pd.Series(100., index=dates)
    weights = pd.Series(0., index=dates)
    log, summary = evaluate_decisions(prices, weights, settings(), 0.)
    pending = log.loc[log["status"].eq("pending")]
    assert not pending.empty
    assert pending["incremental_wealth"].isna().all()
    assert pending["evaluation_date"].isna().all()
    assert summary["hold_count"] > 0
    assert summary["trade_count"] == 0
    assert all(r["positive_rate"] is None and r["matured"] == 0 for r in summary["horizons"])


def test_calendar_month_uses_first_actual_observation_after_due_date():
    dates = pd.bdate_range("2020-01-30", "2021-03-05")
    prices = pd.Series(100., index=dates)
    log, _ = evaluate_decisions(prices, pd.Series([.8], index=dates[:1]), settings(), 0.)
    row = log.loc[log["horizon_months"].eq(1)].iloc[0]
    assert row["decision_date"] == "2020-01-31"
    assert row["due_date"] == "2020-02-29"
    assert row["evaluation_date"] == "2020-03-02"


@pytest.mark.parametrize("base_period", ["execution", "trading_day"])
@pytest.mark.parametrize("frequency", ["daily", "weekly", "monthly"])
def test_event_replay_matches_independent_daily_branch_with_cash_interest(base_period, frequency):
    dates = pd.bdate_range("2020-01-01", periods=600)
    prices = pd.Series(100 + np.sin(np.arange(len(dates)) / 20) * 25, index=dates)
    weights = pd.Series(np.where((np.arange(len(dates)) // 40) % 2, .8, .1), index=dates)
    cfg = settings()
    cfg.update(base_period=base_period, frequency=frequency)
    curve, _ = simulate(prices, weights, cfg, .05)
    log, _ = evaluate_decisions(prices, weights, cfg, .05, curve=curve)
    target = log.loc[log["action"].ne("HOLD") & log["horizon_months"].eq(6)].iloc[3]
    start = dates.get_loc(pd.Timestamp(target["decision_date"]))
    end = dates.get_loc(pd.Timestamp(target["evaluation_date"]))
    schedule = execution_schedule(prices, weights.index, cfg)
    funding = funding_schedule(prices, cfg, schedule)
    cash = curve.iloc[start]["cash"] + target["amount"] + target["fee"]
    shares = (curve.iloc[start]["equity"] - target["amount"]) / prices.iloc[start]
    for i in range(start + 1, end + 1):
        cash *= 1.05 ** ((dates[i] - dates[i - 1]).days / 365.25)
        if i in funding:
            cash += cfg["base"]
        if i in schedule:
            trade = order(cash, shares * prices.iloc[i], float(weights.loc[schedule[i]]), cfg)
            cash -= trade["amount"] + trade["fee"]
            shares += trade["amount"] / prices.iloc[i]
        assert cash >= -1e-8 and shares >= -1e-8
    assert target["counterfactual_wealth"] == pytest.approx(cash + shares * prices.iloc[end])
    assert target["actual_wealth"] == pytest.approx(curve.iloc[end]["wealth"])


def test_future_extension_cannot_change_already_matured_results_or_orders():
    dates = pd.bdate_range("2020-01-01", periods=800)
    prices = pd.Series(np.linspace(100., 200., len(dates)), index=dates)
    weights = pd.Series(.8, index=dates)
    short, _ = evaluate_decisions(prices.iloc[:400], weights.iloc[:400], settings(), 0.)
    long, _ = evaluate_decisions(prices, weights, settings(), 0.)
    matured = short.loc[short["status"].eq("matured")]
    matching = long.merge(matured[["decision_date", "horizon_months"]], on=["decision_date", "horizon_months"])
    np.testing.assert_allclose(matured["incremental_wealth"], matching["incremental_wealth"], atol=1e-8)


def test_diagnostics_do_not_mutate_settings_signals_or_main_account():
    dates = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.Series(100., index=dates)
    weights = pd.Series(.8, index=dates)
    cfg = settings()
    frozen = deepcopy(cfg)
    curve, _ = simulate(prices, weights, cfg, 0.)
    original = curve.copy(deep=True)
    evaluate_decisions(prices, weights, cfg, 0., curve=curve)
    pd.testing.assert_frame_equal(curve, original)
    assert cfg == frozen


def test_undo_first_buy_handles_roundoff_but_not_real_negative_equity():
    dates = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.Series(10.899889988998899, index=dates)
    weights = pd.Series(.8, index=dates)
    cfg = settings()
    cfg["initial_cash"] = 0.
    curve, _ = simulate(prices, weights, cfg, 0.)
    assert curve.iloc[1]["equity"] - curve.iloc[1]["amount"] < 0
    log, _ = evaluate_decisions(prices, weights, cfg, 0., curve=curve)
    assert np.isfinite(log.loc[log.status.eq("matured"), "incremental_wealth"]).all()
    curve.loc[dates[1], "equity"] -= 1.
    with pytest.raises(ValueError, match="实质负资金"):
        evaluate_decisions(prices, weights, cfg, 0., curve=curve)


@pytest.mark.parametrize("horizons", [(), (0,), (1, 1), (True,), (1.5,)])
def test_invalid_horizons_rejected(horizons):
    dates = pd.bdate_range("2020-01-01", periods=3)
    with pytest.raises(ValueError, match="期限"):
        evaluate_decisions(pd.Series(100., index=dates), pd.Series(.8, index=dates), settings(), 0., horizons=horizons)