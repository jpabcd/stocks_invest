"""1 元/交易日 标准下决策延迟收益与反事实分支重放测试。"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dca_model.attribution import evaluate_decisions
from dca_model.config import DAILY_BASE, load_config
from dca_model.portfolio import execution_schedule, order, simulate


def settings():
    c, _ = load_config(Path(__file__).resolve().parents[1] / "dca_config.json")
    return c["execution"]


def test_single_buy_trade_matches_analytic_future_gain_including_fee():
    dates = pd.bdate_range("2020-01-01", "2022-01-01")
    prices = pd.Series(np.linspace(100.0, 140.0, len(dates)), index=dates)
    cfg = settings()
    weights = pd.Series([0.8], index=dates[:1])
    curve, _ = simulate(prices, weights, cfg)
    log, summary = evaluate_decisions(prices, weights, cfg, curve=curve)
    for row in log.itertuples():
        expected = row.amount * (prices.loc[row.evaluation_date] / prices.iloc[1] - 1) - row.fee
        assert row.incremental_wealth == pytest.approx(expected)
        assert row.incremental_wealth > 0
        assert row.signal_date < row.decision_date < row.evaluation_date
    assert summary["daily_base"] == DAILY_BASE == 1.0
    assert summary["trade_count"] == 1


def test_flat_asset_penalizes_trade_cost_not_one_yuan_injection():
    dates = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.Series(100.0, index=dates)
    weights = pd.Series([0.8], index=dates[:1])
    log, _ = evaluate_decisions(prices, weights, settings())
    np.testing.assert_allclose(log["incremental_wealth"], -log.iloc[0]["fee"])
    assert log.iloc[0]["account_before"] == pytest.approx(1.0)


def test_buy_can_lose_tomorrow_but_gain_after_three_months():
    dates = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.Series(150.0, index=dates)
    prices.iloc[:3] = [100.0, 100.0, 90.0]
    weights = pd.Series([0.8], index=dates[:1])
    log, _ = evaluate_decisions(prices, weights, settings())
    assert prices.iloc[2] < prices.iloc[1]
    assert log.loc[log["horizon_months"].eq(3), "incremental_wealth"].iloc[0] > 0


def test_pending_is_null_and_hold_is_not_a_winning_trade():
    dates = pd.bdate_range("2020-01-01", periods=15)
    # 第2个入金日价格上涨使实际仓位升至约 81%（介于 max_weight=80% 与 85% 之间），
    # 此时 requested > 0 但触及 max_weight 硬上限，触发 HOLD，且不能计入胜率分子分母。
    prices = pd.Series(8000.0, index=dates)
    prices.iloc[:2] = 100.0
    cfg = settings()
    weights = pd.Series(0.8, index=dates)
    log, summary = evaluate_decisions(prices, weights, cfg)
    pending = log.loc[log["status"].eq("pending")]
    assert not pending.empty
    assert pending["incremental_wealth"].isna().all()
    assert pending["evaluation_date"].isna().all()
    assert summary["hold_count"] > 0
    assert all(r["matured"] == 0 and r["positive_rate"] is None for r in summary["horizons"])


def test_calendar_month_uses_first_actual_observation_after_due_date():
    dates = pd.bdate_range("2020-01-30", "2021-03-05")
    prices = pd.Series(100.0, index=dates)
    log, _ = evaluate_decisions(prices, pd.Series([0.8], index=dates[:1]), settings())
    row = log.loc[log["horizon_months"].eq(1)].iloc[0]
    assert row["decision_date"] == "2020-01-31"
    assert row["due_date"] == "2020-02-29"
    assert row["evaluation_date"] == "2020-03-02"


def test_event_replay_matches_independent_daily_branch_with_cash_interest():
    dates = pd.bdate_range("2020-01-01", periods=500)
    prices = pd.Series(100 + np.sin(np.arange(len(dates)) / 20) * 25, index=dates)
    weights = pd.Series(np.where((np.arange(len(dates)) // 40) % 2, 0.8, 0.1), index=dates)
    cfg = settings()
    cfg["cash_annual_rate"] = 0.05
    curve, _ = simulate(prices, weights, cfg)
    log, _ = evaluate_decisions(prices, weights, cfg, curve=curve)
    target = log.loc[log["action"].ne("HOLD") & log["horizon_months"].eq(6)].iloc[5]
    start = dates.get_loc(pd.Timestamp(target["decision_date"]))
    end = dates.get_loc(pd.Timestamp(target["evaluation_date"]))
    schedule = execution_schedule(prices, weights.index)
    cash = curve.iloc[start]["cash"] + target["amount"] + target["fee"]
    shares = (curve.iloc[start]["equity"] - target["amount"]) / prices.iloc[start]
    for i in range(start + 1, end + 1):
        cash *= 1.05 ** ((dates[i] - dates[i - 1]).days / 365.25)
        cash += DAILY_BASE
        if i in schedule:
            trade = order(cash, shares * prices.iloc[i], float(weights.loc[schedule[i]]), cfg)
            cash -= trade["amount"] + trade["fee"]
            shares += trade["amount"] / prices.iloc[i]
        assert cash >= -1e-10 and shares >= -1e-10
    assert target["counterfactual_wealth"] == pytest.approx(cash + shares * prices.iloc[end])
    assert target["actual_wealth"] == pytest.approx(curve.iloc[end]["wealth"])


def test_future_extension_cannot_change_already_matured_results():
    dates = pd.bdate_range("2020-01-01", periods=700)
    prices = pd.Series(np.linspace(100.0, 200.0, len(dates)), index=dates)
    weights = pd.Series(0.8, index=dates)
    short, _ = evaluate_decisions(prices.iloc[:350], weights.iloc[:350], settings())
    long, _ = evaluate_decisions(prices, weights, settings())
    matured = short.loc[short["status"].eq("matured")]
    matching = long.merge(matured[["decision_date", "horizon_months"]], on=["decision_date", "horizon_months"])
    np.testing.assert_allclose(matured["incremental_wealth"], matching["incremental_wealth"], atol=1e-10)


def test_diagnostics_do_not_mutate_settings_signals_or_main_account():
    dates = pd.bdate_range("2020-01-01", periods=260)
    prices = pd.Series(100.0, index=dates)
    weights = pd.Series(0.8, index=dates)
    cfg = settings()
    frozen = deepcopy(cfg)
    curve, _ = simulate(prices, weights, cfg)
    original = curve.copy(deep=True)
    evaluate_decisions(prices, weights, cfg, curve=curve)
    pd.testing.assert_frame_equal(curve, original)
    assert cfg == frozen


def test_undo_first_buy_handles_roundoff_but_not_real_negative_equity():
    dates = pd.bdate_range("2020-01-01", periods=260)
    prices = pd.Series(10.899889988998899, index=dates)
    weights = pd.Series(0.8, index=dates)
    cfg = settings()
    curve, _ = simulate(prices, weights, cfg)
    log, _ = evaluate_decisions(prices, weights, cfg, curve=curve)
    assert np.isfinite(log.loc[log.status.eq("matured"), "incremental_wealth"]).all()
    curve.loc[dates[1], "equity"] -= 1.0
    with pytest.raises(ValueError, match="实质负资金"):
        evaluate_decisions(prices, weights, cfg, curve=curve)


@pytest.mark.parametrize("horizons", [(), (0,), (1, 1), (True,), (1.5,)])
def test_invalid_horizons_rejected(horizons):
    dates = pd.bdate_range("2020-01-01", periods=3)
    with pytest.raises(ValueError, match="期限"):
        evaluate_decisions(pd.Series(100.0, index=dates), pd.Series(0.8, index=dates), settings(), horizons=horizons)