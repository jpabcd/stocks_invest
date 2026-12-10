"""定投年化目标、外部现金流与不可绕过的渐进交易约束。"""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dca_model.config import load_config, validate_config
from dca_model.policy import fit_policy, policy_weights
from dca_model.portfolio import execution_schedule, order, simulate
from dca_model.returns import funded_xirr


@pytest.fixture
def config():
    value, _ = load_config(Path(__file__).resolve().parents[1] / "dca_config.json")
    value["policy_search_candidates"] = 8
    return value


def test_xirr_known_single_cashflow_not_cumulative_return():
    dates = pd.to_datetime(["2020-01-01", "2022-01-01"])
    years = (dates[-1] - dates[0]).days / 365.25
    assert funded_xirr(dates, [1000, 0], 1210) == pytest.approx(1.21 ** (1 / years) - 1)


def test_xirr_matches_irregular_contributions_at_known_rate():
    dates = pd.to_datetime(["2020-01-01", "2020-07-13", "2021-02-11", "2022-03-01"])
    contributions = np.array([1000, 700, 1200, 200], dtype=float)
    years = np.array([(dates[-1] - day).days / 365.25 for day in dates])
    terminal = float(np.sum(contributions * 1.12 ** years))
    assert funded_xirr(dates, contributions, terminal) == pytest.approx(.12)


@pytest.mark.parametrize("terminal", [500.0, 1000.0, 2000.0, 5000.0])
def test_xirr_root_beyond_old_fixed_bracket(terminal):
    dates = pd.to_datetime(["2020-01-01", "2021-01-01"])
    expected = (terminal / 1000) ** (365.25 / 366) - 1
    assert funded_xirr(dates, [1000, 0], terminal) == pytest.approx(expected)


def test_undefined_xirr_is_not_misreported_as_zero():
    assert funded_xirr(pd.to_datetime(["2020-01-01"]), [1000], 1000) is None
    assert funded_xirr(pd.to_datetime(["2020-01-01", "2021-01-01"]), [0, 0], 1000) is None
    assert funded_xirr(pd.to_datetime(["2020-01-01", "2021-01-01"]), [1000, 0], 0) == -1
    with pytest.raises(ValueError):
        funded_xirr(pd.to_datetime(["2020-01-01"]), [-1000], 1000)


def test_identical_external_flows_xirr_and_terminal_wealth_have_same_ranking():
    dates = pd.to_datetime(["2015-01-01", "2016-01-01", "2017-01-01", "2018-01-01"])
    results = [funded_xirr(dates, [1000, 1000, 1000, 0], wealth) for wealth in [2000, 3000, 4000, 6000]]
    assert results == sorted(results)
    assert len(set(results)) == len(results)


def test_gradual_order_is_not_allin_even_with_large_base(config):
    settings = copy.deepcopy(config["execution"])
    settings["base"] = 1e9
    buy = order(10000, 0, .8, settings)
    assert buy["amount"] <= 2500 / (1 + settings["fee_rate"])
    assert buy["amount"] < 10000
    sell = order(0, 10000, 0, settings)
    assert -sell["amount"] <= 1000
    assert 10000 + sell["amount"] > 0


def test_base_amount_caps_apply_to_large_existing_portfolio(config):
    settings = config["execution"]
    buy = order(1e6, 0, .8, settings)
    sell = order(0, 1e6, 0, settings)
    assert buy["amount"] <= 2 * settings["base"]
    assert -sell["amount"] <= settings["base"]


def test_cash_and_holdings_never_exhaust_in_repeated_execution(config):
    settings = copy.deepcopy(config["execution"])
    cash, equity = 10000.0, 0.0
    for _ in range(20):
        result = order(cash, equity, .8, settings)
        cash -= result["amount"] + result["fee"]
        equity += result["amount"]
        assert cash > 0
    for _ in range(20):
        result = order(cash, equity, 0, settings)
        cash -= result["amount"] + result["fee"]
        equity += result["amount"]
        assert equity > 0


@pytest.mark.parametrize("key", ["max_cash_buy_fraction", "max_holding_sell_fraction"])
def test_allin_configuration_is_rejected(config, key):
    config["execution"][key] = 1
    with pytest.raises(ValueError, match="禁止"):
        validate_config(config)


def test_fast_objective_matches_full_backtest_exactly(config):
    dates = pd.bdate_range("2015-01-01", periods=1000)
    t = np.arange(len(dates))
    prices = pd.Series(100 * np.exp(.0004 * t + .1 * np.sin(t / 40)), index=dates)
    weights = pd.Series(.5 + .2 * np.sin(t / 80), index=dates)
    schedule = execution_schedule(prices, weights.index, config["execution"])
    full, stats = simulate(prices, weights, config["execution"], .02)
    fast, quick = simulate(prices, weights, config["execution"], .02, record=False, schedule=schedule)
    for key in ("final_wealth", "contributions", "fees", "xirr", "annualized_twr"):
        assert quick[key] == pytest.approx(stats[key])
    assert len(fast) < len(full)


def test_cash_interest_on_contributions_is_correct_and_trades_are_internal(config):
    settings = copy.deepcopy(config["execution"])
    settings.update(initial_cash=1000.0, fee_rate=0.0, execution_mode="target_weight")
    dates = pd.bdate_range("2020-01-01", periods=600)
    prices = pd.Series(100.0, index=dates)
    weights = pd.Series(0.0, index=dates)
    curve, stats = simulate(prices, weights, settings, .05)
    assert stats["xirr"] == pytest.approx(.05)
    assert stats["annualized_twr"] == pytest.approx(.05)
    assert stats["contributions"] == pytest.approx(1000 + curve["injection"].sum())


def test_selling_and_rebuying_flat_asset_does_not_create_xirr(config):
    settings = copy.deepcopy(config["execution"])
    settings.update(initial_cash=10000.0, fee_rate=0.0, deadband=0.0)
    dates = pd.bdate_range("2020-01-01", periods=800)
    prices = pd.Series(100.0, index=dates)
    weights = pd.Series(np.where((np.arange(len(dates)) // 80) % 2, .8, 0), index=dates)
    curve, stats = simulate(prices, weights, settings, 0)
    assert curve["amount"].lt(0).any()
    assert curve["amount"].gt(0).any()
    assert stats["xirr"] == pytest.approx(0, abs=1e-10)
    assert stats["profit"] == pytest.approx(0, abs=1e-8)


def policy_dataset():
    dates = pd.bdate_range("2010-01-01", periods=1500)
    t = np.arange(len(dates))
    prices = pd.Series(100 * np.exp(.0001 * t + .3 * np.sin(t / 90)), index=dates)
    features = pd.DataFrame({"momentum": np.cos(t / 90), "cycle": np.sin(t / 90)}, index=dates)
    return {"prices": prices, "features": features, "eligible": pd.Series(True, index=dates)}


def test_policy_is_direct_xirr_trained_and_validation_precedes_cutoff(config):
    dataset = policy_dataset()
    cutoff = dataset["prices"].index[-1] + pd.Timedelta(days=1)
    policy = fit_policy(dataset, config, cutoff)
    assert policy["objective"] == "maximize_xirr"
    assert policy["status"] == "optimized"
    assert policy["audit"]["train_end"] < policy["audit"]["validation_start"]
    assert pd.Timestamp(policy["audit"]["validation_end"]) < cutoff
    weights = policy_weights(policy, dataset["features"])
    assert weights.between(.1, .8).all()
    assert np.isfinite(policy["audit"]["train_xirr"])
    # 归一化只在内部训练段拟合，不含内部验证或外部测试。
    train_end = pd.Timestamp(policy["audit"]["train_end"])
    assert policy["mean"] == pytest.approx(dataset["features"].loc[:train_end].mean().tolist())


def test_policy_optimization_cannot_see_outer_future_prices_or_features(config):
    dataset = policy_dataset()
    cutoff = dataset["prices"].index[1000]
    first = fit_policy(dataset, config, cutoff)
    dataset["prices"].loc[cutoff:] *= 10
    dataset["features"].loc[cutoff:] += 100
    second = fit_policy(dataset, config, cutoff)
    assert first == second


def test_short_policy_history_is_explicit_fallback_not_fake_annualized_training(config):
    dataset = policy_dataset()
    policy = fit_policy(dataset, config, dataset["prices"].index[300])
    assert policy["status"] == "insufficient_history"
    assert "validation_xirr" not in policy["audit"]