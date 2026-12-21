"""1 元/交易日 定投年化目标、外部现金流等价排序与不可绕过的渐进交易约束。"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dca_model.config import load_config, validate_config
from dca_model.objective import VALUE_OBJECTIVE
from dca_model.policy import fit_policy, policy_weights
from dca_model.portfolio import execution_schedule, order, simulate
from dca_model.returns import funded_xirr


@pytest.fixture
def config():
    value, _ = load_config(Path(__file__).resolve().parents[1] / "dca_config.json")
    value["walk_forward"]["search_candidates"] = 8
    return value


def test_xirr_known_single_cashflow_not_cumulative_return():
    dates = pd.to_datetime(["2020-01-01", "2022-01-01"])
    years = (dates[-1] - dates[0]).days / 365.25
    assert funded_xirr(dates, [1.0, 0.0], 1.21) == pytest.approx(1.21 ** (1 / years) - 1)


def test_xirr_matches_irregular_contributions_at_known_rate():
    dates = pd.to_datetime(["2020-01-01", "2020-07-13", "2021-02-11", "2022-03-01"])
    contributions = np.array([1.0, 0.7, 1.2, 0.2], dtype=float)
    years = np.array([(dates[-1] - day).days / 365.25 for day in dates])
    terminal = float(np.sum(contributions * 1.12 ** years))
    assert funded_xirr(dates, contributions, terminal) == pytest.approx(0.12)


@pytest.mark.parametrize("terminal", [0.5, 1.0, 2.0, 5.0])
def test_xirr_root_beyond_old_fixed_bracket(terminal):
    dates = pd.to_datetime(["2020-01-01", "2021-01-01"])
    expected = terminal ** (365.25 / 366) - 1
    assert funded_xirr(dates, [1.0, 0.0], terminal) == pytest.approx(expected)


def test_undefined_xirr_is_not_misreported_as_zero():
    assert funded_xirr(pd.to_datetime(["2020-01-01"]), [1.0], 1.0) is None
    assert funded_xirr(pd.to_datetime(["2020-01-01", "2021-01-01"]), [0.0, 0.0], 1.0) is None
    assert funded_xirr(pd.to_datetime(["2020-01-01", "2021-01-01"]), [1.0, 0.0], 0.0) == -1.0
    with pytest.raises(ValueError):
        funded_xirr(pd.to_datetime(["2020-01-01"]), [-1.0], 1.0)


def test_identical_external_flows_xirr_and_terminal_wealth_have_same_ranking():
    dates = pd.to_datetime(["2015-01-01", "2016-01-01", "2017-01-01", "2018-01-01"])
    results = [funded_xirr(dates, [1.0, 1.0, 1.0, 0.0], wealth) for wealth in [2.0, 3.0, 4.0, 6.0]]
    assert results == sorted(results)
    assert len(set(results)) == len(results)


def test_gradual_order_is_capped_by_cash_and_multiple(config):
    settings = copy.deepcopy(config["execution"])
    small_cash = order(2.0, 0.0, 0.8, settings)
    assert small_cash["amount"] <= 2.0 * settings["max_cash_buy_fraction"] / (1 + settings["fee_rate"])
    large_account_buy = order(1000.0, 0.0, 0.8, settings)
    assert large_account_buy["amount"] == pytest.approx(settings["max_buy_multiple"])
    large_account_sell = order(0.0, 1000.0, 0.1, settings)
    assert -large_account_sell["amount"] == pytest.approx(settings["max_sell_multiple"])


def test_cash_and_holdings_never_exhaust_in_repeated_execution(config):
    settings = copy.deepcopy(config["execution"])
    cash, equity = 100.0, 0.0
    for _ in range(20):
        result = order(cash, equity, 0.8, settings)
        cash -= result["amount"] + result["fee"]
        equity += result["amount"]
        assert cash > 0
    for _ in range(20):
        result = order(cash, equity, 0.1, settings)
        cash -= result["amount"] + result["fee"]
        equity += result["amount"]
        assert equity > 0


@pytest.mark.parametrize("key", ["max_cash_buy_fraction", "max_holding_sell_fraction"])
def test_allin_configuration_is_rejected(config, key):
    config["execution"][key] = 1.0
    with pytest.raises(ValueError, match="禁止"):
        validate_config(config)


def test_fast_objective_matches_full_backtest_exactly(config):
    settings = copy.deepcopy(config["execution"])
    settings["cash_annual_rate"] = 0.02
    dates = pd.bdate_range("2015-01-01", periods=1000)
    t = np.arange(len(dates))
    prices = pd.Series(100 * np.exp(0.0004 * t + 0.1 * np.sin(t / 40)), index=dates)
    weights = pd.Series(0.5 + 0.2 * np.sin(t / 80), index=dates)
    schedule = execution_schedule(prices, weights.index)
    full, stats = simulate(prices, weights, settings)
    fast, quick = simulate(prices, weights, settings, record=False, schedule=schedule)
    for key in ("final_wealth", "contributions", "fees", "xirr", "annualized_twr", "max_drawdown"):
        assert quick[key] == pytest.approx(stats[key])
    assert len(fast) < len(full)


def test_selling_and_rebuying_flat_asset_does_not_create_xirr(config):
    settings = copy.deepcopy(config["execution"])
    settings["fee_rate"] = 0.0
    dates = pd.bdate_range("2020-01-01", periods=800)
    prices = pd.Series(100.0, index=dates)
    weights = pd.Series(np.where((np.arange(len(dates)) // 80) % 2, 0.8, 0.1), index=dates)
    curve, stats = simulate(prices, weights, settings)
    assert curve["amount"].lt(0).any()
    assert curve["amount"].gt(0).any()
    assert stats["xirr"] == pytest.approx(0.0, abs=1e-10)
    assert stats["profit"] == pytest.approx(0.0, abs=1e-10)


def policy_dataset():
    dates = pd.bdate_range("2010-01-01", periods=1500)
    t = np.arange(len(dates))
    prices = pd.Series(100 * np.exp(0.0001 * t + 0.3 * np.sin(t / 90)), index=dates)
    features = pd.DataFrame({"momentum": np.cos(t / 90), "cycle": np.sin(t / 90)}, index=dates)
    return {"prices": prices, "features": features, "eligible": pd.Series(True, index=dates)}


@pytest.mark.parametrize("constrained", [False, True])
def test_policy_selection_and_validation_precedes_cutoff(config, constrained):
    dataset = policy_dataset()
    cutoff = dataset["prices"].index[-1] + pd.Timedelta(days=1)
    policy = fit_policy(dataset, config, cutoff, constrained=constrained)
    assert policy["objective"] == (VALUE_OBJECTIVE if constrained else "maximize_xirr")
    assert policy["status"] == "optimized"
    assert policy["audit"]["train_end"] < policy["audit"]["validation_start"]
    assert pd.Timestamp(policy["audit"]["validation_end"]) < cutoff
    weights = policy_weights(policy, dataset["features"])
    assert weights.between(0.1, 0.8).all()
    assert np.isfinite(policy["audit"]["train_xirr"])
    train_end = pd.Timestamp(policy["audit"]["train_end"])
    assert policy["mean"] == pytest.approx(dataset["features"].loc[:train_end].mean().tolist())
    if constrained:
        audit = policy["audit"]
        purge = audit["purge_days"]
        assert purge == config["objective"]["horizon"] + config["objective"]["entry_lag"]
        gap_dates = dataset["prices"].index[
            (dataset["prices"].index > train_end)
            & (dataset["prices"].index < pd.Timestamp(audit["validation_start"]))
        ]
        assert len(gap_dates) >= purge
        assert audit["validation_utility"] > 0
        assert audit["train_mature_days"] >= 20
        assert audit["validation_mature_days"] >= 20


def test_flat_fee_free_market_falls_back_without_strict_wealth_gain(config):
    dataset = policy_dataset()
    dataset["prices"][:] = 100.0
    config["execution"]["fee_rate"] = 0.0
    policy = fit_policy(dataset, config, dataset["prices"].index[-1])
    assert policy["status"] == "fixed_dca_fallback"
    assert policy["execution_mode"] == "fixed_dca"
    assert policy["audit"]["validation_excess_wealth"] == 0


def test_validation_falls_back_when_all_value_scores_are_negative(config, monkeypatch):
    dataset = policy_dataset()

    def negative_values(prices, **kwargs):
        return pd.DataFrame(
            {"r_harm": -0.05, "ui_down": 0.1, "ui_up": 0.1, "V_buy": -0.1, "V_sell": -0.1},
            index=prices.index,
        )

    monkeypatch.setattr("dca_model.policy.calc_dca_value", negative_values)
    cutoff = dataset["prices"].index[-1] + pd.Timedelta(days=1)
    policy = fit_policy(dataset, config, cutoff)
    assert policy["status"] == "fixed_dca_fallback"
    assert policy["execution_mode"] == "fixed_dca"
    assert policy["audit"]["validation_utility"] == 0.0
    assert policy["audit"]["validation_excess_wealth"] == 0


def test_inner_train_cannot_see_validation_prices_due_to_purge(config):
    dataset = policy_dataset()
    cutoff = dataset["prices"].index[-1] + pd.Timedelta(days=1)
    first = fit_policy(dataset, config, cutoff)
    val_start = pd.Timestamp(first["audit"]["validation_start"])
    mutated = {
        "prices": dataset["prices"].copy(),
        "features": dataset["features"].copy(),
        "eligible": dataset["eligible"].copy(),
    }
    mutated["prices"].loc[val_start:] *= 5.0
    mutated["features"].loc[val_start:] += 50.0
    second = fit_policy(mutated, config, cutoff)
    assert first["mean"] == second["mean"]
    assert first["scale"] == second["scale"]
    assert first["audit"]["train_end"] == second["audit"]["train_end"]
    assert first["audit"]["train_mature_days"] == second["audit"]["train_mature_days"]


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