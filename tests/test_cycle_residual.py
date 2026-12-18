import numpy as np
import pandas as pd
import pytest

from dca_model.cycle_human import DEFAULT, human_multiple, select_human
from dca_model.cycle_residual import adjusted, cycle_inputs, evaluate_groups
from dca_model.portfolio import simulate


def test_human_rules_and_no_direction_reversal():
    ranks = pd.Series([.25, .25, .5, .75, .75, np.nan])
    changes = pd.Series([-1., 0., -1., 1., 0., 0.])
    rules = human_multiple(ranks, changes)
    np.testing.assert_allclose(rules, [1.2, 2, 1, -.4, -.8, np.nan], equal_nan=True)
    human = rules.dropna()
    design = np.array([[1.], [1.], [np.nan], [1.], [1.]])
    np.testing.assert_array_equal(adjusted(human, design, np.zeros(1)), human)
    modified = adjusted(human, design, np.array([100.]))
    np.testing.assert_allclose(modified, [2, 2, 1, -.05, -.05])
    np.testing.assert_allclose(adjusted(human, design, np.array([-100.])), [1.01, 1.2, 1, -1, -1])


def test_human_tuning_retains_default_without_multiwindow_gain():
    dates = pd.bdate_range("2018-01-01", periods=30)
    prices = pd.Series(100., index=dates)
    inputs = pd.DataFrame({"rank": .75, "change_2": 1., "change_4": 1., "change_8": -1.,
                           "cycle_ready": True}, index=dates)
    params, audit = select_human(prices, inputs, {"fee_rate": 0., "cash_annual_rate": 0.})
    assert params == DEFAULT
    assert audit["status"] == "default_fallback"


def test_future_release_does_not_change_earlier_weekly_signal():
    dates = pd.bdate_range("2018-01-01", periods=1000)
    prices = pd.Series(100 + np.arange(len(dates)), index=dates)
    weeks = dates[::5]
    ratio = pd.DataFrame({"observed": weeks, "available": weeks + pd.Timedelta(days=7),
                          "value": 4 + np.sin(np.arange(len(weeks)) / 9)})
    cutoff = dates[900]
    extra = pd.DataFrame({"observed": [cutoff - pd.Timedelta(days=3)],
                          "available": [cutoff + pd.Timedelta(days=5)], "value": [100.]})
    later = pd.concat([ratio, extra], ignore_index=True).sort_values(["available", "observed"])
    before = cycle_inputs(prices.loc[:cutoff], ratio.loc[ratio["available"].le(cutoff)])
    after = cycle_inputs(prices, later)
    assert before["cycle_ready"].any()
    pd.testing.assert_frame_equal(before, after.loc[:cutoff])


def test_amount_signal_is_next_close_and_limited_by_cash_and_holdings():
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.Series([100., 100., 1., 1., 1.], index=dates)
    signals = pd.Series([2., -1., -1., 0.], index=dates[:-1])
    curve, stats = simulate(prices, signals, {"fee_rate": .001, "cash_annual_rate": 0.},
                            amount_signals=True)
    assert curve["amount"].tolist() == pytest.approx([0., 1 / 1.001, -1 / 100.1, 0., 0.])
    assert curve["equity"].iloc[-1] == pytest.approx(0.)
    assert curve["cash"].min() >= -1e-12
    assert stats["contributions"] == 4


def test_two_year_groups_reset_and_execute_prior_close_signal_on_day_one():
    dates = pd.to_datetime(["2019-12-31", "2020-01-01", "2020-12-31", "2021-12-31",
                            "2022-01-01", "2023-12-31", "2024-01-01"])
    prices = pd.Series([100., 100., 50., 50., 100., 50., 50.], index=dates)
    human = pd.Series([-1., 0., 0., -1., 0., -1., 2.], index=dates)
    default = human * 0.
    curves, report = evaluate_groups(prices, {"human": human, "human_default": default},
                                     {"fee_rate": .01, "cash_annual_rate": 0.})
    groups = report["groups"]
    assert [g["complete"] for g in groups] == [True, True, False]
    assert [g["metrics"]["human"]["contributions"] for g in groups] == [3, 2, 1]
    first = curves["human"].groupby("group").head(1)
    assert first["signal_date"].tolist() == dates[[0, 3, 5]].tolist()
    assert first["amount"].tolist() == [-1., -1., -1.]
    assert first["shares"].tolist() == pytest.approx([-.01, -.01, -.02])
    assert first["wealth"].tolist() == pytest.approx([.99, .99, .99])
    assert [g["metrics"]["human"]["profit"] for g in groups] == pytest.approx([.49, .49, -.01])
    summary = report["group_summary"]["human_vs_default"]
    assert summary["wins"] == 2
    assert summary["median_excess_return"] == pytest.approx((.49 / 3 + .49 / 2) / 2)


def test_signed_research_reports_negative_wealth_without_clipping_orders():
    dates = pd.bdate_range("2020-01-01", periods=4)
    prices = pd.Series([100., 100., 1000., 1000.], index=dates)
    signals = pd.Series([-1., 0., 2.], index=dates[:-1])
    curve, stats = simulate(prices, signals, {"fee_rate": 0., "cash_annual_rate": 0.},
                            amount_signals=True, signed_research=True)
    assert curve["requested_amount"].iloc[1:].tolist() == curve["amount"].iloc[1:].tolist() == [-1., 0., 2.]
    assert stats["final_wealth"] == pytest.approx(-6.)
    assert stats["xirr"] is None
    assert stats["max_drawdown"] == 1.
