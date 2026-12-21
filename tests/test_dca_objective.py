"""单日加减仓价值目标函数（V_buy / V_sell）与配置校验测试。"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dca_model.config import load_config, objective_config, validate_config
from dca_model.objective import (
    DEFAULT_OBJECTIVE,
    calc_dca_value,
    calc_multi_horizon_dca_value,
    score_weights_against_value,
)


def test_flat_series_and_mutual_exclusivity():
    dates = pd.bdate_range("2022-01-01", periods=50)
    prices = pd.Series(100.0, index=dates)
    res = calc_dca_value(prices, H=10, lam_buy=0.5, lam_sell=0.5, cost=0.002, entry_lag=1)
    valid = res.dropna()
    assert len(valid) == 50 - 10 - 1
    assert np.allclose(valid["r_harm"], 0.0)
    assert np.allclose(valid["ui_down"], 0.0)
    assert np.allclose(valid["ui_up"], 0.0)
    assert np.allclose(valid["V_buy"], 0.0)
    assert np.allclose(valid["V_sell"], -0.004)
    assert res.iloc[-11:].isna().all().all()


def test_harmonic_mean_penalizes_volatility_vs_arithmetic_mean():
    # 建仓价为 100，未来交替出现 50 与 150（算术均价=100，调和均价=75 < 100）
    dates = pd.bdate_range("2022-01-01", periods=10)
    prices = pd.Series([100.0] + [50.0, 150.0] * 4 + [100.0], index=dates)
    res = calc_dca_value(prices, H=8, entry_lag=0, cost=0.0, lam_buy=0.0, lam_sell=0.0)
    expected_r = np.log(75.0 / 100.0)
    assert res.iloc[0]["r_harm"] == pytest.approx(expected_r)
    assert res.iloc[0]["r_harm"] < 0
    assert (res.dropna()["V_buy"] + res.dropna()["V_sell"] <= 1e-12).all()


def test_ulcer_index_penalizes_drawdown_duration():
    dates = pd.bdate_range("2022-01-01", periods=11)
    v_dip = pd.Series([100.0, 80.0] + [100.0] * 9, index=dates)
    long_dip = pd.Series([100.0] + [80.0] * 8 + [100.0] * 2, index=dates)
    r_v = calc_dca_value(v_dip, H=10, entry_lag=0, cost=0.0)
    r_long = calc_dca_value(long_dip, H=10, entry_lag=0, cost=0.0)
    assert r_long.iloc[0]["ui_down"] > r_v.iloc[0]["ui_down"]
    assert r_long.iloc[0]["V_buy"] < r_v.iloc[0]["V_buy"]


def test_dataframe_input_skips_nan_and_nonpositive():
    dates = pd.bdate_range("2022-01-01", periods=20)
    vals = np.linspace(10.0, 20.0, 20)
    vals[5] = np.nan
    vals[12] = 0.0
    df = pd.DataFrame({"close": vals}, index=dates)
    res = calc_dca_value(df, H=3, entry_lag=0, price_col="close")
    assert np.isnan(res.iloc[4]["V_buy"])
    assert np.isnan(res.iloc[5]["V_buy"])
    assert np.isfinite(res.iloc[6]["V_buy"])
    assert np.isnan(res.iloc[11]["V_buy"])
    assert np.isfinite(res.iloc[13]["V_buy"])


def test_multi_horizon_and_score_weights_against_value():
    dates = pd.bdate_range("2020-01-01", periods=100)
    prices = pd.Series(100.0 * np.exp(0.01 * np.arange(100)), index=dates)
    mh = calc_multi_horizon_dca_value(prices, horizons=(10, 20), entry_lag=1, cost=0.001)
    valid = mh.dropna()
    assert len(valid) == 100 - 20 - 1
    assert (valid["V_buy"] + valid["V_sell"] <= 1e-12).all()

    vb = np.array([0.1, -0.2, -0.01])
    vs = np.array([-0.2, 0.15, -0.01])
    assert score_weights_against_value([0.5, 0.5, 0.5], vb, vs, min_weight=0.1, neutral_weight=0.5, max_weight=0.8) == 0.0
    good = score_weights_against_value([0.8, 0.1, 0.5], vb, vs, min_weight=0.1, neutral_weight=0.5, max_weight=0.8)
    bad = score_weights_against_value([0.1, 0.8, 0.5], vb, vs, min_weight=0.1, neutral_weight=0.5, max_weight=0.8)
    assert good == pytest.approx((0.1 + 0.15 + 0.0) / 3.0)
    assert bad < 0 < good


def test_objective_config_optional_and_validated():
    root = Path(__file__).resolve().parents[1]
    cfg, _ = load_config(root / "dca_config.json")
    assert objective_config(cfg)["horizon"] == 120

    without_obj = copy.deepcopy(cfg)
    without_obj.pop("objective", None)
    validate_config(without_obj)
    assert objective_config(without_obj) == DEFAULT_OBJECTIVE

    bad = copy.deepcopy(cfg)
    bad["objective"]["horizon"] = 0
    with pytest.raises(ValueError, match="objective.horizon"):
        validate_config(bad)

    bad2 = copy.deepcopy(cfg)
    bad2["objective"]["unknown"] = 1
    with pytest.raises(ValueError, match="objective"):
        validate_config(bad2)
