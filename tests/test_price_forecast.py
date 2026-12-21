"""走势范围预测：截止日隔离、尺度无关与对基准的检验。"""

import numpy as np
import pandas as pd
import pytest

from tools.price_forecast.model import run


def write(tmp_path, prices, name="p.csv"):
    path = tmp_path / name
    pd.DataFrame({"date": prices.index, "value": prices.to_numpy()}).to_csv(path, index=False)
    return path


def series(phi, n=1400, seed=0):
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = phi * r[t - 1] + rng.normal(0, 0.01)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2015-01-01", periods=n))


def test_data_after_end_date_cannot_change_forecast_or_evaluation(tmp_path):
    prices = series(0.2)
    end = str(prices.index[1200].date())
    first = run(write(tmp_path, prices), end_date=end)
    changed = prices.copy()
    changed.iloc[1201:] *= 3
    second = run(write(tmp_path, changed, "q.csv"), end_date=end)
    assert first["forecast"] == second["forecast"]
    assert first["evaluation"] == second["evaluation"]
    assert first["direct"] == second["direct"]
    assert first["review"]["actual_change"] != second["review"]["actual_change"]
    assert first["actual"]["dates"][0] > first["end_date"]


def test_forecast_depends_on_relative_moves_not_price_level(tmp_path):
    prices = series(0.2)
    small = run(write(tmp_path, prices))
    large = run(write(tmp_path, prices * 1000, "q.csv"))
    np.testing.assert_allclose(np.array(large["forecast"]["q50"]) / 1000, small["forecast"]["q50"], rtol=1e-9)
    np.testing.assert_allclose(np.array(large["forecast"]["q10"]) / 1000, small["forecast"]["q10"], rtol=1e-9)
    assert small["review"] is None and small["actual"]["dates"] == []


def test_predictable_series_beats_naive_and_ranges_are_calibrated(tmp_path):
    rows = {(r["horizon"], r["method"]): r for r in run(write(tmp_path, series(0.8, n=2500)))["evaluation"]}
    for method in ("recursive", "direct"):
        assert rows[(5, method)]["skill_vs_naive"] > 0.05
        assert rows[(5, method)]["signal_to_noise"] > 2
        assert rows[(5, method)]["median_abs_error"] < rows[(5, "naive")]["median_abs_error"]
        assert 0.65 <= rows[(5, method)]["coverage_80"] <= 0.95


def test_short_history_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="历史太短"):
        run(write(tmp_path, series(0.0, n=500)))
