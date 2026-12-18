"""独立模型因果性、1 元/交易日 标准训练/预测往返与配置边界测试。"""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dca_model.__main__ import main
from dca_model.config import DAILY_BASE, load_config, validate_config
from dca_model.data import build_dataset, read_series
from dca_model.portfolio import order, simulate
from dca_model.training import SCHEMA_VERSION, predict, train


@pytest.fixture
def setup_data(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config, _ = load_config(root / "dca_config.json")
    dates = pd.bdate_range("2015-01-01", periods=1300)
    x = np.arange(len(dates))
    prices = 100 * np.exp(0.00015 * x + 0.13 * np.sin(x / 63))
    pd.DataFrame({"date": dates, "value": prices}).to_csv(tmp_path / "target.csv", index=False)
    pd.DataFrame({"date": dates[::5], "value": 10 + 3 * np.sin(x[::5] / 87)}).to_csv(tmp_path / "hog.csv", index=False)
    config["target"]["path"] = "target.csv"
    config["references"] = [{"name": "hog", "path": "hog.csv", "column": "value", "lag_days": 7, "max_age_days": 21}]
    config["walk_forward"].update({"min_train_weeks": 52, "refit_weeks": 52, "search_candidates": 8})
    config["output_dir"] = "artifacts"
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return config, tmp_path, dates


def test_default_reference_selection_is_empty():
    config, _ = load_config(Path(__file__).resolve().parents[1] / "dca_config.json")
    assert config["references"] == []


def test_asof_features_do_not_change_when_future_values_change(setup_data):
    config, root, dates = setup_data
    cutoff = dates[700]
    before = build_dataset(config, root, cutoff)
    frame = pd.read_csv(root / "hog.csv", parse_dates=["date"])
    frame.loc[frame.date > cutoff, "value"] *= 99
    frame.to_csv(root / "hog.csv", index=False)
    after = build_dataset(config, root, cutoff)
    pd.testing.assert_frame_equal(before["features"], after["features"])


def test_past_features_unchanged_when_future_rows_appended(setup_data):
    config, root, dates = setup_data
    full = build_dataset(config, root)
    past = build_dataset(config, root, dates[700])
    pd.testing.assert_frame_equal(past["features"], full["features"].loc[:dates[700]])


def test_reference_lag_and_published_at_are_both_respected(setup_data):
    config, root, _ = setup_data
    spec = config["references"][0]
    pd.DataFrame({
        "date": ["2015-01-01", "2015-01-08"],
        "value": [10, 20],
        "published_at": [None, "2015-01-20T13:00:00+08:00"],
    }).to_csv(root / "hog.csv", index=False)
    data = read_series(spec, root)
    assert data.available.tolist() == [pd.Timestamp("2015-01-08"), pd.Timestamp("2015-01-21")]
    features = build_dataset(config, root)["features"]
    assert pd.isna(features.loc["2015-01-07", "hog__level"])
    assert features.loc["2015-01-08", "hog__level"] == 10
    assert features.loc["2015-01-20", "hog__level"] == 10
    assert features.loc["2015-01-21", "hog__level"] == 20


def test_stale_reference_blocks_eligibility(setup_data):
    config, root, _ = setup_data
    frame = pd.read_csv(root / "hog.csv").iloc[:100]
    frame.to_csv(root / "hog.csv", index=False)
    data = build_dataset(config, root)
    assert not data["eligible"].iloc[-1]
    assert not data["audit"]["hog"]["usable"]
    assert pd.isna(data["features"]["hog__level"].iloc[-1])


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_invalid_reference_values_rejected(setup_data, bad):
    config, root, _ = setup_data
    frame = pd.read_csv(root / "hog.csv")
    frame.loc[0, "value"] = bad
    frame.to_csv(root / "hog.csv", index=False)
    with pytest.raises(ValueError):
        build_dataset(config, root)


def test_duplicate_dates_rejected(setup_data):
    config, root, _ = setup_data
    frame = pd.read_csv(root / "hog.csv")
    pd.concat([frame, frame.iloc[:1]]).to_csv(root / "hog.csv", index=False)
    with pytest.raises(ValueError, match="重复"):
        build_dataset(config, root)


def test_signed_reference_supported_only_explicitly(setup_data):
    config, root, _ = setup_data
    frame = pd.read_csv(root / "hog.csv")
    frame["value"] -= 10
    frame.to_csv(root / "hog.csv", index=False)
    config["references"][0]["positive"] = False
    assert build_dataset(config, root)["eligible"].any()


@pytest.mark.parametrize("wf_change", [
    {"min_train_weeks": 10},
    {"validation_days": 100},
    {"search_candidates": 4},
])
def test_invalid_walk_forward_config(setup_data, wf_change):
    config, _, _ = setup_data
    config["walk_forward"].update(wf_change)
    with pytest.raises(ValueError):
        validate_config(config)


def test_interpolated_data_rejected(setup_data):
    config, _, _ = setup_data
    config["references"][0]["path"] = "reports/hog_weekly_daily.csv"
    with pytest.raises(ValueError, match="插值"):
        validate_config(config)


def test_unknown_lag_cannot_be_implicit(setup_data):
    config, _, _ = setup_data
    del config["references"][0]["lag_days"]
    with pytest.raises(ValueError, match="lag_days"):
        validate_config(config)


@pytest.mark.parametrize("cash,equity,weight", [(10.0, 0.0, 0.8), (0.0, 10.0, 0.1), (1.0, 9.0, 0.5), (0.0, 0.0, 0.5)])
def test_orders_conserve_money_no_borrowing_or_shorting(setup_data, cash, equity, weight):
    config, _, _ = setup_data
    s = config["execution"]
    result = order(cash, equity, weight, s)
    q, fee = result["amount"], result["fee"]
    assert result["daily_base"] == 1.0
    assert result["multiple"] == q
    assert cash - q - fee >= -1e-12
    assert equity + q >= -1e-12
    assert abs(q) <= (cash + equity) * s["max_trade_fraction"] + 1e-12
    assert (cash - q - fee) + (equity + q) == pytest.approx(cash + equity - fee)


def test_backtest_equal_funding_fees_and_flow_adjusted_drawdown(setup_data):
    config, _, _ = setup_data
    s = copy.deepcopy(config["execution"])
    s["fee_rate"] = 0.0
    dates = pd.bdate_range("2025-01-01", periods=100)
    prices = pd.Series(100.0, index=dates)
    signals = pd.Series(0.8, index=dates)
    curve, stats = simulate(prices, signals, s)
    _, fixed = simulate(prices, signals, s, fixed=True)
    assert stats["contributions"] == fixed["contributions"] == 99.0
    assert stats["profit"] == pytest.approx(0, abs=1e-10)
    assert stats["max_drawdown"] == pytest.approx(0, abs=1e-10)
    assert curve.iloc[0]["amount"] == 0
    assert curve.iloc[1]["amount"] > 0


def test_cli_selection_is_explicit_non_destructive(setup_data):
    _, root, _ = setup_data
    args = ["--config", str(root / "config.json"), "select", "--reference", "hog",
            "--directory", ".", "--output", "chosen.json"]
    assert main(args) == 0
    chosen, _ = load_config(root / "chosen.json")
    assert [s["name"] for s in chosen["references"]] == ["hog"]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_train_save_and_predict_standard_vs_custom_roundtrip(setup_data):
    config, root, dates = setup_data
    train_as_of = dates[-6].date().isoformat()
    output, manifest = train(config, root, train_as_of)
    assert (output / "policy.json").is_file()
    assert (output / "backtest_policy.csv").is_file()
    assert (output / "backtest_fixed_dca.csv").is_file()
    assert (output / "backtest_pure_xirr.csv").is_file()
    assert (output / "oos_signals.csv").is_file()
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["daily_base"] == DAILY_BASE == 1.0
    assert set(manifest["metrics"]) == {"policy", "fixed_dca", "pure_xirr"}
    assert len({m["contributions"] for m in manifest["metrics"].values()}) == 1
    for fold in manifest["folds"]:
        if fold["execution_mode"] == "fixed_dca":
            assert fold["comparison"]["policy"]["excess_wealth"] == 0
            assert fold["comparison"]["policy"]["drawdown_reduction"] == 0
    for fold in manifest["folds"]:
        assert fold["train_last_date"] < fold["test_start"]
        assert fold["policy_audit"].get("validation_end", fold["policy_audit"].get("available_end")) < fold["test_start"]

    # 默认不传现金与持仓：自动延续 1 元/天 标准模拟账户至最新日期，直接给出标准买卖额/倍数。
    later_as_of = dates[-1].date().isoformat()
    std_pred = predict(output, root, later_as_of)
    assert std_pred["daily_base"] == 1.0
    assert std_pred["account_source"] == "standard_simulated"
    assert std_pred["order"] is not None
    assert std_pred["order"]["amount"] == std_pred["order"]["multiple"]
    assert -1.0 <= std_pred["order"]["amount"] <= 2.0
    assert 0 <= std_pred["risk"]["volatility_percentile"] <= 1
    assert std_pred["risk"]["drawdown_130"] <= 0
    why = std_pred["explanation"]
    if why["mode"] == "active":
        settings = manifest["config"]["execution"]
        total = why["neutral_score"] + sum(row["contribution"] for row in why["factors"])
        assert why["score"] == pytest.approx(total)
        expected = settings["min_weight"] + (settings["max_weight"] - settings["min_weight"]) / (1 + np.exp(-why["score"]))
        assert std_pred["reference_weight"] == pytest.approx(expected)
        assert [row["feature"] for row in why["factors"]] != [] and len(why["factors"]) == len(manifest["feature_columns"])
    else:
        assert std_pred["reference_weight"] is None and why["factors"] == []

    # 自定义 1 元/天 口径现金与持仓：
    custom_pred = predict(output, root, later_as_of, cash=20.0, equity=30.0)
    assert custom_pred["account_source"] == "custom_input"
    assert custom_pred["account"]["current_weight"] == pytest.approx(0.6)
    assert -1.0 <= custom_pred["order"]["amount"] <= 2.0

    # CLI predict 无需 --base：
    assert main(["--config", str(root / "config.json"), "predict", "--model", str(output), "--as-of", later_as_of]) == 0

    with pytest.raises(ValueError, match="未来训练"):
        predict(output, root, dates[-7].date().isoformat())
    with pytest.raises(ValueError, match="同时"):
        predict(output, root, later_as_of, cash=10.0)
    with pytest.raises(ValueError, match="过期"):
        predict(output, root, str((dates[-1] + pd.Timedelta(days=40)).date()))

    manifest["schema_version"] = 2
    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="1 元/交易日"):
        predict(output, root, later_as_of)


def test_insufficient_shared_history_fails_instead_of_dropping_reference(setup_data):
    config, root, dates = setup_data
    config["walk_forward"]["min_train_weeks"] = 10000
    with pytest.raises(ValueError, match="历史太短"):
        train(config, root, str(dates[-1].date()))