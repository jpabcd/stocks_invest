"""独立模型因果性、标签隔离、资金守恒和模型往返；所有数据为临时合成数据。"""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dca_model.__main__ import main
from dca_model.config import load_config, validate_config
from dca_model.data import build_dataset, read_series
from dca_model.portfolio import order, simulate, target_weight
from dca_model.training import predict, purged_train_dates, train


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
    config.update({"min_train_weeks": 52, "refit_weeks": 52, "iterations": 6,
                   "horizon_sessions": 20, "output_dir": "artifacts"})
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
    pd.testing.assert_series_equal(before["labels"], after["labels"])


def test_past_features_unchanged_when_future_rows_appended(setup_data):
    config, root, dates = setup_data
    full = build_dataset(config, root)
    past = build_dataset(config, root, dates[700])
    pd.testing.assert_frame_equal(past["features"], full["features"].loc[:dates[700]])


def test_reference_lag_and_published_at_are_both_respected(setup_data):
    config, root, _ = setup_data
    spec = config["references"][0]
    pd.DataFrame({"date": ["2015-01-01", "2015-01-08"], "value": [10, 20],
                  "published_at": [None, "2015-01-20T13:00:00+08:00"]}).to_csv(root / "hog.csv", index=False)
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


def test_label_uses_next_session_entry_and_future_exit(setup_data):
    config, root, _ = setup_data
    data = build_dataset(config, root)
    p = data["prices"]
    h = config["horizon_sessions"]
    assert data["labels"].iloc[200] == pytest.approx(p.iloc[201 + h] / p.iloc[201] - 1)
    assert data["label_end"].iloc[200] == p.index[201 + h]
    assert data["labels"].iloc[-h - 1:].isna().all()


def test_purging_removes_labels_crossing_cutoff(setup_data):
    config, root, dates = setup_data
    data = build_dataset(config, root)
    cutoff = dates[700]
    selected = purged_train_dates(data, cutoff)
    assert len(selected) > 0
    assert data["label_end"].loc[selected].lt(cutoff).all()
    assert selected.max() < dates[680]


@pytest.mark.parametrize("change", [
    {"horizon_sessions": 0}, {"depth": 7}, {"min_train_weeks": 10},
    {"cash_annual_rate": float("inf")},
])
def test_invalid_training_config(setup_data, change):
    config, _, _ = setup_data
    config.update(change)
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


@pytest.mark.parametrize("cash,equity,weight", [(1000, 0, 0.8), (0, 1000, 0), (100, 900, 0.5), (0, 0, 0.5)])
def test_orders_conserve_money_no_borrowing_or_shorting(setup_data, cash, equity, weight):
    config, _, _ = setup_data
    s = config["execution"]
    result = order(cash, equity, weight, s)
    q, fee = result["amount"], result["fee"]
    assert cash - q - fee >= -1e-10
    assert equity + q >= -1e-10
    assert abs(q) <= (cash + equity) * s["max_trade_fraction"] + 1e-10
    assert (cash - q - fee) + (equity + q) == pytest.approx(cash + equity - fee)
    assert s["base"] * (1 + result["alpha"]) == pytest.approx(q)


def test_deadband_holds_and_alpha_is_minus_one(setup_data):
    config, _, _ = setup_data
    config["execution"]["execution_mode"] = "target_weight"
    result = order(500, 500, 0.51, config["execution"])
    assert result["action"] == "HOLD"
    assert result["alpha"] == -1


def test_weight_mapping_is_continuous_bounded(setup_data):
    config, _, _ = setup_data
    s = config["execution"]
    assert target_weight(0, 0.1, s) == s["neutral_weight"]
    assert target_weight(-10, 0.1, s) == 0
    assert target_weight(10, 0.1, s) == s["max_weight"]
    assert abs(target_weight(-1e-9, 0.1, s) - target_weight(1e-9, 0.1, s)) < 1e-7


def test_backtest_equal_funding_fees_and_flow_adjusted_drawdown(setup_data):
    config, _, _ = setup_data
    s = copy.deepcopy(config["execution"])
    s.update({"fee_rate": 0, "frequency": "weekly"})
    dates = pd.bdate_range("2025-01-01", periods=100)
    prices = pd.Series(100.0, index=dates)
    signals = pd.Series(0.8, index=dates)
    curve, stats = simulate(prices, signals, s, 0)
    _, fixed = simulate(prices, signals, s, 0, fixed=True)
    assert stats["contributions"] == fixed["contributions"]
    assert stats["profit"] == pytest.approx(0, abs=1e-8)
    assert stats["max_drawdown_flow_adjusted"] == pytest.approx(0, abs=1e-8)
    assert curve.iloc[0]["amount"] == 0
    assert curve.iloc[1]["amount"] > 0


def test_no_future_signal_is_backfilled(setup_data):
    config, _, _ = setup_data
    dates = pd.bdate_range("2025-01-01", periods=20)
    prices = pd.Series(100.0, index=dates)
    signals = pd.Series([0.8], index=[dates[10]])
    curve, _ = simulate(prices, signals, config["execution"], 0)
    assert curve.iloc[:11]["amount"].eq(0).all()
    assert curve.iloc[11]["amount"] > 0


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


def test_train_save_predict_roundtrip_and_purge_manifest(setup_data):
    pytest.importorskip("catboost")
    pytest.importorskip("sklearn")
    config, root, dates = setup_data
    as_of = dates[-1].date().isoformat()
    output, manifest = train(config, root, as_of)
    assert (output / "model.cbm").is_file()
    assert manifest["reference_selection"] == ["hog"]
    assert manifest["research_only"]
    assert manifest["schema_version"] == 2
    assert manifest["training_objective"] == "maximize_xirr"
    assert (output / "policy.json").is_file()
    for fold in manifest["folds"]:
        assert fold["train_last_label_end"] < fold["test_start"]
        assert fold["policy_audit"].get("validation_end", fold["policy_audit"].get("available_end")) < fold["test_start"]
    for name in ("policy", "catboost", "ridge"):
        assert manifest["metrics"][name]["contributions"] == manifest["metrics"]["fixed_dca"]["contributions"]
    before = (output / "model.cbm").read_bytes()
    result = predict(output, root, as_of, cash=2000, equity=3000)
    assert np.isfinite(result["predicted_excess_return"])
    assert result["training_objective"] == "maximize_xirr"
    assert result["order"]["amount"] == pytest.approx(1000 * (1 + result["order"]["alpha"]))
    assert result["order"]["amount"] <= 2000
    assert result["order"]["amount"] >= -300
    assert (output / "model.cbm").read_bytes() == before
    assert predict(output, root, as_of)["order"] is None
    with pytest.raises(ValueError, match="未来训练"):
        predict(output, root, dates[-2].date().isoformat())
    with pytest.raises(ValueError, match="同时"):
        predict(output, root, as_of, cash=1000)
    with pytest.raises(ValueError, match="过期"):
        predict(output, root, str((dates[-1] + pd.Timedelta(days=40)).date()))
    # 旧模型可查看，但不能把旧RMSE权重冒充新年化策略输出交易金额。
    manifest["schema_version"] = 1
    manifest.pop("training_objective")
    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    legacy = predict(output, root, as_of, cash=2000, equity=3000)
    assert legacy["order"] is None
    assert legacy["policy_status"] == "legacy"
    assert any("旧版" in warning for warning in legacy["warnings"])


def test_insufficient_shared_history_fails_instead_of_dropping_reference(setup_data):
    config, root, dates = setup_data
    config["min_train_weeks"] = 10000
    with pytest.raises(ValueError, match="历史太短"):
        train(config, root, str(dates[-1].date()))