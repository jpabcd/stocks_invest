"""固定超参数、标签成熟隔离、扩展窗口样本外评估及原生模型持久化。"""

import json
from copy import deepcopy
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import resolve
from .attribution import evaluate_decisions
from .data import build_dataset, fingerprints
from .portfolio import simulate, target_weight
from .policy import fit_policy, policy_weights


WARNINGS = [
    "研究模型，不保证收益；未自动交易。",
    "历史CSV是当前修订版本，不保证历史时点可得；lag_days仅为假设，不能恢复真正PIT数据。",
    "指数是价格指数，不包含分红、基金费用、跟踪误差；下一交易日收盘价仅为成交代理。",
    "样本外结果用于诊断，不是独立的未见最终验收集；反复根据结果改配置会过拟合。",
    "多周标签重叠，样本并不独立；日度预测不等于新增独立样本。",
    "主力期货连续序列可能存在换月跳变，不能当作现货或可交易收益。",
    "新策略直接优化历史定投XIRR，CatBoost/Ridge的RMSE仅是辅助预测指标；年化最优不保证未来最优。",
]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def make_models(config):
    # 可选依赖只在训练/预测时导入，不影响原看板和采集环境。
    from catboost import CatBoostRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "catboost": CatBoostRegressor(
            iterations=config["iterations"], depth=config["depth"], learning_rate=0.03,
            l2_leaf_reg=10, loss_function="RMSE", random_seed=42, thread_count=2,
            verbose=False, allow_writing_files=False,
        ),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
    }


def purged_train_dates(dataset, cutoff):
    mask = dataset["weekly"] & dataset["labels"].notna() & dataset["label_end"].lt(cutoff)
    return dataset["features"].index[mask]


def walk_forward(dataset, config, progress=None):
    X, y = dataset["features"], dataset["labels"]
    weekly_dates = X.index[dataset["weekly"]]
    pieces, folds = [], []
    cursor = 0
    while cursor < len(weekly_dates):
        cutoff = weekly_dates[cursor]
        train_dates = purged_train_dates(dataset, cutoff)
        if len(train_dates) < config["min_train_weeks"]:
            cursor += 1
            continue
        if progress:
            progress({"stage": "fold", "fold": len(folds) + 1,
                      "completed": cursor, "total": len(weekly_dates)})
        end_position = min(cursor + config["refit_weeks"], len(weekly_dates))
        # 最后一个折延伸至最后一个实际日，日度预测不用于增大训练样本。
        end = weekly_dates[end_position] if end_position < len(weekly_dates) else X.index[-1] + pd.Timedelta(days=1)
        test_dates = X.index[(X.index >= cutoff) & (X.index < end) & dataset["eligible"]]
        scale = max(float(y.loc[train_dates].std()), 0.05)
        part = pd.DataFrame(index=test_dates)
        part["actual"] = y.loc[test_dates]
        part["scale"] = scale
        part["fold"] = len(folds)
        policy = fit_policy(dataset, config, cutoff)
        part["policy_weight"] = policy_weights(policy, X.loc[test_dates])
        for name, model in make_models(config).items():
            model.fit(X.loc[train_dates], y.loc[train_dates])
            part[name] = model.predict(X.loc[test_dates])
        pieces.append(part)
        folds.append({"test_start": str(cutoff.date()), "test_end": str(test_dates[-1].date()),
                      "train_samples": len(train_dates), "train_last_signal": str(train_dates[-1].date()),
                      "train_last_label_end": str(dataset["label_end"].loc[train_dates].max().date()),
                      "policy_status": policy["status"], "policy_audit": policy["audit"]})
        cursor = end_position
    if not pieces:
        raise ValueError("所选数据的共同有效历史太短，无法生成样本外折；请减少短历史参考数据，不要降低隔离要求")
    return pd.concat(pieces).sort_index(), folds


def train(config, root, as_of, progress=None):
    config = deepcopy(config)
    config["objective"] = "maximize_xirr"
    for key, value in {"min_weight": .1, "max_buy_base_multiple": 2.0, "max_sell_base_multiple": 1.0,
                       "max_cash_buy_fraction": .25, "max_holding_sell_fraction": .1}.items():
        config["execution"].setdefault(key, value)
    if progress:
        progress({"stage": "features"})
    dataset = build_dataset(config, root, as_of)
    oos, folds = walk_forward(dataset, config, progress=progress)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = resolve(root, config["output_dir"]) / stamp
    output.mkdir(parents=True, exist_ok=False)
    settings = config["execution"]
    metrics = {}
    prices = dataset["prices"].loc[oos.index[0]:]
    curve, metrics["policy"] = simulate(prices, oos["policy_weight"], settings, config["cash_annual_rate"])
    curve.to_csv(output / "backtest_policy.csv", encoding="utf-8-sig")
    # 诊断发生在OOS信号和主策略路径已经确定后，绝不反向参与本次选参。
    decisions, decision_summary = evaluate_decisions(prices, oos["policy_weight"], settings,
                                                    config["cash_annual_rate"], curve=curve)
    decisions["fold"] = pd.to_datetime(decisions["signal_date"]).map(oos["fold"]).astype(int)
    decisions["model_test_start"] = decisions["fold"].map({i: fold["test_start"] for i, fold in enumerate(folds)})
    decisions["policy_status"] = decisions["fold"].map({i: fold["policy_status"] for i, fold in enumerate(folds)})
    decision_summary["signal_source"] = "rolling_out_of_sample"
    decisions.to_csv(output / "decision_log.csv", index=False, encoding="utf-8-sig")
    write_json(output / "decision_summary.json", decision_summary)
    for name in ("catboost", "ridge"):
        weights = pd.Series([target_weight(p, s, settings) for p, s in zip(oos[name], oos["scale"])], index=oos.index)
        curve, result = simulate(prices, weights, settings, config["cash_annual_rate"])
        # 周频计分；不能把重叠的每日标签当作独立验证样本。
        valid = oos.index.isin(dataset["features"].index[dataset["weekly"]]) & oos["actual"].notna()
        errors = oos.loc[valid, name] - oos.loc[valid, "actual"]
        result["weekly_prediction_rmse"] = float(np.sqrt((errors ** 2).mean())) if len(errors) else None
        result["weekly_scored_samples"] = int(valid.sum())
        curve.to_csv(output / f"backtest_{name}.csv", encoding="utf-8-sig")
        metrics[name] = result
    curve, metrics["fixed_dca"] = simulate(prices, oos["catboost"], settings, config["cash_annual_rate"], fixed=True)
    curve.to_csv(output / "backtest_fixed_dca.csv", encoding="utf-8-sig")
    oos.to_csv(output / "oos_predictions.csv", encoding="utf-8-sig", index_label="date")
    X, y = dataset["features"], dataset["labels"]
    # 全部标签必须已经在训练截止日成熟，而不是靠未来数据补齐。
    if progress:
        progress({"stage": "save"})
    final_policy = fit_policy(dataset, config, pd.Timestamp(as_of) + pd.Timedelta(days=1))
    write_json(output / "policy.json", final_policy)
    dates = purged_train_dates(dataset, pd.Timestamp(as_of) + pd.Timedelta(days=1))
    models = make_models(config)
    for model in models.values():
        model.fit(X.loc[dates], y.loc[dates])
    models["catboost"].save_model(str(output / "model.cbm"))
    ridge = models["ridge"]
    scaler, estimator = ridge.steps[0][1], ridge.steps[1][1]
    write_json(output / "ridge.json", {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                                       "coef": estimator.coef_.tolist(), "intercept": float(estimator.intercept_)})
    importance = pd.DataFrame({"feature": X.columns, "importance": models["catboost"].feature_importances_})
    importance.sort_values("importance", ascending=False).to_csv(output / "catboost_feature_importance.csv", index=False)
    coefficients = np.abs(np.asarray(final_policy["coef"]))
    importance["importance"] = coefficients / max(float(coefficients.sum()), 1e-12) * 100
    importance.sort_values("importance", ascending=False).to_csv(output / "feature_importance.csv", index=False)
    manifest = {
        "schema_version": 2, "research_only": True, "as_of": str(pd.Timestamp(as_of).date()),
        "training_objective": "maximize_xirr", "primary_strategy": "policy",
        "policy_status": final_policy["status"], "policy_audit": final_policy["audit"],
        "target_last_observation": str(dataset["prices"].index[-1].date()),
        "last_train_signal": str(dates[-1].date()), "last_train_label_end": str(dataset["label_end"].loc[dates].max().date()),
        "train_samples": len(dates), "feature_columns": list(X.columns),
        "prediction_scale": max(float(y.loc[dates].std()), 0.05),
        "config": config, "data_sha256": fingerprints(config, root),
        "metrics": metrics, "folds": folds, "warnings": WARNINGS,
        "decision_evaluation": {"available": True, "benchmark": decision_summary["benchmark"]},
        "reference_selection": [s["name"] for s in config["references"]],
    }
    write_json(output / "manifest.json", manifest)
    return output, manifest


def predict(model_dir, root, as_of, cash=None, equity=None, base=None):
    from catboost import CatBoostRegressor

    from .config import execution_config
    from .portfolio import order

    model_dir = resolve(root, model_dir)
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    if pd.Timestamp(as_of) < pd.Timestamp(manifest["as_of"]):
        raise ValueError("不能用未来训练的模型预测历史日期；历史评估请查看样本外结果")
    dataset = build_dataset(config, root, as_of)
    date = dataset["prices"].index[-1]
    if (pd.Timestamp(as_of) - date).days > config["target"]["max_age_days"]:
        raise ValueError("目标价格已过期，拒绝给出最新信号")
    if not dataset["eligible"].iloc[-1]:
        raise ValueError(f"最新数据不足或参考数据过期，拒绝回退到旧信号：{dataset['audit']}")
    columns = manifest["feature_columns"]
    X = dataset["features"].loc[[date], columns]
    model = CatBoostRegressor()
    model.load_model(str(model_dir / "model.cbm"))
    forecast = float(model.predict(X)[0])
    r = json.loads((model_dir / "ridge.json").read_text(encoding="utf-8"))
    ridge_forecast = float(((X.to_numpy()[0] - np.array(r["mean"])) / np.array(r["scale"])) @ np.array(r["coef"]) + r["intercept"])
    settings = execution_config(config, base=base)
    if manifest.get("schema_version", 1) >= 2:
        policy = json.loads((model_dir / "policy.json").read_text(encoding="utf-8"))
        weight = float(policy_weights(policy, X).iloc[0])
    else:
        policy = None
        weight = target_weight(forecast, manifest["prediction_scale"], settings)
    result = {"as_of": str(pd.Timestamp(as_of).date()), "signal_date": str(date.date()),
              "model_trained_as_of": manifest["as_of"], "research_only": True,
              "horizon_sessions": config["horizon_sessions"],
              "predicted_excess_return": forecast, "ridge_predicted_excess_return": ridge_forecast,
              "target_weight": weight, "reference_selection": manifest["reference_selection"],
              "references": dataset["audit"], "warnings": list(WARNINGS),
              "training_objective": manifest.get("training_objective", "prediction_rmse"),
              "policy_status": policy["status"] if policy else "legacy",
              "execution_limits": {key: settings.get(key) for key in (
                  "max_buy_base_multiple", "max_sell_base_multiple", "max_cash_buy_fraction",
                  "max_holding_sell_fraction", "max_trade_fraction")}}
    result["base_period"] = settings.get("base_period", "execution")
    result["execution_frequency"] = settings["frequency"]
    result["execution_mode"] = settings.get("execution_mode", "target_weight")
    if not config["references"]:
        result["warnings"].append("此模型未选择任何参考数据，仅使用目标指数历史；没有利用猪价、猪粮比或猪周期低位判断。")
    if (cash is None) != (equity is None):
        raise ValueError("计算金额时必须同时提供 cash 与 equity")
    if cash is not None and policy is not None:
        result["order"] = order(cash, equity, weight, settings)
        result["order"]["base"] = settings["base"]
        result["order"]["note"] = "按输入现金(含已累计的新入金)和持仓市值计算。每日base本金可按周/月累加，但不能将不同账户状态下的每日买卖建议相加后直接成交。"
    else:
        result["order"] = None
        result["warnings"].append("旧版模型未按年化目标训练，请重新训练后计算交易金额。" if policy is None else
                                  "未提供现金和持仓，仅输出目标仓位，不臆造可执行alpha。")
    if policy is not None and policy["status"] != "optimized":
        result["warnings"].append("历史不足以分离至少各一年的策略训练/验证，目前使用中性分批基线，不能视为已完成年化优化。")
    if fingerprints(config, root) != manifest["data_sha256"]:
        result["warnings"].append("CSV已较训练时变化：可能是新数据或历史修订，请核对后按计划重新训练。")
    return result