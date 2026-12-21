"""滚动样本外策略评估、1 元/交易日 标准回测与原生 JSON 模型持久化。"""

import json
from copy import deepcopy
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .attribution import evaluate_decisions
from .config import DAILY_BASE, resolve, validate_config
from .data import build_dataset, fingerprints
from .policy import CONSTRAINED_OBJECTIVE, explain_policy, fit_policy, policy_weights
from .portfolio import execution_schedule, scheduled_order, simulate


SCHEMA_VERSION = 3

WARNINGS = [
    "研究模型，不保证未来收益；未接入自动交易。",
    "统一按 1 元/有效目标交易日 标准回测（零期初资金）：累计投入本金等于入金交易日数，单日买卖额即为日定投倍数。",
    "历史 CSV 为当前修订版本，lag_days 仅为发布延迟假设，无法恢复严格历史时点（PIT）修订记录。",
    "指数为价格指数，不含分红、基金费率与跟踪误差；下一交易日收盘价仅为成交代理。",
    "滚动样本外回测用于评估策略相对 1 元/天 固定定投的效果，频繁根据回测改配置仍会造成过拟合。",
]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _diff(a, b):
    return float(a - b) if a is not None and b is not None else None


def compare_metrics(policy_stats, fixed_stats):
    """直接量化主策略相对 1 元/天 固定定投的超额收益与回撤变化。"""
    return {
        "daily_base": DAILY_BASE,
        "funding_days": policy_stats["funding_days"],
        "contributions": policy_stats["contributions"],
        "excess_wealth": float(policy_stats["final_wealth"] - fixed_stats["final_wealth"]),
        "excess_profit": float(policy_stats["profit"] - fixed_stats["profit"]),
        "excess_total_return": _diff(policy_stats["total_return"], fixed_stats["total_return"]),
        "excess_xirr": _diff(policy_stats["xirr"], fixed_stats["xirr"]),
        "excess_twr": _diff(policy_stats["annualized_twr"], fixed_stats["annualized_twr"]),
        "drawdown_reduction": _diff(fixed_stats["max_drawdown"], policy_stats["max_drawdown"]),
    }


def walk_forward(dataset, config, progress=None):
    X = dataset["features"]
    wf = config["walk_forward"]
    weekly_dates = X.index[dataset["weekly"]]
    pieces, folds = [], []
    cursor = 0
    while cursor < len(weekly_dates):
        cutoff = weekly_dates[cursor]
        train_weeks = weekly_dates[weekly_dates < cutoff]
        if len(train_weeks) < wf["min_train_weeks"]:
            cursor += 1
            continue
        if progress:
            progress({
                "stage": "fold",
                "fold": len(folds) + 1,
                "completed": cursor,
                "total": len(weekly_dates),
            })
        end_position = min(cursor + wf["refit_weeks"], len(weekly_dates))
        end = weekly_dates[end_position] if end_position < len(weekly_dates) else X.index[-1] + pd.Timedelta(days=1)
        test_dates = X.index[(X.index >= cutoff) & (X.index < end) & dataset["eligible"]]
        policy = fit_policy(dataset, config, cutoff)
        xirr_policy = fit_policy(dataset, config, cutoff, constrained=False)
        part = pd.DataFrame(index=test_dates)
        part["fold"] = len(folds)
        part["reference_weight"] = policy_weights(policy, X.loc[test_dates])
        part["fixed_dca"] = policy["execution_mode"] == "fixed_dca"
        part["xirr_reference_weight"] = policy_weights(xirr_policy, X.loc[test_dates])
        # Settle the last signal at the next close, even if it is the next fold's origin.
        fold_prices = dataset["prices"].loc[test_dates[0]:end]
        weights = part["reference_weight"]
        fold_fixed = simulate(fold_prices, weights, config["execution"], fixed=True, record=False)[1]
        fold_policy = simulate(fold_prices, weights, config["execution"], fixed=bool(part["fixed_dca"].iloc[0]), record=False)[1]
        fold_xirr = simulate(fold_prices, part["xirr_reference_weight"], config["execution"], record=False)[1]
        pieces.append(part)
        past_eligible = X.index[(X.index < cutoff) & dataset["eligible"]]
        folds.append({
            "fold": len(folds),
            "test_start": str(cutoff.date()),
            "test_end": str(test_dates[-1].date()),
            "train_weeks": int(len(train_weeks)),
            "train_last_date": str(past_eligible[-1].date()),
            "policy_status": policy["status"],
            "execution_mode": policy["execution_mode"],
            "policy_audit": policy["audit"],
            "account_evaluation_end": str(fold_prices.index[-1].date()),
            "comparison": {"policy": compare_metrics(fold_policy, fold_fixed),
                           "pure_xirr": compare_metrics(fold_xirr, fold_fixed)},
        })
        cursor = end_position
    if not pieces:
        raise ValueError("所选数据的共同有效历史太短，无法生成样本外折；请取消短历史参考数据，不要降低隔离要求")
    return pd.concat(pieces).sort_index(), folds


def train(config, root, as_of, progress=None):
    config = deepcopy(config)
    validate_config(config)
    if progress:
        progress({"stage": "features"})
    dataset = build_dataset(config, root, as_of)
    oos, folds = walk_forward(dataset, config, progress=progress)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = resolve(root, config["output_dir"]) / stamp
    output.mkdir(parents=True, exist_ok=False)

    settings = config["execution"]
    prices = dataset["prices"].loc[oos.index[0]:]
    fixed_signals = oos.index[oos["fixed_dca"]]
    policy_curve, policy_metrics = simulate(prices, oos["reference_weight"], settings, fixed_signals=fixed_signals)
    xirr_curve, xirr_metrics = simulate(prices, oos["xirr_reference_weight"], settings)
    fixed_curve, fixed_metrics = simulate(prices, oos["reference_weight"], settings, fixed=True)
    policy_curve.to_csv(output / "backtest_policy.csv", encoding="utf-8-sig")
    fixed_curve.to_csv(output / "backtest_fixed_dca.csv", encoding="utf-8-sig")
    xirr_curve.to_csv(output / "backtest_pure_xirr.csv", encoding="utf-8-sig")
    oos.to_csv(output / "oos_signals.csv", encoding="utf-8-sig", index_label="date")

    decisions, decision_summary = evaluate_decisions(prices, oos["reference_weight"], settings, curve=policy_curve,
                                                    fixed_signals=fixed_signals)
    decisions["fold"] = pd.to_datetime(decisions["signal_date"]).map(oos["fold"]).astype(int)
    decisions["model_test_start"] = decisions["fold"].map({f["fold"]: f["test_start"] for f in folds})
    decisions["policy_status"] = decisions["fold"].map({f["fold"]: f["policy_status"] for f in folds})
    decision_summary["signal_source"] = "rolling_out_of_sample"
    decisions.to_csv(output / "decision_log.csv", index=False, encoding="utf-8-sig")
    write_json(output / "decision_summary.json", decision_summary)

    if progress:
        progress({"stage": "save"})
    cutoff_after_asof = pd.Timestamp(as_of) + pd.Timedelta(days=1)
    final_policy = fit_policy(dataset, config, cutoff_after_asof)
    write_json(output / "policy.json", final_policy)

    X = dataset["features"]
    coefs = np.asarray(final_policy["coef"], dtype=float)
    abs_coefs = np.abs(coefs)
    importance = pd.DataFrame({
        "feature": list(X.columns),
        "coef": coefs,
        "importance": abs_coefs / max(float(abs_coefs.sum()), 1e-12) * 100.0,
    }).sort_values("importance", ascending=False)
    importance.to_csv(output / "feature_importance.csv", index=False, encoding="utf-8-sig")

    eligible_weeks = int((dataset["weekly"] & (X.index <= pd.Timestamp(as_of))).sum())
    eligible_dates = X.index[dataset["eligible"]]
    metrics = {"policy": policy_metrics, "fixed_dca": fixed_metrics, "pure_xirr": xirr_metrics}
    comparison = compare_metrics(policy_metrics, fixed_metrics)
    fold_summary = {}
    for key in ("policy", "pure_xirr"):
        evaluated = [fold for fold in folds if fold["comparison"][key]["funding_days"] > 0]
        deltas = [fold["comparison"][key]["excess_wealth"] for fold in evaluated]
        worst = min(evaluated, key=lambda fold: fold["comparison"][key]["excess_wealth"], default=None)
        fold_summary[key] = {
            "evaluated": len(deltas),
            "wins": sum(delta > 1e-10 for delta in deltas),
            "worst_fold": worst["fold"] if worst else None,
            "worst_excess_wealth": worst["comparison"][key]["excess_wealth"] if worst else None,
        }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "research_only": True,
        "daily_base": DAILY_BASE,
        "as_of": str(pd.Timestamp(as_of).date()),
        "training_objective": CONSTRAINED_OBJECTIVE,
        "primary_strategy": "policy",
        "benchmark_strategy": "fixed_dca",
        "policy_status": final_policy["status"],
        "policy_audit": final_policy["audit"],
        "target_last_observation": str(dataset["prices"].index[-1].date()),
        "last_eligible_signal": str(eligible_dates[-1].date()),
        "train_weeks": eligible_weeks,
        "oos_start": str(prices.index[0].date()),
        "oos_end": str(prices.index[-1].date()),
        "feature_columns": list(X.columns),
        "reference_selection": [s["name"] for s in config["references"]],
        "config": config,
        "data_sha256": fingerprints(config, root),
        "metrics": metrics,
        "comparison": comparison,
        "pure_xirr_comparison": compare_metrics(xirr_metrics, fixed_metrics),
        "fold_summary": fold_summary,
        "folds": folds,
        "decision_evaluation": {"available": True, "benchmark": decision_summary["benchmark"]},
        "warnings": WARNINGS,
    }
    write_json(output / "manifest.json", manifest)
    return output, manifest


def _standard_account_before_next_trade(model_dir, dataset, policy, settings):
    """延续回测末尾的 1 元/天 标准账户至最新观测日，并计入下一交易日的 1 元标准入金。"""
    saved = pd.read_csv(model_dir / "backtest_policy.csv")
    last_row = saved.iloc[-1]
    last_date = pd.Timestamp(last_row["date"])
    cash = float(last_row["cash"])
    shares = float(last_row["equity"]) / float(last_row["price"])
    prices = dataset["prices"].loc[last_date:]
    last_execution = saved.loc[~saved["reason"].isin(["no_signal", "signal_origin"]), "date"]
    pending_base = DAILY_BASE * int((pd.to_datetime(saved["date"]) >
                                    pd.Timestamp(last_execution.iloc[-1] if len(last_execution) else saved.iloc[0]["date"])).sum())
    fixed = policy.get("execution_mode") == "fixed_dca"
    if len(prices) > 1:
        eligible_idx = prices.index[:-1][dataset["eligible"].reindex(prices.index[:-1], fill_value=False)]
        weights = policy_weights(policy, dataset["features"].loc[eligible_idx]).to_dict() if len(eligible_idx) else {}
        schedule = execution_schedule(prices, pd.DatetimeIndex(weights.keys()))
        cash_rate = settings["cash_annual_rate"]
        prev_date = prices.index[0]
        for i in range(1, len(prices)):
            cur_date = prices.index[i]
            price_i = float(prices.iloc[i])
            if cash > 0 and cash_rate > 0:
                cash *= (1.0 + cash_rate) ** ((cur_date - prev_date).days / 365.25)
            equity_i = shares * price_i
            cash += DAILY_BASE
            pending_base += DAILY_BASE
            if i in schedule:
                trade = scheduled_order(cash, equity_i, None if fixed else float(weights[schedule[i]]), settings, pending_base)
                pending_base = 0.0
                shares += trade["amount"] / price_i
                cash -= trade["amount"] + trade["fee"]
            prev_date = cur_date
    latest_price = float(dataset["prices"].iloc[-1])
    return cash + DAILY_BASE, shares * latest_price, pending_base + DAILY_BASE


def predict(model_dir, root, as_of, cash=None, equity=None):
    model_dir = resolve(root, model_dir)
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("该模型为旧版多口径模型；请按 1 元/交易日 标准重新训练后再查看或预测")
    config = manifest["config"]
    if pd.Timestamp(as_of) < pd.Timestamp(manifest["as_of"]):
        raise ValueError("不能用未来训练的模型预测历史日期；历史表现请查看滚动样本外回测")
    if (cash is None) != (equity is None):
        raise ValueError("自定义账户时必须同时提供 cash 与 equity；同时留空则使用 1 元/天 标准模拟账户")

    dataset = build_dataset(config, root, as_of)
    date = dataset["prices"].index[-1]
    if (pd.Timestamp(as_of) - date).days > config["target"]["max_age_days"]:
        raise ValueError("目标价格已过期，拒绝给出最新信号")
    if not dataset["eligible"].iloc[-1]:
        raise ValueError(f"最新数据不足或参考数据过期，拒绝回退到旧信号：{dataset['audit']}")

    policy = json.loads((model_dir / "policy.json").read_text(encoding="utf-8"))
    X = dataset["features"].loc[[date], manifest["feature_columns"]]
    reference_weight = float(policy_weights(policy, X).iloc[0])
    explanation = {"mode": "active", **explain_policy(policy, X)}
    if policy.get("execution_mode") == "fixed_dca":
        reference_weight = None
        explanation = {"mode": "fixed_dca", "policy_status": policy["status"], "factors": []}
    volatility = dataset["features"]["target_volatility_65"].dropna()
    risk = {
        "volatility_percentile": float(volatility.le(volatility.iloc[-1]).mean()),
        "drawdown_130": float(dataset["features"]["target_drawdown_130"].iloc[-1]),
    }
    settings = config["execution"]

    if cash is None:
        eval_cash, eval_equity, pending_base = _standard_account_before_next_trade(model_dir, dataset, policy, settings)
        account_source = "standard_simulated"
    else:
        eval_cash, eval_equity = float(cash), float(equity)
        pending_base = DAILY_BASE
        account_source = "custom_input"

    trade = scheduled_order(eval_cash, eval_equity, reference_weight, settings, pending_base)
    warnings = list(WARNINGS)
    if not config["references"]:
        warnings.append("此模型未选择任何参考数据，仅使用目标指数自身历史特征；未引入猪价或猪粮比信号。")
    if policy["status"] == "fixed_dca_fallback":
        warnings.append("内层验证未找到在隔离带后严格跑赢中性基线的候选（加减仓价值效用 ≤ 0），执行固定定投。")
    elif policy["status"] == "insufficient_history" and reference_weight is None:
        warnings.append("内层训练与验证历史不足，执行固定定投。")
    elif policy["status"] == "insufficient_history":
        warnings.append("历史不足以分离至少各一年的内层训练与验证，当前策略退回中性分批基线。")
    if fingerprints(config, root) != manifest["data_sha256"]:
        warnings.append("CSV 数据较训练时已有新增或修订，可按需重新训练以纳入最新成熟历史。")

    return {
        "research_only": True,
        "daily_base": DAILY_BASE,
        "as_of": str(pd.Timestamp(as_of).date()),
        "signal_date": str(date.date()),
        "model_trained_as_of": manifest["as_of"],
        "policy_status": policy["status"],
        "reference_selection": manifest["reference_selection"],
        "references": dataset["audit"],
        "reference_weight": reference_weight,
        "explanation": explanation,
        "risk": risk,
        "account_source": account_source,
        "account": {
            "cash_before": eval_cash,
            "equity_before": eval_equity,
            "wealth_before": eval_cash + eval_equity,
            "current_weight": trade["current_weight"],
        },
        "order": trade,
        "execution_limits": deepcopy(settings),
        "warnings": warnings,
    }