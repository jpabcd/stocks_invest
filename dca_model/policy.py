"""基于单日加减仓价值效用（V_buy / V_sell）与纯 XIRR 对照的低维渐进仓位策略。"""

import math

import numpy as np
import pandas as pd

from .config import objective_config
from .objective import VALUE_OBJECTIVE, calc_dca_value, score_weights_against_value
from .portfolio import execution_schedule, simulate


CONSTRAINED_OBJECTIVE = VALUE_OBJECTIVE
MIN_MATURE_SAMPLES = 20


def policy_weights(policy, features):
    values = features.loc[:, policy["columns"]].to_numpy(dtype=float)
    z = np.clip((values - np.asarray(policy["mean"])) / np.asarray(policy["scale"]), -3, 3)
    scores = np.clip(z @ np.asarray(policy["coef"]) + policy["intercept"], -12, 12)
    weights = policy["min_weight"] + (policy["max_weight"] - policy["min_weight"]) / (1.0 + np.exp(-scores))
    return pd.Series(weights, index=features.index, dtype=float)


def explain_policy(policy, features):
    """最后一行特征对参考仓位打分的逐项贡献；正贡献推高参考仓位。"""
    values = features.loc[:, policy["columns"]].to_numpy(dtype=float)[-1]
    z = np.clip((values - np.asarray(policy["mean"])) / np.asarray(policy["scale"]), -3, 3)
    contributions = z * np.asarray(policy["coef"])
    factors = [
        {"feature": name, "value": float(value), "z": float(score), "contribution": float(part)}
        for name, value, score, part in zip(policy["columns"], values, z, contributions)
    ]
    factors.sort(key=lambda row: abs(row["contribution"]), reverse=True)
    return {
        "neutral_score": float(policy["intercept"]),
        "score": float(np.clip(contributions.sum() + policy["intercept"], -12, 12)),
        "factors": factors,
    }


def fit_policy(dataset, config, cutoff, *, constrained=True):
    """全部价格与特征严格早于 cutoff；内层训练搜索后在独立尾部验证区间选择。

    - constrained=True（主策略）：使用对数调和收益 − 双向水下痛感（V_buy / V_sell）
      目标函数，并在训练/验证边界及 cutoff 前强制保留 H + entry_lag 个交易日隔离带。
      若验证集未严格跑赢中性基线（效用 <= 1e-12），回退至固定定投。
    - constrained=False（纯 XIRR 对照）：按同一窗口扣费后期末财富排序。
    """
    settings = config["execution"]
    wf = config["walk_forward"]
    cutoff_ts = pd.Timestamp(cutoff)
    features = dataset["features"]
    valid = dataset["eligible"] & (features.index < cutoff_ts)
    features = features.loc[valid]
    if features.empty:
        raise ValueError("数据不足，无法训练策略")
    low, neutral, high = settings["min_weight"], settings["neutral_weight"], settings["max_weight"]
    ratio = float(np.clip((neutral - low) / (high - low), 0.01, 0.99))
    intercept = math.log(ratio / (1.0 - ratio))
    policy = {
        "objective": CONSTRAINED_OBJECTIVE if constrained else "maximize_xirr",
        "columns": list(features.columns),
        "mean": [0.0] * features.shape[1],
        "scale": [1.0] * features.shape[1],
        "coef": [0.0] * features.shape[1],
        "intercept": intercept,
        "min_weight": low,
        "neutral_weight": neutral,
        "max_weight": high,
        "status": "insufficient_history",
        "execution_mode": "fixed_dca" if constrained else "active",
        "audit": {"available_end": str(features.index[-1].date())},
    }
    split = features.index[-1] - pd.Timedelta(days=wf["validation_days"])
    fit_features = features.loc[features.index < split]
    validation = features.loc[features.index >= split]
    if (
        fit_features.empty
        or validation.empty
        or (fit_features.index[-1] - fit_features.index[0]).days < 365
        or (validation.index[-1] - validation.index[0]).days < 365
    ):
        return policy

    prices_avail = dataset["prices"].loc[dataset["prices"].index < cutoff_ts]
    fit_prices = prices_avail.loc[fit_features.index[0]:fit_features.index[-1]]
    validation_prices = prices_avail.loc[validation.index[0]:validation.index[-1]]
    validation_label_prices = prices_avail.loc[validation.index[0]:]
    fit_schedule = execution_schedule(fit_prices, fit_features.index)
    validation_schedule = execution_schedule(validation_prices, validation.index)

    def evaluate(parameters, X, prices, schedule, annualize=False):
        candidate = {**policy, "coef": parameters[:-1].tolist(), "intercept": float(parameters[-1])}
        weights = policy_weights(candidate, X)
        _, stats = simulate(prices, weights, settings, record=False, schedule=schedule, annualize=annualize)
        return stats

    def benchmark(X, prices, schedule):
        signals = pd.Series(0.0, index=X.index)
        return simulate(prices, signals, settings, fixed=True, record=False, schedule=schedule)[1]

    n = fit_features.shape[1]
    initial = np.zeros(n + 1)
    initial[-1] = intercept
    rng = np.random.default_rng(42)
    candidates = [initial.copy()]
    for bias in (-1.5, 0.0, 1.5):
        parameters = initial.copy()
        parameters[-1] = bias
        candidates.append(parameters)
    for _ in range(wf["search_candidates"]):
        parameters = initial.copy()
        indices = rng.choice(n, size=min(n, 6), replace=False)
        parameters[indices] = rng.normal(0, 0.6, len(indices))
        parameters[-1] += float(rng.normal(0, 0.8))
        candidates.append(parameters)

    if constrained:
        obj = objective_config(config)
        purge_days = int(obj["horizon"]) + int(obj["entry_lag"])
        value_kwargs = {
            "H": int(obj["horizon"]),
            "lam_buy": float(obj["lam_buy"]),
            "lam_sell": float(obj["lam_sell"]),
            "cost": float(settings["fee_rate"]),
            "entry_lag": int(obj["entry_lag"]),
            "back_weighted": bool(obj["back_weighted"]),
            "rf_annual": float(settings["cash_annual_rate"]),
        }
        # 严格在各自切片内计算标签：训练集绝不触碰 split 之后价格，验证集绝不触碰 cutoff 之后价格。
        fit_labels = calc_dca_value(fit_prices, **value_kwargs)
        val_labels = calc_dca_value(validation_label_prices, **value_kwargs)
        fit_mature = fit_labels.reindex(fit_features.index).dropna(subset=["V_buy", "V_sell"])
        val_mature = val_labels.reindex(validation.index).dropna(subset=["V_buy", "V_sell"])
        if len(fit_mature) < MIN_MATURE_SAMPLES or len(val_mature) < MIN_MATURE_SAMPLES:
            return policy

        train_end_date = fit_mature.index[-1]
        val_end_date = val_mature.index[-1]
        scale_features = fit_features.loc[:train_end_date]
        mean = scale_features.mean().to_numpy(dtype=float)
        scale = scale_features.std(ddof=0).replace(0, 1).to_numpy(dtype=float)
        policy["mean"] = mean.tolist()
        policy["scale"] = scale.tolist()

        Z_fit = np.clip((fit_features.loc[fit_mature.index].to_numpy(dtype=float) - mean) / scale, -3, 3)
        Z_val = np.clip((validation.loc[val_mature.index].to_numpy(dtype=float) - mean) / scale, -3, 3)
        fit_vb = fit_mature["V_buy"].to_numpy(dtype=float)
        fit_vs = fit_mature["V_sell"].to_numpy(dtype=float)
        val_vb = val_mature["V_buy"].to_numpy(dtype=float)
        val_vs = val_mature["V_sell"].to_numpy(dtype=float)

        def score_utility(parameters, Z, vb, vs):
            raw = np.clip(Z @ parameters[:-1] + float(parameters[-1]), -12, 12)
            weights = low + (high - low) / (1.0 + np.exp(-raw))
            return score_weights_against_value(
                weights, vb, vs, min_weight=low, neutral_weight=neutral, max_weight=high,
            )

        scored = [(score_utility(p, Z_fit, fit_vb, fit_vs), p) for p in candidates]
        best_score, best = max(scored, key=lambda pair: pair[0])
        for dimension in range(n + 1):
            for direction in (-0.4, 0.4):
                trial = best.copy()
                trial[dimension] = np.clip(trial[dimension] + direction, -3, 3)
                trial_score = score_utility(trial, Z_fit, fit_vb, fit_vs)
                scored.append((trial_score, trial))
                if trial_score > best_score:
                    best_score, best = trial_score, trial

        scored = [(value, p) for value, p in scored if math.isfinite(value)]
        finalists = [p for _, p in sorted(scored, key=lambda pair: pair[0], reverse=True)[:5]]
        if not any(np.array_equal(initial, p) for p in finalists):
            finalists.append(initial)
        validated = [(score_utility(p, Z_val, val_vb, val_vs), p) for p in finalists]
        validation_score, selected = max(validated, key=lambda pair: pair[0], default=(-math.inf, initial))
        use_fixed = validation_score <= 1e-12
        train_score = score_utility(selected, Z_fit, fit_vb, fit_vs)
        if use_fixed:
            selected = initial

        fit_fixed = benchmark(fit_features, fit_prices, fit_schedule)
        val_fixed = benchmark(validation, validation_prices, validation_schedule)
        fit_stats = fit_fixed if use_fixed else evaluate(selected, fit_features, fit_prices, fit_schedule, annualize=True)
        val_stats = val_fixed if use_fixed else evaluate(selected, validation, validation_prices, validation_schedule, annualize=True)
        policy.update(
            coef=selected[:-1].tolist(),
            intercept=float(selected[-1]),
            status="fixed_dca_fallback" if use_fixed else "optimized",
            execution_mode="fixed_dca" if use_fixed else "active",
            audit={
                "train_start": str(fit_features.index[0].date()),
                "train_end": str(train_end_date.date()),
                "train_price_end": str(fit_features.index[-1].date()),
                "validation_start": str(validation.index[0].date()),
                "validation_end": str(val_end_date.date()),
                "validation_price_end": str(validation.index[-1].date()),
                "purge_days": purge_days,
                "train_mature_days": int(len(fit_mature)),
                "validation_mature_days": int(len(val_mature)),
                "train_utility": 0.0 if use_fixed else float(train_score),
                "validation_utility": 0.0 if use_fixed else float(validation_score),
                "objective_params": dict(obj),
                "train_xirr": fit_stats["xirr"],
                "validation_xirr": val_stats["xirr"],
                "candidate_count": len(candidates) + 2 * (n + 1),
                "validation_candidates": len(finalists),
                "ranking": policy["objective"],
            },
        )
        for prefix, stats, fixed in (("train", fit_stats, fit_fixed), ("validation", val_stats, val_fixed)):
            policy["audit"].update({
                f"{prefix}_max_drawdown": stats["max_drawdown"],
                f"{prefix}_fixed_max_drawdown": fixed["max_drawdown"],
                f"{prefix}_excess_wealth": stats["final_wealth"] - fixed["final_wealth"],
            })
        return policy

    policy["mean"] = fit_features.mean().tolist()
    policy["scale"] = fit_features.std(ddof=0).replace(0, 1).tolist()
    scored = [(evaluate(p, fit_features, fit_prices, fit_schedule)["final_wealth"], p) for p in candidates]
    best_score, best = max(scored, key=lambda pair: pair[0])
    for dimension in range(n + 1):
        for direction in (-0.4, 0.4):
            trial = best.copy()
            trial[dimension] = np.clip(trial[dimension] + direction, -3, 3)
            trial_score = evaluate(trial, fit_features, fit_prices, fit_schedule)["final_wealth"]
            scored.append((trial_score, trial))
            if trial_score > best_score:
                best_score, best = trial_score, trial

    finalists = [p for _, p in sorted(scored, key=lambda pair: pair[0], reverse=True)[:5]]
    finalists.append(initial)
    validated = [(evaluate(p, validation, validation_prices, validation_schedule)["final_wealth"], p)
                 for p in finalists]
    _, selected = max(validated, key=lambda pair: pair[0], default=(-math.inf, initial))
    fit_stats = evaluate(selected, fit_features, fit_prices, fit_schedule, annualize=True)
    val_stats = evaluate(selected, validation, validation_prices, validation_schedule, annualize=True)
    policy.update(
        coef=selected[:-1].tolist(),
        intercept=float(selected[-1]),
        status="optimized",
        execution_mode="active",
        audit={
            "train_start": str(fit_features.index[0].date()),
            "train_end": str(fit_features.index[-1].date()),
            "validation_start": str(validation.index[0].date()),
            "validation_end": str(validation.index[-1].date()),
            "train_xirr": fit_stats["xirr"],
            "validation_xirr": val_stats["xirr"],
            "candidate_count": len(candidates) + 2 * (n + 1),
            "validation_candidates": len(finalists),
            "ranking": policy["objective"],
        },
    )
    return policy