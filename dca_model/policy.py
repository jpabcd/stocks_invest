"""比较回撤约束与纯 XIRR 选参的低维渐进仓位策略。"""

import math

import numpy as np
import pandas as pd

from .portfolio import execution_schedule, simulate


CONSTRAINED_OBJECTIVE = "maximize_wealth_under_fixed_dca_drawdown"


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

    同一窗口内所有候选均为 1 元/交易日 相同外部入金流，XIRR 与期末财富严格同序，
    回撤约束策略按超额对数财富选优，纯 XIRR 对照仍按等价的期末财富排序。
    """
    settings = config["execution"]
    wf = config["walk_forward"]
    features = dataset["features"]
    valid = dataset["eligible"] & (features.index < pd.Timestamp(cutoff))
    features = features.loc[valid]
    if features.empty:
        raise ValueError("数据不足，无法训练策略")
    low, high = settings["min_weight"], settings["max_weight"]
    ratio = float(np.clip((settings["neutral_weight"] - low) / (high - low), 0.01, 0.99))
    intercept = math.log(ratio / (1.0 - ratio))
    policy = {
        "objective": CONSTRAINED_OBJECTIVE if constrained else "maximize_xirr",
        "columns": list(features.columns),
        "mean": [0.0] * features.shape[1],
        "scale": [1.0] * features.shape[1],
        "coef": [0.0] * features.shape[1],
        "intercept": intercept,
        "min_weight": low,
        "neutral_weight": settings["neutral_weight"],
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
        or (fit_features.index[-1] - fit_features.index[0]).days < 365
        or (validation.index[-1] - validation.index[0]).days < 365
    ):
        return policy

    policy["mean"] = fit_features.mean().tolist()
    policy["scale"] = fit_features.std(ddof=0).replace(0, 1).tolist()
    fit_prices = dataset["prices"].loc[fit_features.index[0]:fit_features.index[-1]]
    validation_prices = dataset["prices"].loc[validation.index[0]:validation.index[-1]]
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

    def score(stats, fixed):
        wealth = stats["final_wealth"]
        if not constrained:
            return wealth
        if stats["max_drawdown"] > fixed["max_drawdown"] + 1e-12:
            return -math.inf
        return math.log(wealth / fixed["final_wealth"])

    fit_fixed = benchmark(fit_features, fit_prices, fit_schedule) if constrained else None
    val_fixed = benchmark(validation, validation_prices, validation_schedule) if constrained else None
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

    scored = [(score(evaluate(p, fit_features, fit_prices, fit_schedule), fit_fixed), p) for p in candidates]
    best_score, best = max(scored, key=lambda pair: pair[0])
    for dimension in range(n + 1):
        for direction in (-0.4, 0.4):
            trial = best.copy()
            trial[dimension] = np.clip(trial[dimension] + direction, -3, 3)
            trial_score = score(evaluate(trial, fit_features, fit_prices, fit_schedule), fit_fixed)
            scored.append((trial_score, trial))
            if trial_score > best_score:
                best_score, best = trial_score, trial

    if constrained:
        scored = [(value, p) for value, p in scored if math.isfinite(value)]
    finalists = [p for _, p in sorted(scored, key=lambda pair: pair[0], reverse=True)[:5]]
    if not constrained or any(np.array_equal(initial, p) for _, p in scored):
        finalists.append(initial)
    validated = [(score(evaluate(p, validation, validation_prices, validation_schedule), val_fixed), p)
                 for p in finalists]
    validation_score, selected = max(validated, key=lambda pair: pair[0], default=(-math.inf, initial))
    use_fixed = constrained and validation_score <= 1e-12
    fit_stats = fit_fixed if use_fixed else evaluate(selected, fit_features, fit_prices, fit_schedule, annualize=True)
    val_stats = val_fixed if use_fixed else evaluate(selected, validation, validation_prices, validation_schedule, annualize=True)
    if use_fixed:
        selected = initial
    policy.update(
        coef=selected[:-1].tolist(),
        intercept=float(selected[-1]),
        status="fixed_dca_fallback" if use_fixed else "optimized",
        execution_mode="fixed_dca" if use_fixed else "active",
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
    if constrained:
        for prefix, stats, fixed in (("train", fit_stats, fit_fixed), ("validation", val_stats, val_fixed)):
            policy["audit"].update({
                f"{prefix}_max_drawdown": stats["max_drawdown"],
                f"{prefix}_fixed_max_drawdown": fixed["max_drawdown"],
                f"{prefix}_excess_wealth": stats["final_wealth"] - fixed["final_wealth"],
            })
    return policy