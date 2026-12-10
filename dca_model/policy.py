"""直接以定投XIRR优化的低维渐进仓位策略，不以收益预测RMSE挑选策略。"""

import math

import numpy as np
import pandas as pd

from .portfolio import execution_schedule, simulate


def policy_weights(policy, features):
    values = features.loc[:, policy["columns"]].to_numpy(dtype=float)
    z = np.clip((values - np.asarray(policy["mean"])) / np.asarray(policy["scale"]), -3, 3)
    scores = np.clip(z @ np.asarray(policy["coef"]) + policy["intercept"], -12, 12)
    weights = policy["min_weight"] + (policy["max_weight"] - policy["min_weight"]) / (1 + np.exp(-scores))
    return pd.Series(weights, index=features.index, dtype=float)


def fit_policy(dataset, config, cutoff):
    """全部价格严格早于cutoff；先训练搜索，再在过去的独立尾部区间选择。

    同一窗口所有候选的外部入金日期和金额完全相同，XIRR与期末财富严格同序，
    因此候选排序使用等价的期末财富，避免数千次求根；最终仍保存实际XIRR。
    未使用外层样本外行情选择参数，也不承诺找到全局最优解。
    """
    settings = config["execution"]
    features = dataset["features"]
    valid = dataset["eligible"] & (features.index < pd.Timestamp(cutoff))
    features = features.loc[valid]
    if features.empty:
        raise ValueError("数据不足，无法训练策略")
    low, high = settings.get("min_weight", 0.1), settings["max_weight"]
    ratio = float(np.clip((settings["neutral_weight"] - low) / (high - low), .01, .99))
    intercept = math.log(ratio / (1 - ratio))
    policy = {"objective": "maximize_xirr", "columns": list(features.columns),
              "mean": [0.0] * features.shape[1], "scale": [1.0] * features.shape[1],
              "coef": [0.0] * features.shape[1], "intercept": intercept,
              "min_weight": low, "max_weight": high,
              "status": "insufficient_history", "audit": {"available_end": str(features.index[-1].date())}}
    # 训练和策略选择至少各一年，避免靠极短窗口放大年化；小样本折明确退回中性分批。
    split = features.index[-1] - pd.Timedelta(days=380)
    fit_features = features.loc[features.index < split]
    validation = features.loc[features.index >= split]
    if fit_features.empty or (fit_features.index[-1] - fit_features.index[0]).days < 365 or (validation.index[-1] - validation.index[0]).days < 365:
        return policy
    policy["mean"] = fit_features.mean().tolist()
    policy["scale"] = fit_features.std(ddof=0).replace(0, 1).tolist()
    fit_prices = dataset["prices"].loc[fit_features.index[0]:fit_features.index[-1]]
    validation_prices = dataset["prices"].loc[validation.index[0]:validation.index[-1]]
    fit_schedule = execution_schedule(fit_prices, fit_features.index, settings)
    validation_schedule = execution_schedule(validation_prices, validation.index, settings)
    # 所有候选使用同一份预计算日历，确保不能通过挑入金日期提高XIRR。
    def evaluate(parameters, X, prices, schedule, annualize=False):
        candidate = {**policy, "coef": parameters[:-1].tolist(), "intercept": float(parameters[-1])}
        weights = policy_weights(candidate, X)
        _, stats = simulate(prices, weights, settings, config["cash_annual_rate"], record=False,
                            schedule=schedule, annualize=annualize)
        return stats

    n = fit_features.shape[1]
    initial = np.zeros(n + 1)
    initial[-1] = intercept
    rng = np.random.default_rng(42)
    candidates = [initial.copy()]
    for bias in (-1.5, 0.0, 1.5):
        parameters = initial.copy()
        parameters[-1] = bias
        candidates.append(parameters)
    for _ in range(config.get("policy_search_candidates", 48)):
        parameters = initial.copy()
        indices = rng.choice(n, size=min(n, 6), replace=False)
        parameters[indices] = rng.normal(0, 0.6, len(indices))
        parameters[-1] += float(rng.normal(0, 0.8))
        candidates.append(parameters)
    scored = [(evaluate(p, fit_features, fit_prices, fit_schedule)["final_wealth"], p) for p in candidates]
    best_score, best = max(scored, key=lambda pair: pair[0])
    # 有界坐标搜索继续优化同一训练XIRR；不在外层测试区间调参。
    for dimension in range(n + 1):
        for direction in (-0.4, 0.4):
            trial = best.copy()
            trial[dimension] = np.clip(trial[dimension] + direction, -3, 3)
            score = evaluate(trial, fit_features, fit_prices, fit_schedule)["final_wealth"]
            scored.append((score, trial))
            if score > best_score:
                best_score, best = score, trial
    # 只把训练排名前5及中性基线交给内层验证，不按外层表现反选。
    finalists = [p for _, p in sorted(scored, key=lambda pair: pair[0], reverse=True)[:5]] + [initial]
    selected = max(finalists, key=lambda p: evaluate(p, validation, validation_prices, validation_schedule)["final_wealth"])
    fit_stats = evaluate(selected, fit_features, fit_prices, fit_schedule, annualize=True)
    val_stats = evaluate(selected, validation, validation_prices, validation_schedule, annualize=True)
    policy.update(coef=selected[:-1].tolist(), intercept=float(selected[-1]), status="optimized",
                  audit={"train_start": str(fit_features.index[0].date()),
                         "train_end": str(fit_features.index[-1].date()),
                         "validation_start": str(validation.index[0].date()),
                         "validation_end": str(validation.index[-1].date()),
                         "train_xirr": fit_stats["xirr"], "validation_xirr": val_stats["xirr"],
                         "candidate_count": len(scored), "validation_candidates": len(finalists),
                         "ranking": "same_external_flows_terminal_wealth_equivalent_to_xirr"})
    return policy