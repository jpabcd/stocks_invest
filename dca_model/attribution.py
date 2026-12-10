"""样本外决策日志：仅跳过当期交易，后续沿用同一因果信号和执行约束。"""

import numpy as np
import pandas as pd

from .portfolio import execution_schedule, funding_schedule, order, simulate


NOTES = [
    "事后反事实诊断，不是当前决策的预期收益或正确概率；结果不参与本次策略选参。",
    "对照只取消当期买卖及其手续费，保留当期入金；后续使用相同滚动样本外信号、入金日和执行约束，金额按分支账户重新计算。",
    "1/3/6/12个月按自然月计算，到期后首个实际价格日评价；未到期不填0、不使用最后价格冒充到期结果。",
    "增益=执行建议账户财富−跳过当期交易账户财富；增益率分母为当期入金后、交易前账户资产，不是年化收益。",
    "正增益比例仅统计已到期BUY/SELL，HOLD不计入；评价窗口重叠、样本相关，不能把各次增益相加当作可实现利润。",
    "对照是次日收盘成交代理和共同外生价格路径，不包含市场冲击、真实税费与历史数据修订影响。",
]


def _statistics(frame):
    matured = frame.loc[frame["status"].eq("matured")]
    delta = matured["incremental_wealth"]
    return {"matured": len(matured), "pending": int(frame["status"].eq("pending").sum()),
            "positive_rate": float(delta.gt(1e-8).mean()) if len(delta) else None,
            "mean_incremental_wealth": float(delta.mean()) if len(delta) else None,
            "median_incremental_wealth": float(delta.median()) if len(delta) else None,
            "mean_incremental_return": float(matured["incremental_return"].mean()) if len(delta) else None}


def explain_decisions(log, curve, settings):
    """从实际已保存账户重建当时订单原因；旧模型也可解释，不改变历史金额或未来结果。"""
    result = log.copy()
    audit = {}
    targets = log.drop_duplicates("decision_date").set_index("decision_date")["target_weight"].to_dict()
    for date in log["decision_date"].unique():
        row = curve.loc[pd.Timestamp(date)]
        amount, fee = float(row["amount"]), float(row["fee"])
        cash = max(0., float(row["cash"]) + amount + fee)
        equity = max(0., float(row["equity"]) - amount)
        target = float(targets[date])
        trade = order(cash, equity, target, settings)
        # 解释必须吻合已成交记录；不吻合时标记无法复原，不编造交易原因。
        matches = abs(trade["amount"] - amount) <= 1e-8 * max(1., abs(amount))
        audit[date] = {"injection": float(row["injection"]), "cash_before": cash,
                       "equity_before": equity, "current_weight": equity / (cash + equity) if cash + equity else 0.,
                       "requested_amount": trade["requested_amount"], "deadband_threshold": trade["deadband_threshold"],
                       "execution_reason": trade["reason"] if matches else "unavailable"}
    for key in ("injection", "cash_before", "equity_before", "current_weight", "requested_amount", "deadband_threshold", "execution_reason"):
        result[key] = result["decision_date"].map({date: values[key] for date, values in audit.items()})
    return result


def evaluate_decisions(prices, signals, settings, cash_annual_rate, curve=None, horizons=(1, 3, 6, 12)):
    """逐期OOS交易与不交易对照；不改变模型、不挑选最有利的未来期限。

    后续信号是各历史时点当时训练可得的OOS序列，不是用最终模型回填过去。
    两条路径只在起始交易不同，之后相同规则但订单会因账户状态不同而分化。
    返回长表（含HOLD与待到期项）及可JSON持久化的汇总。
    """
    horizons = tuple(horizons)
    if not horizons or len(set(horizons)) != len(horizons) or any(type(h) is not int or not 1 <= h <= 120 for h in horizons):
        raise ValueError("评估期限必须为不重复的1至120个自然月")
    prices = prices.sort_index()
    if prices.empty or prices.index.has_duplicates or not np.isfinite(prices).all() or prices.le(0).any():
        raise ValueError("评估价格必须为非空、唯一日期的正有限序列")
    if curve is None:
        curve, _ = simulate(prices, signals, settings, cash_annual_rate)
    if not curve.index.equals(prices.index):
        raise ValueError("决策评估要求完整且同日期的账户路径")
    schedule = execution_schedule(prices, signals.index, settings)
    funding = funding_schedule(prices, settings, schedule)
    dates = prices.index
    price_values = prices.to_numpy(dtype=float)
    signal_values = signals.to_dict()
    future_events = set(schedule) | funding
    rows = []
    for position, signal_date in schedule.items():
        date = dates[position]
        actual = curve.iloc[position]
        amount, fee = float(actual["amount"]), float(actual["fee"])
        # 撤销当期交易，但绝不撤销当期外部入金；手续费也应一并撤销。
        before = float(actual["wealth"]) + fee
        cash = float(actual["cash"]) + amount + fee
        equity_before = float(actual["equity"]) - amount
        # (amount / price) * price可能比amount小一个ULP；只消除撤单重建的舍入噪声。
        tolerance = 64 * np.finfo(float).eps * max(before, 1.)
        if min(cash, equity_before) < -tolerance:
            raise ValueError("撤销当期交易后账户出现实质负资金，请检查原账户路径")
        cash = max(0., cash)
        shares = max(0., equity_before) / float(price_values[position])
        due = {h: date + pd.DateOffset(months=h) for h in horizons}
        endpoints = {h: int(dates.searchsorted(d)) for h, d in due.items()}
        available = {end for end in endpoints.values() if end < len(dates)}
        branch_values = {}
        last = max(available, default=position)
        events = sorted(available | {i for i in future_events if position < i <= last})
        previous_date = date
        for i in events:
            cash *= (1 + cash_annual_rate) ** ((dates[i] - previous_date).days / 365.25)
            equity = shares * float(price_values[i])
            if i in funding:
                cash += settings["base"]
            if i in schedule:
                trade = order(cash, equity, float(signal_values[schedule[i]]), settings)
                shares += trade["amount"] / float(price_values[i])
                cash -= trade["amount"] + trade["fee"]
            branch_values[i] = cash + shares * float(prices.iloc[i])
            previous_date = dates[i]
        for h in horizons:
            end = endpoints[h]
            matured = end < len(dates)
            observed = float(curve["wealth"].iloc[end]) if matured else None
            alternative = float(branch_values[end]) if matured else None
            delta = observed - alternative if matured else None
            if delta is not None and abs(delta) < 1e-8:
                delta = 0.0
            rows.append({"decision_date": str(date.date()), "signal_date": str(signal_date.date()),
                         "action": "BUY" if amount > 0 else "SELL" if amount < 0 else "HOLD",
                         "amount": amount, "fee": fee, "account_before": before,
                         "target_weight": float(signals.loc[signal_date]), "horizon_months": h,
                         "due_date": str(due[h].date()), "status": "matured" if matured else "pending",
                         "evaluation_date": str(dates[end].date()) if matured else None,
                         "actual_wealth": observed, "counterfactual_wealth": alternative,
                         "incremental_wealth": delta,
                         "incremental_return": delta / before if matured and before > 0 else None})
    columns = ["decision_date", "signal_date", "action", "amount", "fee", "account_before", "target_weight",
               "horizon_months", "due_date", "status", "evaluation_date", "actual_wealth",
               "counterfactual_wealth", "incremental_wealth", "incremental_return"]
    log = pd.DataFrame(rows, columns=columns)
    traded = log.loc[log["action"].ne("HOLD")]
    summary = {"schema_version": 1, "benchmark": "skip_current_trade_same_continuation",
               "as_of": str(dates[-1].date()), "decision_count": len(schedule),
               "trade_count": int(traded["decision_date"].nunique()),
               "hold_count": int(log.loc[log["action"].eq("HOLD"), "decision_date"].nunique()),
               "notes": NOTES, "horizons": []}
    for h in horizons:
        sample = traded.loc[traded["horizon_months"].eq(h)]
        summary["horizons"].append({"months": h, **_statistics(sample),
                                     "buy": _statistics(sample.loc[sample["action"].eq("BUY")]),
                                     "sell": _statistics(sample.loc[sample["action"].eq("SELL")])})
    return explain_decisions(log, curve, settings), summary