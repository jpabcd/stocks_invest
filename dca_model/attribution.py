"""样本外决策延迟评估：基于 1 元/交易日 标准，仅跳过当期交易对比后续分支财富。"""

import numpy as np
import pandas as pd

from .config import DAILY_BASE
from .portfolio import execution_schedule, scheduled_order, simulate


NOTES = [
    "事后反事实诊断，不是当前决策的预期收益或正确概率；结果不参与本次策略选参。",
    "对照只取消当期买卖及其手续费，保留当日 1 元入金；后续使用相同滚动样本外信号、每日 1 元入金和执行约束，金额按分支账户重算。",
    "1/3/6/12 个月按自然月计算，到期后首个实际价格日评价；未到期不填 0、不使用最后价格冒充到期结果。",
    "增益 = 执行建议账户财富 − 跳过当期交易账户财富（单位：元，基于 1 元/天 标准）；增益率分母为当期入金后、交易前账户资产，不是年化收益。",
    "正增益比例仅统计已到期 BUY/SELL，HOLD 不计入；评价窗口重叠、样本相关，不能把各次增益相加当作可实现利润。",
]


def _statistics(frame):
    matured = frame.loc[frame["status"].eq("matured")]
    delta = matured["incremental_wealth"]
    return {
        "matured": len(matured),
        "pending": int(frame["status"].eq("pending").sum()),
        "positive_rate": float(delta.gt(1e-8).mean()) if len(delta) else None,
        "mean_incremental_wealth": float(delta.mean()) if len(delta) else None,
        "median_incremental_wealth": float(delta.median()) if len(delta) else None,
        "mean_incremental_return": float(matured["incremental_return"].mean()) if len(delta) else None,
    }


def evaluate_decisions(prices, signals, settings, curve=None, horizons=(1, 3, 6, 12), *, fixed_signals=()):
    """逐期 OOS 交易与不交易对照；不改变模型、不挑选最有利的未来期限。"""
    horizons = tuple(horizons)
    if not horizons or len(set(horizons)) != len(horizons) or any(type(h) is not int or not 1 <= h <= 120 for h in horizons):
        raise ValueError("评估期限必须为不重复的 1 至 120 个自然月")
    prices = prices.sort_index()
    if prices.empty or prices.index.has_duplicates or not np.isfinite(prices).all() or prices.le(0).any():
        raise ValueError("评估价格必须为非空、唯一日期的正有限序列")
    fixed_signals = frozenset(fixed_signals)
    if curve is None:
        curve, _ = simulate(prices, signals, settings, fixed_signals=fixed_signals)
    if not curve.index.equals(prices.index):
        raise ValueError("决策评估要求完整且同日期的账户路径")

    cash_annual_rate = settings["cash_annual_rate"]
    schedule = execution_schedule(prices, signals.index)
    dates = prices.index
    price_values = prices.to_numpy(dtype=float)
    signal_values = signals.to_dict()
    rows = []

    def weight(signal_date):
        return None if signal_date in fixed_signals else float(signal_values[signal_date])

    previous_position = 0
    for position, signal_date in schedule.items():
        date = dates[position]
        actual = curve.iloc[position]
        amount, fee = float(actual["amount"]), float(actual["fee"])
        before = float(actual["wealth"]) + fee
        cash_before = float(actual["cash"]) + amount + fee
        equity_before = float(actual["equity"]) - amount
        tolerance = 64 * np.finfo(float).eps * max(before, 1.0)
        if min(cash_before, equity_before) < -tolerance:
            raise ValueError("撤销当期交易后账户出现实质负资金，请检查原账户路径")

        cash = max(0.0, cash_before)
        equity_clean = max(0.0, equity_before)
        shares = equity_clean / float(price_values[position])
        ref_weight = weight(signal_date)
        reconstructed = scheduled_order(cash, equity_clean, ref_weight, settings, (position - previous_position) * DAILY_BASE)
        previous_position = position

        due = {h: date + pd.DateOffset(months=h) for h in horizons}
        endpoints = {h: int(dates.searchsorted(d)) for h, d in due.items()}
        available = {end for end in endpoints.values() if end < len(dates)}
        last = max(available, default=position)
        branch_values = {}
        previous_date = date
        pending_base = 0.0

        for i in range(position + 1, last + 1):
            price_i = float(price_values[i])
            if cash > 0 and cash_annual_rate > 0:
                cash *= (1.0 + cash_annual_rate) ** ((dates[i] - previous_date).days / 365.25)
            equity_i = shares * price_i
            cash += DAILY_BASE
            pending_base += DAILY_BASE
            if i in schedule:
                trade = scheduled_order(cash, equity_i, weight(schedule[i]), settings, pending_base)
                pending_base = 0.0
                shares += trade["amount"] / price_i
                cash -= trade["amount"] + trade["fee"]
            if i in available:
                branch_values[i] = cash + shares * price_i
            previous_date = dates[i]

        for h in horizons:
            end = endpoints[h]
            matured = end < len(dates)
            observed = float(curve["wealth"].iloc[end]) if matured else None
            alternative = float(branch_values[end]) if matured else None
            delta = observed - alternative if matured else None
            if delta is not None and abs(delta) < 1e-8:
                delta = 0.0
            rows.append({
                "decision_date": str(date.date()),
                "signal_date": str(signal_date.date()),
                "injection": float(actual["injection"]),
                "account_before": before,
                "cash_before": cash,
                "equity_before": equity_clean,
                "current_weight": reconstructed["current_weight"],
                "reference_weight": ref_weight,
                "requested_amount": reconstructed["requested_amount"],
                "action": "BUY" if amount > 0 else "SELL" if amount < 0 else "HOLD",
                "amount": amount,
                "fee": fee,
                "execution_reason": str(actual["reason"]),
                "horizon_months": h,
                "due_date": str(due[h].date()),
                "status": "matured" if matured else "pending",
                "evaluation_date": str(dates[end].date()) if matured else None,
                "actual_wealth": observed,
                "counterfactual_wealth": alternative,
                "incremental_wealth": delta,
                "incremental_return": delta / before if matured and before > 0 else None,
            })

    columns = [
        "decision_date", "signal_date", "injection", "account_before", "cash_before", "equity_before",
        "current_weight", "reference_weight", "requested_amount", "action", "amount", "fee",
        "execution_reason", "horizon_months", "due_date", "status", "evaluation_date",
        "actual_wealth", "counterfactual_wealth", "incremental_wealth", "incremental_return",
    ]
    log = pd.DataFrame(rows, columns=columns)
    traded = log.loc[log["action"].ne("HOLD")]
    summary = {
        "schema_version": 2,
        "daily_base": DAILY_BASE,
        "benchmark": "skip_current_trade_same_continuation",
        "as_of": str(dates[-1].date()),
        "decision_count": len(schedule),
        "trade_count": int(traded["decision_date"].nunique()),
        "hold_count": int(log.loc[log["action"].eq("HOLD"), "decision_date"].nunique()),
        "notes": NOTES,
        "horizons": [],
    }
    for h in horizons:
        sample = traded.loc[traded["horizon_months"].eq(h)]
        summary["horizons"].append({
            "months": h,
            **_statistics(sample),
            "buy": _statistics(sample.loc[sample["action"].eq("BUY")]),
            "sell": _statistics(sample.loc[sample["action"].eq("SELL")]),
        })
    return log, summary