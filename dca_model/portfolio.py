"""资金守恒执行层。新模型base按目标交易日入金，旧模型保留按执行期语义。"""

import math

import numpy as np
import pandas as pd

from .returns import funded_xirr


def target_weight(prediction, scale, settings):
    return float(np.clip(settings["neutral_weight"] + settings["sensitivity"] * prediction / scale,
                         0, settings["max_weight"]))


def order(cash, equity, weight, settings, apply_deadband=True):
    if any(not math.isfinite(x) or x < 0 for x in (cash, equity)):
        raise ValueError("现金和持仓市值必须为非负有限数")
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("目标仓位必须位于[0,1]")
    total = cash + equity
    current_weight = equity / total if total else 0.0
    wanted = weight * total - equity
    continuous = settings.get("execution_mode", "target_weight") == "continuous_dca"
    threshold = settings["deadband"] * total
    # 持续定投：base是买入起点，偏离参考仓位才增减；不再被随总资产膨胀的死区清零。
    requested = settings["base"] * (1 + (weight - current_weight) / settings.get("dca_tilt_band", .05)) if continuous else wanted
    reason = "dca_buy" if continuous else "target_buy"
    if total == 0:
        amount = 0.0
        reason = "no_assets"
    elif not continuous and apply_deadband and abs(wanted) <= threshold:
        amount = 0.0
        reason = "within_deadband"
    else:
        limit = total * settings["max_trade_fraction"]
        fee_rate = settings["fee_rate"]
        buy_limit = min(limit, settings["base"] * settings.get("max_buy_base_multiple", 2.0),
                cash * settings.get("max_cash_buy_fraction", 0.25) / (1 + fee_rate))
        sell_limit = min(limit, settings["base"] * settings.get("max_sell_base_multiple", 1.0),
                 equity * settings.get("max_holding_sell_fraction", 0.1))
        if continuous:
            # 参考仓位不是硬上限；最大股票仓位仍是独立风险硬约束，连手续费一起计算。
            maximum = settings.get("max_weight", 1.)
            room = max(0., maximum * total - equity) / (1 + maximum * fee_rate)
            buy_limit = min(buy_limit, room)
            amount = float(max(-sell_limit, min(requested, buy_limit)))
            if abs(amount) < settings["base"] * 1e-12:
                amount = 0.0
            reason = ("dca_buy" if amount > 0 else "dca_sell" if amount < 0 else
                      "max_weight_limit" if requested > 0 and room == 0 else
                      "no_cash" if requested > 0 and cash == 0 else
                      "no_holdings" if requested < 0 and equity == 0 else "dca_balance")
        else:
            # 旧再平衡：计入手续费后也不越过目标仓位。旧模型语义不变。
            fee_adjusted = wanted / (1 + weight * fee_rate if wanted > 0 else 1 - weight * fee_rate)
            amount = float(max(-sell_limit, min(fee_adjusted, buy_limit)))
            reason = ("target_buy" if amount > 0 else "target_sell" if amount < 0 else
                      "no_cash" if requested > 0 else "no_holdings" if requested < 0 else "at_target")
    fee = abs(amount) * settings["fee_rate"]
    return {"amount": amount, "fee": fee, "alpha": amount / settings["base"] - 1,
            "action": "BUY" if amount > 0 else "SELL" if amount < 0 else "HOLD",
            "target_weight": weight, "unconstrained_amount": wanted,
            "current_weight": current_weight, "requested_amount": requested,
            "deadband_threshold": threshold if not continuous else 0.,
            "execution_mode": "continuous_dca" if continuous else "target_weight", "reason": reason}


def execution_schedule(prices, signal_dates, settings):
    """预计算真实交易位置；缩略优化与完整回测共用相同执行日。"""
    periods = prices.index.to_period({"daily": "D", "weekly": "W-FRI", "monthly": "M"}[settings["frequency"]])
    available = prices.index[:-1].isin(signal_dates)
    previous_period = None
    schedule = {}
    for i in range(1, len(prices)):
        if available[i - 1] and periods[i] != previous_period:
            schedule[i] = prices.index[i - 1]
            previous_period = periods[i]
    return schedule


def funding_schedule(prices, settings, schedule):
    """入金与交易日历分离；每日本金即使没有新信号也先留现金，不回填信号。"""
    return set(range(1, len(prices))) if settings.get("base_period") == "trading_day" else set(schedule)


def simulate(prices, signals, settings, cash_annual_rate, fixed=False, record=True, schedule=None, annualize=True):
    """前一交易日信号、下一交易日收盘价成交代理；所有策略同日入金。"""
    prices = prices.sort_index()
    cash = settings["initial_cash"]
    shares = settings["initial_equity"] / prices.iloc[0]
    initial = cash + settings["initial_equity"]
    contributions = initial
    previous_value = initial
    unit_nav = 1.0
    peak = 1.0
    history = []
    previous_date = prices.index[0]
    schedule = execution_schedule(prices, signals.index, settings) if schedule is None else schedule
    funding = funding_schedule(prices, settings, schedule)
    positions = range(len(prices)) if record else sorted({0, len(prices) - 1, *schedule, *funding})
    price_values, signal_values = prices.to_numpy(dtype=float), signals.to_dict()
    pending_base = 0.0
    for i in positions:
        date, price = prices.index[i], float(price_values[i])
        # 不对当天才注入的资金追溯计息。
        cash *= (1 + cash_annual_rate) ** ((date - previous_date).days / 365.25)
        equity = shares * price
        before_flow = cash + equity
        if previous_value > 0:
            unit_nav *= before_flow / previous_value
        # 只有前一日确有信号才能交易；避免把未来预测回填到无预测日。
        injection = settings["base"] if i in funding else 0.0
        cash += injection
        contributions += injection
        pending_base += injection
        trade = {"amount": 0.0, "fee": 0.0}
        if i in schedule:
            if fixed:
                amount = min(pending_base / (1 + settings["fee_rate"]), cash / (1 + settings["fee_rate"]))
                trade = {"amount": amount, "fee": amount * settings["fee_rate"]}
            else:
                weight = float(signal_values[schedule[i]])
                trade = order(cash, equity, weight, settings)
            pending_base = 0.0
            shares += trade["amount"] / price
            cash -= trade["amount"] + trade["fee"]
        value = cash + shares * price
        if before_flow + injection > 0:
            unit_nav *= value / (before_flow + injection)
        peak = max(peak, unit_nav)
        history.append({"date": date, "price": price, "cash": cash, "equity": shares * price,
                        "wealth": value, "contributions": contributions, "injection": injection,
                        "amount": trade["amount"], "fee": trade["fee"],
                        "unit_nav": unit_nav, "drawdown": unit_nav / peak - 1})
        previous_value, previous_date = value, date
    result = pd.DataFrame(history).set_index("date")
    result["profit"] = result["wealth"] - result["contributions"]
    result["cumulative_buy"] = result["amount"].clip(lower=0).cumsum()
    result["cumulative_sell"] = -result["amount"].clip(upper=0).cumsum()
    flows = result["injection"].to_numpy().copy()
    flows[0] += initial
    xirr = funded_xirr(result.index, flows, float(result["wealth"].iloc[-1])) if annualize else None
    funded = result.index[flows > 0]
    days = (result.index[-1] - funded[0]).days if len(funded) else 0
    span = (result.index[-1] - result.index[0]).days
    twr = float(math.expm1(math.log(unit_nav) * 365.25 / span)) if unit_nav > 0 and span > 0 else None
    returned = result if record else result.iloc[sorted({0, len(result) - 1})]
    return returned, {"final_wealth": float(result["wealth"].iloc[-1]),
                    "contributions": contributions,
                    "profit": float(result["wealth"].iloc[-1] - contributions),
                    "fees": float(result["fee"].sum()),
                    "traded_notional": float(result["amount"].abs().sum()),
                    "execution_periods": len(schedule), "funding_days": len(funding),
                    "xirr": xirr, "annualized_twr": twr, "annualization_days": days,
                    "annualization_note": "样本短于一年，年化值仅为数学换算" if days < 365 else None,
                    "max_drawdown_flow_adjusted": float(-result["drawdown"].min()) if record else None}