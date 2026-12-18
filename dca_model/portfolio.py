"""资金守恒执行层：统一 1 元/交易日 标准，持续定投＋仓位偏差调节。"""

import math

import numpy as np
import pandas as pd

from .config import DAILY_BASE
from .returns import funded_xirr


def _valid_nonneg(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def order(cash, equity, reference_weight, settings):
    """基于 1 元/交易日 标准计算当日买卖额（单位：元/天，数值即为当日定投倍数）。"""
    if not (_valid_nonneg(cash) and _valid_nonneg(equity)):
        raise ValueError("现金和持仓市值必须为非负有限数")
    if isinstance(reference_weight, bool) or not isinstance(reference_weight, (int, float)) or not math.isfinite(reference_weight) or not 0 <= reference_weight <= 1:
        raise ValueError("参考仓位必须位于 [0, 1]")

    cash = float(cash)
    equity = float(equity)
    reference_weight = float(reference_weight)
    total = cash + equity
    current_weight = equity / total if total > 0 else 0.0
    requested = DAILY_BASE * (1.0 + (reference_weight - current_weight) / settings["tilt_band"])

    if total == 0:
        amount = 0.0
        reason = "no_assets"
    else:
        fee_rate = settings["fee_rate"]
        trade_cap = total * settings["max_trade_fraction"]
        max_weight = settings["max_weight"]
        room = max(0.0, max_weight * total - equity) / (1.0 + max_weight * fee_rate)
        buy_limit = min(
            trade_cap,
            DAILY_BASE * settings["max_buy_multiple"],
            cash * settings["max_cash_buy_fraction"] / (1.0 + fee_rate),
            room,
        )
        sell_limit = min(
            trade_cap,
            DAILY_BASE * settings["max_sell_multiple"],
            equity * settings["max_holding_sell_fraction"],
        )
        amount = float(max(-sell_limit, min(requested, buy_limit)))
        if abs(amount) < DAILY_BASE * 1e-12:
            amount = 0.0
        reason = (
            "dca_buy" if amount > 0 else
            "dca_sell" if amount < 0 else
            "max_weight_limit" if requested > 0 and room == 0 else
            "no_cash" if requested > 0 and cash == 0 else
            "no_holdings" if requested < 0 and equity == 0 else
            "dca_balance"
        )

    fee = abs(amount) * settings["fee_rate"]
    return {
        "daily_base": DAILY_BASE,
        "amount": amount,
        "multiple": amount,
        "fee": fee,
        "action": "BUY" if amount > 0 else "SELL" if amount < 0 else "HOLD",
        "current_weight": current_weight,
        "reference_weight": reference_weight,
        "requested_amount": float(requested),
        "reason": reason,
    }


def execution_schedule(prices, signal_dates):
    """前一交易日有效信号在下一交易日收盘代理执行；无信号不回填。"""
    available = prices.index[:-1].isin(signal_dates)
    return {i: prices.index[i - 1] for i in range(1, len(prices)) if available[i - 1]}


def scheduled_order(cash, equity, reference_weight, settings, pending_base):
    if reference_weight is not None:
        return order(cash, equity, reference_weight, settings)
    if not (_valid_nonneg(cash) and _valid_nonneg(equity)):
        raise ValueError("现金和持仓市值必须为非负有限数")
    fee_rate = settings["fee_rate"]
    amount = min(pending_base, cash) / (1.0 + fee_rate)
    return {
        "daily_base": DAILY_BASE,
        "amount": amount,
        "multiple": amount / DAILY_BASE,
        "fee": amount * fee_rate,
        "action": "BUY" if amount > 0 else "HOLD",
        "current_weight": equity / (cash + equity) if cash + equity > 0 else 0.0,
        "reference_weight": None,
        "requested_amount": pending_base / (1.0 + fee_rate),
        "reason": "fixed_dca",
    }


def simulate(prices, signals, settings, fixed=False, record=True, schedule=None, annualize=True, *,
             fixed_signals=(), amount_signals=False, signed_research=False):
    """1 元/交易日 标准回测：首日为信号起点，第2个交易日起每日入金 1 元并按信号执行。"""
    if signed_research and (not amount_signals or fixed or len(fixed_signals)):
        raise ValueError("研究账本仅接受带符号的金额信号")
    prices = prices.sort_index()
    if prices.empty:
        raise ValueError("价格序列不能为空")

    cash_annual_rate = settings["cash_annual_rate"]
    schedule = execution_schedule(prices, signals.index) if schedule is None else schedule
    price_values = prices.to_numpy(dtype=float)
    signal_values = signals.to_dict()
    fixed_signals = frozenset(fixed_signals)

    cash = 0.0
    shares = 0.0
    contributions = 0.0
    previous_value = 0.0
    unit_nav = 1.0
    peak = 1.0
    max_drawdown = 0.0
    pending_base = 0.0
    cum_buy = 0.0
    cum_sell = 0.0
    total_fees = 0.0
    buy_days = 0
    sell_days = 0
    previous_date = prices.index[0]
    history = [] if record else None

    for i in range(len(prices)):
        date = prices.index[i]
        price = float(price_values[i])
        if cash > 0 and cash_annual_rate > 0:
            cash *= (1.0 + cash_annual_rate) ** ((date - previous_date).days / 365.25)
        equity = shares * price
        before_flow = cash + equity
        if signed_research and i > 1 and before_flow <= 0:
            unit_nav = 0.0
        elif previous_value > 0:
            unit_nav *= before_flow / previous_value

        injection = DAILY_BASE if i > 0 else 0.0
        cash += injection
        contributions += injection
        pending_base += injection

        amount = 0.0
        fee = 0.0
        requested = None
        ref_weight = np.nan
        reason = "signal_origin" if i == 0 else "no_signal"
        if i in schedule:
            if amount_signals and not fixed:
                requested = DAILY_BASE * float(signal_values[schedule[i]])
                rate = settings["fee_rate"]
                if not math.isfinite(requested) or not -DAILY_BASE <= requested <= 2 * DAILY_BASE:
                    raise ValueError("周期定投金额超出实验允许范围")
                amount = requested if signed_research else max(
                    -equity, min(requested, max(0.0, cash) / (1.0 + rate))
                )
                fee = abs(amount) * rate
                reason = "cycle_buy" if amount > 0 else "cycle_sell" if amount < 0 else "cycle_hold"
            else:
                weight = None if fixed or schedule[i] in fixed_signals else float(signal_values[schedule[i]])
                if weight is not None:
                    ref_weight = weight
                trade = scheduled_order(cash, equity, weight, settings, pending_base)
                amount, fee, reason = trade["amount"], trade["fee"], trade["reason"]
            pending_base = 0.0
            shares += amount / price
            cash -= amount + fee
            if amount > 0:
                cum_buy += amount
                buy_days += 1
            elif amount < 0:
                cum_sell -= amount
                sell_days += 1
            total_fees += fee

        final_equity = shares * price
        value = cash + final_equity
        if signed_research and i > 0 and value <= 0:
            unit_nav = 0.0
        elif before_flow + injection > 0:
            unit_nav *= value / (before_flow + injection)
        if unit_nav > peak:
            peak = unit_nav
        drawdown = unit_nav / peak - 1.0
        if -drawdown > max_drawdown:
            max_drawdown = -drawdown

        if record:
            history.append({
                "date": date,
                "price": price,
                "injection": injection,
                "contributions": contributions,
                "cash": cash,
                "equity": final_equity,
                "wealth": value,
                "profit": value - contributions,
                "actual_weight": final_equity / value if value > 0 else 0.0,
                "reference_weight": ref_weight,
                "amount": amount,
                "fee": fee,
                "cumulative_buy": cum_buy,
                "cumulative_sell": cum_sell,
                "unit_nav": unit_nav,
                "drawdown": drawdown,
                "reason": reason,
                **({"signal_date": schedule.get(i), "requested_amount": requested, "shares": shares}
                   if signed_research else {}),
            })
        previous_value = value
        previous_date = date

    final_equity = shares * float(price_values[-1])
    final_wealth = cash + final_equity
    profit = final_wealth - contributions
    funding_days = max(0, len(prices) - 1)
    flows = np.full(len(prices), DAILY_BASE, dtype=float)
    flows[0] = 0.0
    xirr = funded_xirr(prices.index, flows, final_wealth) if annualize and funding_days > 0 and final_wealth >= 0 else None
    days = (prices.index[-1] - prices.index[1]).days if len(prices) > 1 else 0
    twr = float(math.expm1(math.log(unit_nav) * 365.25 / days)) if unit_nav > 0 and days > 0 else None

    if record:
        returned = pd.DataFrame(history).set_index("date")
    else:
        returned = pd.DataFrame(
            [{"date": prices.index[0], "wealth": 0.0}, {"date": prices.index[-1], "wealth": final_wealth}]
        ).set_index("date")

    stats = {
        "daily_base": DAILY_BASE,
        "trading_days": len(prices),
        "funding_days": funding_days,
        "execution_days": len(schedule),
        "buy_days": buy_days,
        "sell_days": sell_days,
        "hold_days": len(schedule) - buy_days - sell_days,
        "contributions": float(contributions),
        "final_wealth": float(final_wealth),
        "final_cash": float(cash),
        "final_equity": float(final_equity),
        "final_weight": float(final_equity / final_wealth) if final_wealth > 0 else 0.0,
        "profit": float(profit),
        "total_return": float(profit / contributions) if contributions > 0 else None,
        "xirr": xirr,
        "annualized_twr": twr,
        "annualization_days": days,
        "annualization_note": "样本短于一年，年化值仅为数学换算" if days < 365 else None,
        "max_drawdown": float(max_drawdown),
        "cumulative_buy": float(cum_buy),
        "cumulative_sell": float(cum_sell),
        "traded_notional": float(cum_buy + cum_sell),
        "fees": float(total_fees),
    }
    return returned, stats


def simulate_cycle(prices, dates, signals, settings, *, record=True, annualize=True):
    """Restart at dates[0]; the preceding close is only a signal origin."""
    first = prices.index.get_loc(dates[0])
    if first == 0:
        raise ValueError("周期首个交易日需要前一交易日作为信号起点")
    window = prices.iloc[first - 1:prices.index.get_loc(dates[-1]) + 1]
    curve, stats = simulate(window, signals.loc[window.index[:-1]], settings,
                            record=record, annualize=annualize, amount_signals=True, signed_research=True)
    stats["trading_days"] -= 1
    return curve.iloc[1:], stats