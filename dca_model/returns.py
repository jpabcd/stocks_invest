"""外部入金与期末清算的资金加权年化收益；内部买卖不是外部现金流。"""

import math

import numpy as np
import pandas as pd


def funded_xirr(dates, contributions, terminal_wealth):
    """定投专用、单次符号变化的XIRR。无唯一有限根或无时间跨度时返回None。

    contributions是每个日期的非负外部入金；所有现金和卖出回款均留在账户。
    以log(1+r)求根，避免常见的[-0.9,1.5]区间漏根。
    """
    dates = pd.DatetimeIndex(dates)
    amounts = np.asarray(contributions, dtype=float)
    if len(dates) != len(amounts) or not len(dates) or not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError("XIRR需要日期匹配的非负有限入金")
    if not math.isfinite(terminal_wealth) or terminal_wealth < 0 or dates.hasnans or not dates.is_monotonic_increasing:
        raise ValueError("XIRR期末财富和日期无效")
    years = np.asarray((dates[-1] - dates).total_seconds(), dtype=float) / (365.25 * 86400)
    net_terminal = terminal_wealth - float(amounts[years == 0].sum())
    past = (years > 0) & (amounts > 0)
    if not past.any() or net_terminal < 0:
        return None
    if net_terminal == 0:
        return -1.0
    years, amounts = years[past], amounts[past]
    # 归一化为终值比例，不因本金数量级损害数值稳定性。
    weights = amounts / net_terminal

    def value(log_rate):
        with np.errstate(over="ignore"):
            return float(np.sum(weights * np.exp(np.clip(log_rate * years, -745, 700)))) - 1

    low, high = -64.0, 64.0
    if value(low) > 0 or value(high) < 0:
        return None
    for _ in range(70):
        mid = (low + high) / 2
        if value(mid) > 0:
            high = mid
        else:
            low = mid
    return math.expm1((low + high) / 2)