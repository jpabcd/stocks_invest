"""猪周期人为规则与独立的滚动参数筛选。"""

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from .portfolio import simulate_cycle


@dataclass(frozen=True)
class HumanParams:
    low: float = .25
    high: float = .75
    weeks: int = 4
    buy_recovery: float = 2.
    sell_rising: float = .4
    sell_falling: float = .8


DEFAULT = HumanParams()
NEARBY = {
    "low": (.20, .30), "high": (.70, .80), "weeks": (2, 8),
    "buy_recovery": (1.6, 1.8), "sell_rising": (.2, .6), "sell_falling": (.6, 1.),
}
CANDIDATES = (DEFAULT, *(replace(DEFAULT, **{key: value}) for key, values in NEARBY.items() for value in values))
MOMENTUM_WEEKS = tuple(sorted({p.weeks for p in CANDIDATES}))


def human_multiple(rank, change, params=DEFAULT):
    return pd.Series(np.select(
        [rank.isna() | change.isna(), (rank <= params.low) & (change < 0), rank <= params.low,
         (rank >= params.high) & (change > 0), rank >= params.high],
        [np.nan, 1.2, params.buy_recovery, -params.sell_rising, -params.sell_falling], default=1.,
    ), index=rank.index)


def human_signals(inputs, params):
    return human_multiple(inputs["rank"], inputs[f"change_{params.weeks}"], params).where(inputs["cycle_ready"])


def select_human(prices, inputs, settings):
    """只接收切好的内层历史，以三个不重叠子区间比较固定候选池。"""
    windows = np.array_split(np.arange(1, len(prices)), 3)
    if any(len(part) == 0 for part in windows):
        raise ValueError("人为规则选参需要三个有交易日的窗口")
    windows = [prices.index[part] for part in windows]
    outcomes = {}
    for params in CANDIDATES:
        signals = human_signals(inputs, params)
        outcomes[params] = [
            simulate_cycle(prices, window, signals.fillna(0.), settings, record=False, annualize=False)[1]
            for window in windows
        ]
    base = outcomes[DEFAULT]
    stats = {}
    for params, rows in outcomes.items():
        gains = np.array([r["total_return"] - b["total_return"] for r, b in zip(rows, base)])
        stats[params] = {
            "median_excess_return": float(np.median(gains)),
            "window_wins": int(np.count_nonzero(gains > 1e-12)),
            "median_drawdown_delta": float(np.median([r["max_drawdown"] - b["max_drawdown"] for r, b in zip(rows, base)])),
            "fees": sum(r["fees"] for r in rows),
        }
    evaluated = {}
    for params, row in stats.items():
        current = asdict(params)
        neighbors = [other for other in CANDIDATES if sum(v != current[k] for k, v in asdict(other).items()) <= 1]
        evaluated[params] = {**row, "neighborhood_median": float(np.median([stats[n]["median_excess_return"] for n in neighbors]))}
    eligible = [p for p, r in evaluated.items() if r["window_wins"] >= 2 and r["median_drawdown_delta"] <= 1e-12
                and r["neighborhood_median"] > 1e-12]
    selected = max(eligible, key=lambda p: (evaluated[p]["neighborhood_median"], evaluated[p]["median_excess_return"],
                                            -evaluated[p]["median_drawdown_delta"], -evaluated[p]["fees"]),
                   default=DEFAULT)
    return selected, {
        "selected": asdict(selected),
        "status": "default_fallback" if selected == DEFAULT else "tuned",
        "windows": [{"start": str(w[0].date()), "end": str(w[-1].date())} for w in windows],
        "candidates": [{"params": asdict(p), **r} for p, r in evaluated.items()],
    }
