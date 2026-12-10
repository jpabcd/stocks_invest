"""数据整理/指标层：一次计算，供导出、静态图和交互区共同消费。"""

from dataclasses import dataclass

import pandas as pd

from .analytics import (hog_corn_futures_ratio, hog_futures_corn_ratio,
                        hog_grain_ratio, hog_in_grain_ratio, hog_local_grain_ratio,
                        hog_weekly_daily, hog_weekly_corn_futures_ratio_daily,
                        price_levels, relative_price, spreads)


@dataclass
class ResearchDataset:
    sources: dict[str, pd.DataFrame]
    indicators: dict[str, pd.DataFrame]
    curves: dict[str, pd.Series]


def prepare_dataset(frames: dict[str, pd.DataFrame] | ResearchDataset) -> ResearchDataset:
    if isinstance(frames, ResearchDataset):
        return frames
    indicators = {"raw_prices": price_levels(frames), "relative_price": relative_price(frames),
                  "spreads": spreads(frames), "hog_grain_ratio": hog_grain_ratio(frames),
                  "hog_in_grain_ratio": hog_in_grain_ratio(frames),
                  "hog_local_grain_ratio": hog_local_grain_ratio(frames),
                  "hog_corn_futures_ratio": hog_corn_futures_ratio(frames),
                  "hog_futures_corn_ratio": hog_futures_corn_ratio(frames),
                  "hog_weekly_daily": hog_weekly_daily(frames),
                  "hog_weekly_corn_futures_ratio_daily": hog_weekly_corn_futures_ratio_daily(frames)}
    curves = {key: data.set_index("date")["value"].copy()
              for key, data in frames.items() if not data.empty}
    for name in ["relative_price", "spreads", "hog_grain_ratio", "hog_in_grain_ratio", "hog_local_grain_ratio",
                 "hog_corn_futures_ratio", "hog_futures_corn_ratio",
                 "hog_weekly_daily", "hog_weekly_corn_futures_ratio_daily"]:
        curves.update({key: indicators[name][key].dropna() for key in indicators[name]})
    return ResearchDataset(frames, indicators, curves)