"""仅在同日真实观测上计算研究指标，禁止隐式填值。"""

import pandas as pd


def aligned(frames: dict[str, pd.DataFrame], keys: list[str]) -> pd.DataFrame:
    parts = [frames[key].set_index("date")["value"].rename(key)
             for key in keys if key in frames and not frames[key].empty]
    return pd.concat(parts, axis=1, join="inner").sort_index() if parts else pd.DataFrame()


def price_levels(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """保留各价格序列原值及完整日期范围，缺失日期不填充。"""
    parts = [frames[key].set_index("date")["value"].rename(key)
             for key in ["livestock", "csi300", "treasury_price"]
             if key in frames and not frames[key].empty]
    data = pd.concat(parts, axis=1, join="outer").sort_index() if parts else pd.DataFrame()
    data.index.name = "date"
    return data


def spreads(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """主股债利差=1/PE(TTM)−10年国债收益率，先统一为小数，再导出百分点。"""
    result = pd.DataFrame()
    for key, output in [("csi_pe", "earnings_spread_pp"),
                        ("csi_dividend", "dividend_spread_pp")]:
        if key not in frames or "treasury_yield" not in frames:
            continue
        data = aligned(frames, [key, "treasury_yield"]).dropna()
        if key == "csi_pe":
            data = data.loc[data[key] > 0]
            earnings_yield = 1 / data[key]
            # 源站收益率2.0表示2%，必须先转为0.02，不能直接与1/PE相减。
            treasury_yield_decimal = data["treasury_yield"] / 100
            spread_decimal = earnings_yield - treasury_yield_decimal
            value = spread_decimal * 100  # 输出列后缀_pp表示百分点，保留既有图表/CSV单位。
        else:
            value = data[key] - data["treasury_yield"]
        result = result.join(value.rename(output), how="outer")
    result.index.name = "date"
    return result.sort_index()


def relative_price(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if not {"livestock", "csi300"}.issubset(frames):
        return pd.DataFrame()
    data = aligned(frames, ["livestock", "csi300"]).dropna()
    if data.empty:
        return pd.DataFrame()
    ratio = data["livestock"] / data["csi300"]
    return ratio.rename("relative_price").to_frame()