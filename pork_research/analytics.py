"""研究指标与低频序列线性插值计算层，保留真实观测，提供显式日频衍生。"""

import pandas as pd


def linear_interpolate_daily(frame: pd.DataFrame, col_name: str = "value") -> pd.DataFrame:
    """对周频/月频序列在日期跨度内按自然日进行线性插值，便于后期统一对齐与分析。
    
    保留起点与终点，中间缺失自然日使用线性插值补齐，不进行外推。
    返回以 'date' 为索引、列名为 col_name 的 DataFrame。
    """
    if frame is None or frame.empty or len(frame) < 2:
        if frame is not None and not frame.empty and len(frame) == 1:
            res = frame.set_index("date")[[col_name]].copy()
            res.index = pd.to_datetime(res.index).strftime("%Y-%m-%d")
            res.index.name = "date"
            return res
        return pd.DataFrame(columns=[col_name], index=pd.Index([], name="date"), dtype=float)
    
    df = frame[["date", col_name]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna().sort_values("date").drop_duplicates("date")
    if len(df) < 2:
        res = df.set_index("date")[[col_name]].copy()
        res.index = res.index.strftime("%Y-%m-%d")
        res.index.name = "date"
        return res

    full_dates = pd.date_range(start=df["date"].min(), end=df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full_dates)
    df[col_name] = df[col_name].interpolate(method="time")
    df.index = df.index.strftime("%Y-%m-%d")
    df.index.name = "date"
    return df[[col_name]]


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


def hog_grain_ratio(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """外三元猪价(元/公斤) ÷ [玉米原值(元/吨)/1000]；同日交集，不填值。

    源站单位核验记录见 docs/data_units.md；原始玉米序列不换算、不改写。
    这是行业价格计算值，不是官方发布的猪粮比价。
    """
    return _hog_corn_ratio(frames, "hog_daily", "corn", "hog_grain_ratio")


def hog_in_grain_ratio(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """内三元猪价(元/公斤) ÷ [玉米原值(元/吨)/1000]；同日交集，不填值。"""
    return _hog_corn_ratio(frames, "hog_in_daily", "corn", "hog_in_grain_ratio")


def hog_local_grain_ratio(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """土杂猪猪价(元/公斤) ÷ [玉米原值(元/吨)/1000]；同日交集，不填值。"""
    return _hog_corn_ratio(frames, "hog_local_daily", "corn", "hog_local_grain_ratio")


def hog_corn_futures_ratio(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """行情宝周频生猪价/玉米期货主力连续收盘价；研究比值，非官方猪粮比。"""
    return _hog_corn_ratio(frames, "hog_weekly", "corn_futures",
                           "hog_corn_futures_ratio")


def hog_weekly_daily(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """行情宝周频生猪成交均价自然日线性插值补全序列。"""
    if "hog_weekly" not in frames or frames["hog_weekly"].empty:
        return pd.DataFrame(columns=["hog_weekly_daily"], index=pd.Index([], name="date"), dtype=float)
    df = linear_interpolate_daily(frames["hog_weekly"], col_name="value")
    return df.rename(columns={"value": "hog_weekly_daily"})


def hog_weekly_corn_futures_ratio_daily(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """行情宝生猪均价周频线性插值(元/公斤) ÷ [大商所玉米期货主力连续(元/吨)/1000]；全日频统一比值。"""
    interp = hog_weekly_daily(frames)
    if interp.empty or "corn_futures" not in frames or frames["corn_futures"].empty:
        return pd.DataFrame(columns=["hog_weekly_corn_futures_ratio_daily"],
                            index=pd.Index([], name="date"), dtype=float)
    temp_frames = {
        "hog_weekly_daily": interp.reset_index().rename(columns={"hog_weekly_daily": "value"}),
        "corn_futures": frames["corn_futures"]
    }
    return _hog_corn_ratio(temp_frames, "hog_weekly_daily", "corn_futures",
                           "hog_weekly_corn_futures_ratio_daily")


def hog_futures_corn_ratio(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """大商所生猪期货主力连续(LH0)/大商所玉米期货主力连续(C0)；同市场同日频，无越品折算。"""
    keys = ["hog_futures", "corn_futures"]
    if any(key not in frames or frames[key].empty for key in keys):
        return pd.DataFrame(columns=["hog_futures_corn_ratio"],
                            index=pd.Index([], name="date"), dtype=float)
    infinities = [float("inf"), float("-inf")]
    data = aligned(frames, keys).replace(infinities, float("nan")).dropna()
    data = data.loc[(data["hog_futures"] > 0) & (data["corn_futures"] > 0)]
    ratio = data["hog_futures"] / data["corn_futures"]
    ratio = ratio.replace(infinities, float("nan")).dropna()
    ratio.index.name = "date"
    return ratio.rename("hog_futures_corn_ratio").to_frame()


def _hog_corn_ratio(frames, hog_key, corn_key, output) -> pd.DataFrame:
    keys = [hog_key, corn_key]
    if any(key not in frames or frames[key].empty for key in keys):
        return pd.DataFrame(columns=[output],
                            index=pd.Index([], name="date"), dtype=float)
    infinities = [float("inf"), float("-inf")]
    data = aligned(frames, keys).replace(infinities, float("nan")).dropna()
    data = data.loc[(data[hog_key] > 0) & (data[corn_key] > 0)]
    ratio = data[hog_key] / (data[corn_key] / 1000)
    ratio = ratio.replace(infinities, float("nan")).dropna()
    ratio.index.name = "date"
    return ratio.rename(output).to_frame()