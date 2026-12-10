"""AKShare 适配层：只返回上游表，不负责缓存、作图或填值。"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .catalog import date_windows


def fetch(job: str, start: str, end: str, timeout: int,
          checkpoint_dir: Path | None = None) -> pd.DataFrame:
    import akshare as ak

    ak.set_timeout(timeout)
    match job:
        case "hog_weekly":
            return ak.futures_hog_spot_price()
        case "hog_daily":
            return ak.futures_hog_core(symbol="外三元")
        case "hog_in_daily":
            return ak.futures_hog_core(symbol="内三元")
        case "hog_local_daily":
            return ak.futures_hog_core(symbol="土杂猪")
        case "pork_wholesale":
            return ak.futures_hog_supply(symbol="猪肉批发价")
        case "corn":
            return ak.futures_hog_cost(symbol="玉米")
        case "corn_futures" | "soymeal_futures" | "hog_futures":
            symbol_map = {"corn_futures": "C0", "soymeal_futures": "M0", "hog_futures": "LH0"}
            return ak.futures_main_sina(symbol=symbol_map[job],
                                        start_date=start.replace("-", ""),
                                        end_date=end.replace("-", ""))
        case "livestock":
            return ak.index_hist_sw(symbol="801017", period="day")
        case "csi300":
            frames = []
            for a, b in date_windows(start, end):
                # 中证接口会在请求起点附加边界占位记录（包括非交易日）。
                # 向前多查7天，再截取实际窗口，避免将该占位当真实行情。
                lookback = (pd.Timestamp(a) - pd.Timedelta(days=7)).strftime("%Y%m%d")
                part = ak.index_hist_csindex(symbol="000300", start_date=lookback, end_date=b)
                dates = pd.to_datetime(part["日期"], errors="coerce")
                frames.append(part.loc[dates.between(pd.Timestamp(a), pd.Timestamp(b))])
            return pd.concat(frames, ignore_index=True)
        case "csi_dividend":
            return ak.index_value_csindex(symbol="000300")
        case "treasury_yield":
            def window(bounds):
                a, b = bounds
                checkpoint = checkpoint_dir / f"{a}_{b}.csv.gz" if checkpoint_dir else None
                if checkpoint and checkpoint.exists():
                    return pd.read_csv(checkpoint, compression="gzip")
                part = ak.bond_china_yield(start_date=a, end_date=b)
                if part.empty:
                    raise ValueError(f"国债收益率窗口 {a}~{b} 为空")
                if checkpoint:
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    part.to_csv(checkpoint, index=False, compression="gzip")
                print(f"treasury_yield: {a} ~ {b}: {len(part)} rows", flush=True)
                return part

            # 实测300天HTML查询易超时；90天窗口+最多2并发，重试复用成功分段。
            with ThreadPoolExecutor(max_workers=2) as pool:
                frames = list(pool.map(window, date_windows(start, end, days=90)))
            return pd.concat(frames, ignore_index=True)
        case "treasury_price" | "treasury_wealth":
            return ak.bond_treasury_index_cbond(
                indicator="净价" if job == "treasury_price" else "财富", period="7-10Y")
        case _:
            raise ValueError(f"未知数据任务: {job}")


def extract(job: str, raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """字段必须明确匹配；上游改名时失败，不猜列名或静默切换口径。"""
    if job == "hog_weekly":
        mapping, date_col = {job: "成交均价"}, "日期"
    elif job in {"hog_daily", "hog_in_daily", "hog_local_daily", "pork_wholesale", "corn",
                 "treasury_price", "treasury_wealth"}:
        mapping, date_col = {job: "value"}, "date"
    elif job in {"corn_futures", "soymeal_futures", "hog_futures"}:
        mapping, date_col = {job: "收盘价"}, "日期"
    elif job == "livestock":
        mapping, date_col = {job: "收盘"}, "日期"
    elif job == "csi300":
        mapping, date_col = {job: "收盘", "csi_pe": "滚动市盈率"}, "日期"
    elif job == "csi_dividend":
        mapping, date_col = {job: "股息率2"}, "日期"
    elif job == "treasury_yield":
        raw = raw.loc[raw["曲线名称"] == "中债国债收益率曲线"]
        mapping, date_col = {job: "10年"}, "日期"
    else:
        raise ValueError(job)
    return {key: raw[[date_col, value_col]].rename(
        columns={date_col: "date", value_col: "value"}) for key, value_col in mapping.items()}