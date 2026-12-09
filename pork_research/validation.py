"""清洗规则与可见的数据质量诊断，不插值、不前向填充。"""

import numpy as np
import pandas as pd


def normalize(frame: pd.DataFrame, start: str, end: str,
              equity: bool = False, positive: bool = True) -> tuple[pd.DataFrame, list[str]]:
    data = frame[["date", "value"]].copy()
    warnings = []
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    valid = data["date"].notna() & np.isfinite(data["value"])
    if positive:
        valid &= data["value"] > 0
    if (~valid).any():
        warnings.append(f"剔除 {(~valid).sum()} 条无效日期/值（包括非正价格或PE）")
    data = data.loc[valid].copy()
    data = data.loc[data["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    if equity:
        weekend = data["date"].dt.day_of_week >= 5
        if weekend.any():
            warnings.append(f"剔除 {weekend.sum()} 条权益周末记录（可能为接口边界占位）")
        data = data.loc[~weekend]
    conflicts = data.groupby("date")["value"].nunique()
    if (conflicts > 1).any():
        raise ValueError("同一响应同日存在冲突数值，拒绝任意取值")
    data = data.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    if data.empty:
        raise ValueError("清洗及日期筛选后没有有效观测")
    data["date"] = data["date"].dt.strftime("%Y-%m-%d")
    return data, warnings


def coverage(frame: pd.DataFrame, requested_start: str, end: str,
             stale_days: int) -> dict:
    if frame.empty:
        return {"rows": 0, "first": None, "last": None, "stale": True,
                "median_gap_days": None, "max_gap_days": None,
                "late_start": True, "invalid_values": 0}
    dates = pd.to_datetime(frame["date"]).sort_values()
    gaps = dates.diff().dt.days.dropna()
    return {
        "rows": len(frame), "first": dates.iloc[0].strftime("%Y-%m-%d"),
        "last": dates.iloc[-1].strftime("%Y-%m-%d"),
        "stale": (pd.Timestamp(end) - dates.iloc[-1]).days > stale_days,
        "late_start": (dates.iloc[0] - pd.Timestamp(requested_start)).days > 10,
        "median_gap_days": float(gaps.median()) if len(gaps) else None,
        "max_gap_days": int(gaps.max()) if len(gaps) else None,
        "invalid_values": int((~np.isfinite(pd.to_numeric(frame["value"], errors="coerce"))).sum()),
    }