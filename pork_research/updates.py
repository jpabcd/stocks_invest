"""增量策略独立于数据源和UI：追补遗漏日期，重查最近重叠区间。"""

import pandas as pd

from .catalog import JOB_SERIES
from .storage import Store


DATE_RANGE_JOBS = {"csi300", "treasury_yield", "corn_futures", "soymeal_futures", "hog_futures"}


def requested_start(store: Store, job: str, config: dict, start: str, end: str,
                    *, update=False, refresh_history=False) -> str:
    if refresh_history or (not update and job not in DATE_RANGE_JOBS):
        return start
    cached = [store.read(key, start, end) for key in JOB_SERIES[job]]
    if not all(not frame.empty for frame in cached):
        return start  # 第一次使用/缺少组成序列时回补；日常不盲目重复全历史。
    if not update and not all(store.backfilled(key, start) for key in JOB_SERIES[job]):
        return start
    last = min(pd.Timestamp(frame["date"].max()) for frame in cached)
    overlap = config.get("update_overlap_days", 7) if update else config["overlap_days"]
    return max(pd.Timestamp(start), last - pd.Timedelta(days=overlap)).strftime("%Y-%m-%d")


def change_summary(rows: list[dict]) -> dict:
    fields = ["new_rows", "revised_rows", "retracted_rows", "new_or_revised"]
    counts = {field: sum(row.get(field, 0) for row in rows) for field in fields}
    counts["failed_series"] = sum(row["status"] in {"failed", "cached_after_failure"} for row in rows)
    return counts