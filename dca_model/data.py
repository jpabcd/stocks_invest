"""因果特征：只向过去查找已可用观测；不插值，不修改上游 CSV。"""

import hashlib

import numpy as np
import pandas as pd

from .config import resolve


def read_series(spec, root):
    path = resolve(root, spec["path"])
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if "date" not in frame or spec["column"] not in frame:
        raise ValueError(f"{path.name}: 缺少 date 或 {spec['column']} 列")
    dates = pd.to_datetime(frame["date"], errors="raise", utc=True).dt.tz_convert(None).dt.normalize()
    values = pd.to_numeric(frame[spec["column"]], errors="coerce")
    result = pd.DataFrame({"observed": dates, "value": values})
    if dates.isna().any():
        raise ValueError(f"{path.name}: 日期不能为空")
    if result["observed"].duplicated().any():
        raise ValueError(f"{path.name}: 日期重复，须先明确修订版本")
    if result.empty or not np.isfinite(values).all():
        raise ValueError(f"{path.name}: 空数据或含无效数值")
    if spec.get("positive", True) and (values <= 0).any():
        raise ValueError(f"{path.name}: 默认要求正值；利差等有符号序列须设置 positive=false")
    # 只有日期级发布时间：保守推迟至次日才允许使用。
    available = dates + pd.to_timedelta(spec.get("lag_days", 0), unit="D")
    unknown_publications = len(frame)
    if "published_at" in frame:
        published = pd.to_datetime(frame["published_at"], errors="coerce", utc=True)
        unknown_publications = int(published.isna().sum())
        published = published.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()
        available = pd.concat([available, published + pd.Timedelta(days=1)], axis=1).max(axis=1)
    result["available"] = available
    result = result.sort_values(["available", "observed"]).reset_index(drop=True)
    result.attrs["unknown_publication_rows"] = unknown_publications
    return result


def fingerprints(config, root):
    return {s["name"]: hashlib.sha256(resolve(root, s["path"]).read_bytes()).hexdigest()
            for s in [config["target"], *config["references"]]}


def build_dataset(config, root, as_of=None):
    target_spec = config["target"]
    target = read_series({**target_spec, "lag_days": 0}, root).sort_values("observed")
    if as_of is not None:
        target = target[target["observed"] <= pd.Timestamp(as_of)]
    if target.empty:
        raise ValueError("截止日之前没有目标数据")
    prices = target.set_index("observed")["value"].rename("price")
    if (prices <= 0).any():
        raise ValueError("目标价格必须为正")
    features = pd.DataFrame(index=prices.index)
    for sessions in (20, 65, 130):
        features[f"target_return_{sessions}"] = prices.pct_change(sessions, fill_method=None)
    features["target_volatility_65"] = prices.pct_change(fill_method=None).rolling(65).std()
    features["target_drawdown_130"] = prices / prices.rolling(130).max() - 1
    readiness = pd.Series(True, index=prices.index)
    audit = {}
    for spec in config["references"]:
        source = read_series(spec, root)
        unknown_publications = source.attrs["unknown_publication_rows"]
        # 老观测的晚修订不能覆盖已出现的新观测。无历史版本时仍无法恢复真正PIT数据。
        source = source.loc[source["observed"].cummax().eq(source["observed"])]
        aligned = pd.merge_asof(
            pd.DataFrame({"date": prices.index}), source,
            left_on="date", right_on="available", direction="backward",
        ).set_index("date")
        age = (aligned.index.to_series() - aligned["observed"]).dt.days
        valid = age.le(spec["max_age_days"]) & aligned["value"].notna()
        values = aligned["value"].where(valid)
        name = spec["name"]
        readiness &= valid
        # 当前值及历史变化都不调用反向填充；分位窗口只含过去。
        features[f"{name}__level"] = values
        for sessions in (20, 65):
            if spec.get("positive", True):
                features[f"{name}__change_{sessions}"] = values.pct_change(sessions, fill_method=None)
            else:
                features[f"{name}__change_{sessions}"] = values.diff(sessions)
        features[f"{name}__rank_750"] = values.rolling(750, min_periods=130).rank(pct=True)
        audit[name] = {
            "last_observed": None if pd.isna(aligned["observed"].iloc[-1]) else str(aligned["observed"].iloc[-1].date()),
            "age_days": None if pd.isna(age.iloc[-1]) else int(age.iloc[-1]),
            "usable": bool(valid.iloc[-1]),
            "unknown_publication_rows": unknown_publications,
            "lag_days": spec["lag_days"],
        }
    features = features.replace([np.inf, -np.inf], np.nan)
    # 所选数据历史不足时不静默忽略，训练从所有特征均可用之后开始。
    eligible = readiness & features.notna().all(axis=1)
    horizon = config["horizon_sessions"]
    dates = prices.index.to_series()
    entry = prices.shift(-1)
    exit_price = prices.shift(-(horizon + 1))
    label_end = dates.shift(-(horizon + 1))
    days = (label_end - dates.shift(-1)).dt.days
    cash_return = (1 + config["cash_annual_rate"]) ** (days / 365.25) - 1
    labels = exit_price / entry - 1 - cash_return
    # 每个已经出现的自然周取最后一个真实目标观测；不制造周五价格。
    weekly_dates = dates.groupby(prices.index.to_period("W-FRI")).last().to_numpy()
    weekly = features.index.isin(weekly_dates) & eligible
    return {"prices": prices, "features": features, "eligible": eligible,
            "weekly": weekly, "labels": labels, "label_end": label_end, "audit": audit}