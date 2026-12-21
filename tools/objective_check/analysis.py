"""计算目标函数检验数据：新版 V_buy/V_sell、旧版对照、未来收益与上帝视角上限回测。"""

from pathlib import Path

import numpy as np
import pandas as pd

from dca_model.objective import calc_dca_value
from dca_model.portfolio import simulate


DEFAULT_HORIZONS = (60, 120, 250, 500)
DEFAULT_LAMBDAS = (0.0, 0.5, 1.0)
DEFAULT_EXECUTION = {
    "min_weight": 0.1,
    "neutral_weight": 0.5,
    "max_weight": 0.8,
    "tilt_band": 0.05,
    "max_buy_multiple": 2.0,
    "max_sell_multiple": 1.0,
    "max_cash_buy_fraction": 0.25,
    "max_holding_sell_fraction": 0.1,
    "max_trade_fraction": 0.1,
    "fee_rate": 0.001,
    "cash_annual_rate": 0.0,
}


def _round_list(values, digits=4):
    arr = np.asarray(values, dtype=float)
    return [None if not np.isfinite(v) else round(float(v), digits) for v in arr]


def load_price_series(csv_path, column="value") -> pd.Series:
    path = Path(csv_path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "date" not in df.columns or column not in df.columns:
        raise ValueError(f"{path} 必须包含 date 与 {column} 列")
    df = df[["date", column]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna().sort_values("date").drop_duplicates("date", keep="last")
    df = df.loc[df[column] > 0]
    if len(df) < 100:
        raise ValueError("有效正价格样本不足 100 行，无法生成检验报告")
    return pd.Series(df[column].to_numpy(dtype=float), index=pd.DatetimeIndex(df["date"]), name=column)


def calc_legacy_dca_value(
    prices: pd.Series,
    *,
    H: int = 120,
    sigma_0: float = 0.02,
    cost: float = 0.001,
    entry_lag: int = 1,
) -> pd.DataFrame:
    """计算旧版目标函数 R / (MAE + sigma_0)（以收盘价代理 high/low），仅作对照。"""
    p = prices.to_numpy(dtype=float)
    n = len(p)
    v_long = np.full(n, np.nan, dtype=float)
    v_short = np.full(n, np.nan, dtype=float)

    limit = max(0, n - entry_lag - H)
    for t in range(limit):
        entry = t + entry_lag
        p_in = p[entry]
        fut = p[entry + 1 : entry + 1 + H]
        if not (np.isfinite(p_in) and p_in > 0 and np.all(np.isfinite(fut)) and np.all(fut > 0)):
            continue
        fut_mean = float(np.mean(fut))
        r_long = (fut_mean - p_in) / p_in - cost
        mae_long = max(0.0, (p_in - float(np.min(fut))) / p_in)
        v_long[t] = r_long / (mae_long + sigma_0) if r_long >= 0 else r_long * (1.0 + mae_long)

        r_short = (p_in - fut_mean) / p_in - cost
        mae_short = max(0.0, (float(np.max(fut)) - p_in) / p_in)
        v_short[t] = r_short / (mae_short + sigma_0) if r_short >= 0 else r_short * (1.0 + mae_short)

    return pd.DataFrame({"V_long": v_long, "V_short": v_short}, index=prices.index)


def _oracle_weights(index, pos_score, neg_score, settings):
    """将事后正/负价值分按正值 90 分位线性映射至 [min_weight, max_weight]。"""
    low = settings["min_weight"]
    neutral = settings["neutral_weight"]
    high = settings["max_weight"]
    pos = np.asarray(pos_score, dtype=float)
    neg = np.asarray(neg_score, dtype=float)

    pos_valid = pos[np.isfinite(pos) & (pos > 0)]
    neg_valid = neg[np.isfinite(neg) & (neg > 0)]
    pos_scale = float(np.quantile(pos_valid, 0.90)) if len(pos_valid) else 1.0
    neg_scale = float(np.quantile(neg_valid, 0.90)) if len(neg_valid) else 1.0
    pos_scale = max(pos_scale, 1e-12)
    neg_scale = max(neg_scale, 1e-12)

    weights = np.full(len(index), np.nan, dtype=float)
    valid = np.isfinite(pos) & np.isfinite(neg)
    weights[valid] = neutral
    buy_mask = valid & (pos > 0) & (pos >= neg)
    sell_mask = valid & (neg > 0) & (neg > pos)
    weights[buy_mask] = neutral + (high - neutral) * np.clip(pos[buy_mask] / pos_scale, 0.0, 1.0)
    weights[sell_mask] = neutral - (neutral - low) * np.clip(neg[sell_mask] / neg_scale, 0.0, 1.0)
    return pd.Series(weights, index=index).dropna()


def _summarize_oracle(curve, stats, step=5):
    idx = np.arange(len(curve))
    keep = (idx % step == 0) | (idx == len(curve) - 1)
    sub = curve.iloc[keep]
    cash_ratio = np.where(sub["wealth"] > 0, sub["cash"] / sub["wealth"], 0.0)
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in sub.index],
        "wealth": _round_list(sub["wealth"], 2),
        "contributions": _round_list(sub["contributions"], 2),
        "cash_ratio": _round_list(cash_ratio, 4),
        "metrics": {
            "contributions": round(float(stats["contributions"]), 2),
            "final_wealth": round(float(stats["final_wealth"]), 2),
            "profit": round(float(stats["profit"]), 2),
            "xirr": None if stats["xirr"] is None else round(float(stats["xirr"]), 5),
            "max_drawdown": round(float(stats["max_drawdown"]), 5),
            "buy_days": int(stats["buy_days"]),
            "sell_days": int(stats["sell_days"]),
            "fees": round(float(stats["fees"]), 2),
        },
    }


def _forward_returns(prices: pd.Series, horizons, entry_lag: int):
    p = prices.to_numpy(dtype=float)
    n = len(p)
    out = {}
    for h in horizons:
        arr = np.full(n, np.nan, dtype=float)
        limit = max(0, n - entry_lag - h)
        if limit > 0:
            p_in = p[entry_lag : entry_lag + limit]
            p_end = p[entry_lag + h : entry_lag + h + limit]
            arr[:limit] = p_end / p_in - 1.0
        out[str(h)] = _round_list(arr, 4)
    return out


def build_payload(
    prices: pd.Series,
    *,
    name: str,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    lambdas: tuple[float, ...] = DEFAULT_LAMBDAS,
    cost: float = 0.001,
    entry_lag: int = 1,
    sigma_0: float = 0.02,
    execution: dict | None = None,
) -> dict:
    """构建离线 HTML 报告所需的全部 JSON 数据。"""
    settings = {**DEFAULT_EXECUTION, **(execution or {}), "fee_rate": float(cost)}
    valid_horizons = tuple(h for h in horizons if h + entry_lag < len(prices) - 20)
    if not valid_horizons:
        raise ValueError("序列长度不足以计算任何所选窗口 H")

    components = {}
    legacy = {}
    oracles = {}

    for h in valid_horizons:
        leg = calc_legacy_dca_value(prices, H=h, sigma_0=sigma_0, cost=cost, entry_lag=entry_lag)
        legacy[str(h)] = {
            "v_long": _round_list(leg["V_long"], 4),
            "v_short": _round_list(leg["V_short"], 4),
        }

        for bw in (False, True):
            res = calc_dca_value(
                prices,
                H=h,
                lam_buy=0.0,
                lam_sell=0.0,
                cost=cost,
                entry_lag=entry_lag,
                back_weighted=bw,
                rf_annual=float(settings["cash_annual_rate"]),
            )
            key = f"{h}_{int(bw)}"
            components[key] = {
                "r_harm": _round_list(res["r_harm"], 5),
                "ui_down": _round_list(res["ui_down"], 5),
                "ui_up": _round_list(res["ui_up"], 5),
            }

        # 仅在有效成熟信号区间跑 Oracle 上限回测（保证与固定定投同窗口同入金）
        base_res = calc_dca_value(
            prices, H=h, lam_buy=0.0, lam_sell=0.0, cost=cost, entry_lag=entry_lag,
            back_weighted=False, rf_annual=float(settings["cash_annual_rate"]),
        )
        mature_idx = base_res.dropna(subset=["r_harm"]).index
        if len(mature_idx) < 30:
            continue
        last_pos = min(len(prices) - 1, prices.index.get_loc(mature_idx[-1]) + entry_lag)
        sim_prices = prices.iloc[prices.index.get_loc(mature_idx[0]) : last_pos + 1]

        fixed_curve, fixed_stats = simulate(
            sim_prices, pd.Series(settings["neutral_weight"], index=mature_idx), settings, fixed=True,
        )
        leg_weights = _oracle_weights(mature_idx, leg.loc[mature_idx, "V_long"], leg.loc[mature_idx, "V_short"], settings)
        leg_curve, leg_stats = simulate(sim_prices, leg_weights, settings)

        entry_oracles = {
            "fixed": _summarize_oracle(fixed_curve, fixed_stats),
            "legacy": _summarize_oracle(leg_curve, leg_stats),
            "new": {},
        }
        r_arr = base_res.loc[mature_idx, "r_harm"].to_numpy(dtype=float)
        d_arr = base_res.loc[mature_idx, "ui_down"].to_numpy(dtype=float)
        u_arr = base_res.loc[mature_idx, "ui_up"].to_numpy(dtype=float)
        for lam in lambdas:
            vb = r_arr - lam * d_arr
            vs = -r_arr - 2.0 * cost - lam * u_arr
            w = _oracle_weights(mature_idx, vb, vs, settings)
            curve, stats = simulate(sim_prices, w, settings)
            entry_oracles["new"][f"{lam:.1f}"] = _summarize_oracle(curve, stats)
        oracles[str(h)] = entry_oracles

    default_h = 120 if 120 in valid_horizons else valid_horizons[0]
    return {
        "name": name,
        "rows": len(prices),
        "start_date": prices.index[0].strftime("%Y-%m-%d"),
        "end_date": prices.index[-1].strftime("%Y-%m-%d"),
        "cost": float(cost),
        "entry_lag": int(entry_lag),
        "sigma_0": float(sigma_0),
        "horizons": list(valid_horizons),
        "lambdas": [round(float(x), 1) for x in lambdas],
        "default_h": default_h,
        "default_lam": 0.5 if 0.5 in lambdas else round(float(lambdas[0]), 1),
        "dates": [d.strftime("%Y-%m-%d") for d in prices.index],
        "prices": _round_list(prices.to_numpy(dtype=float), 3),
        "fwd_ret": _forward_returns(prices, valid_horizons, entry_lag),
        "components": components,
        "legacy": legacy,
        "oracles": oracles,
    }
