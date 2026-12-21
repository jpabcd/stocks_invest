"""定投场景单日加减仓价值目标函数：对数调和收益 − 双向水下痛感（Ulcer Index）。"""

import numpy as np
import pandas as pd


VALUE_OBJECTIVE = "dca_harmonic_ulcer_utility"

DEFAULT_OBJECTIVE = {
    "horizon": 120,
    "lam_buy": 0.5,
    "lam_sell": 0.5,
    "entry_lag": 1,
    "back_weighted": False,
}


def calc_dca_value(
    prices,
    *,
    H: int = 120,
    lam_buy: float = 0.5,
    lam_sell: float = 0.5,
    cost: float = 0.001,
    price_col: str = "value",
    entry_lag: int = 1,
    back_weighted: bool = False,
    rf_annual: float = 0.0,
    vol_window: int | None = None,
) -> pd.DataFrame:
    """计算每个信号日的加仓价值 V_buy 与主动减仓价值 V_sell。

    参数
    ----
    prices : 按时间升序排列的 pd.Series（价格）或包含 price_col 列的 pd.DataFrame。
    H : 前瞻评估窗口长度（交易日数）。
    lam_buy, lam_sell : 买入/减仓痛感厌恶系数（非负）。
    cost : 单边交易摩擦成本（仅主动减仓按 2 * cost 扣除）。
    entry_lag : 信号日到成交日的滞后交易日数（默认 1，避免同期泄漏）。
    back_weighted : 是否对未来窗口采用线性递增权重（偏重期末结果）。
    rf_annual : 现金年化无风险收益率，用于对调和均价折现。
    vol_window : 若指定（如 60），用截至 t 日的因果历史日波动率 * sqrt(H) 缩放。

    说明
    ----
    两式恒满足 V_buy + V_sell = -(2*cost + lam_buy*ui_down + lam_sell*ui_up) <= 0，
    因此加仓区与减仓区严格互斥；末尾 H + entry_lag 行因未来窗口未成熟自动置 NaN。
    """
    if H < 1:
        raise ValueError("H 必须为正整数")
    if entry_lag < 0:
        raise ValueError("entry_lag 必须为非负整数")
    if lam_buy < 0 or lam_sell < 0 or cost < 0:
        raise ValueError("lam_buy、lam_sell 与 cost 必须为非负数")
    if vol_window is not None and vol_window < 2:
        raise ValueError("vol_window 至少为 2")

    if isinstance(prices, pd.DataFrame):
        series = prices[price_col]
    else:
        series = prices

    p = series.to_numpy(dtype=float)
    n = len(p)

    w = np.linspace(1.0, 2.0, H) if back_weighted else np.ones(H, dtype=float)
    w = w / w.sum()
    disc = np.exp(-(rf_annual / 250.0) * np.arange(1, H + 1, dtype=float))

    vol_daily = None
    if vol_window is not None:
        safe_p = np.where(np.isfinite(p) & (p > 0), p, np.nan)
        log_ret = np.diff(np.log(safe_p), prepend=np.nan)
        vol_daily = (
            pd.Series(log_ret)
            .rolling(vol_window, min_periods=vol_window)
            .std()
            .to_numpy()
        )

    r_harm = np.full(n, np.nan, dtype=float)
    ui_down = np.full(n, np.nan, dtype=float)
    ui_up = np.full(n, np.nan, dtype=float)
    v_buy = np.full(n, np.nan, dtype=float)
    v_sell = np.full(n, np.nan, dtype=float)

    limit = max(0, n - entry_lag - H)
    for t in range(limit):
        entry = t + entry_lag
        p_in = p[entry]
        fut = p[entry + 1 : entry + 1 + H]

        if not (np.isfinite(p_in) and p_in > 0):
            continue
        if not (np.all(np.isfinite(fut)) and np.all(fut > 0)):
            continue

        # 相对未来等额定投的超额对数收益（调和均价）
        p_harm = 1.0 / np.sum(w / (fut * disc))
        r = float(np.log(p_harm / p_in))

        # 双向水下痛感（Ulcer Index）
        log_diff = np.log(fut / p_in)
        d_ui = float(np.sqrt(np.mean(np.maximum(0.0, -log_diff) ** 2)))
        u_ui = float(np.sqrt(np.mean(np.maximum(0.0, log_diff) ** 2)))

        vb = r - lam_buy * d_ui
        vs = -r - 2.0 * cost - lam_sell * u_ui

        if vol_daily is not None:
            scale = float(vol_daily[t] * np.sqrt(H))
            if not (np.isfinite(scale) and scale > 0):
                continue
            vb /= scale
            vs /= scale

        r_harm[t] = r
        ui_down[t] = d_ui
        ui_up[t] = u_ui
        v_buy[t] = vb
        v_sell[t] = vs

    return pd.DataFrame(
        {
            "r_harm": r_harm,
            "ui_down": ui_down,
            "ui_up": ui_up,
            "V_buy": v_buy,
            "V_sell": v_sell,
        },
        index=series.index,
    )


def calc_multi_horizon_dca_value(
    prices,
    *,
    horizons: tuple[int, ...] = (120, 250, 500),
    weights: tuple[float, ...] | None = None,
    **kwargs,
) -> pd.DataFrame:
    """按多周期融合 V_buy 与 V_sell，先按 sqrt(H / 250) 对齐窗口尺度。"""
    if not horizons:
        raise ValueError("horizons 不能为空")
    w = np.ones(len(horizons), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if len(w) != len(horizons) or np.any(w < 0) or float(w.sum()) <= 0:
        raise ValueError("weights 必须与 horizons 等长且非负、和为正")
    w = w / w.sum()

    index = prices.index
    vb_sum = np.zeros(len(prices), dtype=float)
    vs_sum = np.zeros(len(prices), dtype=float)
    for horizon, wi in zip(horizons, w):
        res = calc_dca_value(prices, H=int(horizon), **kwargs)
        scale = np.sqrt(horizon / 250.0)
        vb_sum += wi * (res["V_buy"].to_numpy() / scale)
        vs_sum += wi * (res["V_sell"].to_numpy() / scale)

    return pd.DataFrame({"V_buy": vb_sum, "V_sell": vs_sum}, index=index)


def score_weights_against_value(
    weights,
    v_buy,
    v_sell,
    *,
    min_weight: float,
    neutral_weight: float,
    max_weight: float,
) -> float:
    """将参考仓位序列按相对中性仓位的偏离映射为平均加减仓价值效用。

    - 中性仓位（weights == neutral_weight）得分为 0.0；
    - 偏高仓位按 buy_tilt in [0, 1] 乘以 V_buy；
    - 偏低仓位按 sell_tilt in [0, 1] 乘以 V_sell。
    """
    w = np.asarray(weights, dtype=float)
    vb = np.asarray(v_buy, dtype=float)
    vs = np.asarray(v_sell, dtype=float)
    if len(w) == 0:
        return float("-inf")

    up_span = max_weight - neutral_weight
    down_span = neutral_weight - min_weight
    buy_tilt = np.clip((w - neutral_weight) / up_span, 0.0, 1.0) if up_span > 0 else np.zeros_like(w)
    sell_tilt = np.clip((neutral_weight - w) / down_span, 0.0, 1.0) if down_span > 0 else np.zeros_like(w)
    return float(np.mean(buy_tilt * vb + sell_tilt * vs))
