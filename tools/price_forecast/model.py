"""价格走势范围预测：逐步递推、直接多期预测与“明天等于今天”基准。

所有输入先换成对数涨跌幅，再除以只用过去数据算出的近期波动，模型看不到价格绝对值。
"""

import numpy as np
import pandas as pd

DECAY = 0.94            # 近期波动的指数衰减系数
WARMUP = 20             # 波动估计的起步天数，不参与训练
WINDOWS = (1, 5, 20, 60)
RIDGE = 100.0
HORIZONS = (5, 20, 60)
SCORE_QUANTILES = (0.1, 0.5, 0.9)
BAND_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
MIN_TRAIN = 750
FIRST = WARMUP + 1 + max(WINDOWS)
METHODS = ("recursive", "direct", "naive")


def load_prices(path, column="value"):
    frame = pd.read_csv(path, usecols=["date", column])
    prices = pd.Series(pd.to_numeric(frame[column], errors="coerce").to_numpy(),
                       index=pd.to_datetime(frame["date"], errors="coerce")).dropna()
    prices = prices[prices.index.notna()].sort_index()
    if prices.index.has_duplicates or not np.isfinite(prices).all() or prices.le(0).any():
        raise ValueError("价格必须为日期不重复的正有限数")
    return prices


def prepare(prices):
    """换算成相对量。sigma[t] 只用到 t 日为止的涨跌幅；z[t] 用 t-1 日的 sigma 缩放。"""
    logp = np.log(prices.to_numpy(dtype=float))
    n = len(logp)
    if n < MIN_TRAIN + max(HORIZONS):
        raise ValueError(f"历史太短：至少需要 {MIN_TRAIN + max(HORIZONS)} 个交易日")
    r = np.r_[0.0, np.diff(logp)]
    var = np.empty(n)
    var[:WARMUP + 1] = max(float(np.mean(r[1:WARMUP + 1] ** 2)), 1e-12)
    for t in range(WARMUP + 1, n):
        var[t] = max(DECAY * var[t - 1] + (1 - DECAY) * r[t] ** 2, 1e-12)
    sigma = np.sqrt(var)
    z = np.r_[0.0, r[1:] / sigma[:-1]]
    total = np.cumsum(z)
    features = np.zeros((n, len(WINDOWS)))
    for k, w in enumerate(WINDOWS):
        features[w:, k] = (total[w:] - total[:-w]) / np.sqrt(w)
    return {"logp": logp, "var": var, "sigma": sigma, "z": z, "features": features}


def _ridge(X, y):
    x_mean, y_mean = X.mean(axis=0), float(y.mean())
    centered = X - x_mean
    beta = np.linalg.solve(centered.T @ centered + RIDGE * np.eye(X.shape[1]), centered.T @ (y - y_mean))
    return {"x_mean": x_mean, "beta": beta, "intercept": y_mean,
            "residuals": y - y_mean - centered @ beta}


def fit(prep, end):
    """只用下标 ≤ end 的数据；每个训练目标都在 end 日或之前已经实现。"""
    F, z, logp, sigma = prep["features"], prep["z"], prep["logp"], prep["sigma"]
    rows = np.arange(FIRST, end)
    model = {"step": _ridge(F[rows], z[rows + 1]), "direct": {}}
    for h in HORIZONS:
        rows = np.arange(FIRST, end - h + 1)
        target = (logp[rows + h] - logp[rows]) / (sigma[rows] * np.sqrt(h))
        model["direct"][h] = _ridge(F[rows], target)
    return model


def simulate(prep, model, origin, horizon, paths, rng):
    """像语言模型逐词生成一样：抽出下一天，接到序列末尾，再预测下一天。返回累计对数涨跌幅。"""
    step = model["step"]
    span = max(WINDOWS)
    recent = np.tile(prep["z"][origin - span + 1:origin + 1], (paths, 1))
    var = np.full(paths, prep["var"][origin])
    total = np.zeros(paths)
    out = np.empty((paths, horizon))
    scale = np.sqrt(np.asarray(WINDOWS, dtype=float))
    for i in range(horizon):
        feats = np.stack([recent[:, -w:].sum(axis=1) for w in WINDOWS], axis=1) / scale
        z_next = step["intercept"] + (feats - step["x_mean"]) @ step["beta"] + rng.choice(step["residuals"], paths)
        r_next = z_next * np.sqrt(var)
        var = np.maximum(DECAY * var + (1 - DECAY) * r_next ** 2, 1e-12)
        total = total + r_next
        out[:, i] = total
        recent = np.concatenate([recent[:, 1:], z_next[:, None]], axis=1)
    return out


def direct_quantiles(prep, model, origin, h, quantiles):
    fitted = model["direct"][h]
    mean = fitted["intercept"] + (prep["features"][origin] - fitted["x_mean"]) @ fitted["beta"]
    return (mean + np.quantile(fitted["residuals"], quantiles)) * prep["sigma"][origin] * np.sqrt(h)


def naive_quantiles(prep, origin, h, quantiles):
    """基准：最可能的结果是价格不变，范围取历史上同样天数的涨跌幅分布。"""
    logp = prep["logp"][:origin + 1]
    moves = logp[h:] - logp[:-h]
    return np.quantile(moves, quantiles) - np.median(moves)


def evaluate(prep, end, step=20, paths=300, seed=42):
    """截止日前的滚动检验：每个预测起点只用它之前的数据，再与之后真实发生的涨跌比较。"""
    rng = np.random.default_rng(seed)
    q = np.asarray(SCORE_QUANTILES)
    records = {h: {m: [] for m in METHODS} for h in HORIZONS}
    for origin in range(MIN_TRAIN, end - min(HORIZONS) + 1, step):
        model = fit(prep, origin)
        sims = simulate(prep, model, origin, max(HORIZONS), paths, rng)
        for h in HORIZONS:
            if origin + h > end:
                continue
            actual = prep["logp"][origin + h] - prep["logp"][origin]
            forecasts = {
                "recursive": np.quantile(sims[:, h - 1], q),
                "direct": direct_quantiles(prep, model, origin, h, q),
                "naive": naive_quantiles(prep, origin, h, q),
            }
            for method, f in forecasts.items():
                error = actual - f
                pinball = float(np.mean(np.maximum(q * error, (q - 1) * error)))
                records[h][method].append((abs(error[1]), pinball, f[0] <= actual <= f[2]))
    result = []
    for h in HORIZONS:
        rows = {m: np.asarray(records[h][m], dtype=float) for m in METHODS}
        if not len(rows["naive"]):
            continue
        base = rows["naive"]
        for method in METHODS:
            data = rows[method]
            windows = len(data) * step // max(step, h)
            gain = base[:, 1] - data[:, 1]
            noise = float(gain.std(ddof=1) / np.sqrt(windows)) if windows > 1 else 0.0
            result.append({
                "horizon": h,
                "method": method,
                "origins": len(data),
                "independent_windows": windows,
                "median_abs_error": float(data[:, 0].mean()),
                "range_loss": float(data[:, 1].mean()),
                "skill_vs_naive": float(1 - data[:, 1].mean() / base[:, 1].mean()),
                "win_rate_vs_naive": None if method == "naive" else float((data[:, 1] < base[:, 1]).mean()),
                # 改进幅度是自身偶然波动的多少倍；绝对值低于 2 时无法与偶然区分。
                "signal_to_noise": None if method == "naive" or noise == 0 else float(gain.mean() / noise),
                "coverage_80": float(data[:, 2].mean()),
            })
    return result


def run(path, column="value", end_date=None, horizon=60, paths=1000, seed=42):
    full = load_prices(path, column)
    # 截止日之后的数据先切掉，模型和检验都接触不到；它只用于事后对照。
    history = full if end_date is None else full.loc[:pd.Timestamp(end_date)]
    if history.empty:
        raise ValueError("截止日之前没有数据")
    later = full.loc[full.index > history.index[-1]].iloc[:horizon]
    prep = prepare(history)
    end = len(history) - 1
    model = fit(prep, end)
    sims = simulate(prep, model, end, horizon, paths, np.random.default_rng(seed))
    last = float(history.iloc[-1])
    bands = last * np.exp(np.quantile(sims, BAND_QUANTILES, axis=0))
    dates = list(later.index) + list(pd.bdate_range(
        (later.index[-1] if len(later) else history.index[-1]) + pd.Timedelta(days=1),
        periods=horizon - len(later)))
    q = np.asarray(SCORE_QUANTILES)
    review = None
    if len(later):
        actual = later.to_numpy(dtype=float)
        low, high = bands[0, :len(later)], bands[-1, :len(later)]
        review = {
            "days": len(later),
            "inside_80": float(((actual >= low) & (actual <= high)).mean()),
            "last_actual": float(actual[-1]),
            "last_median": float(bands[2, len(later) - 1]),
            "actual_change": float(actual[-1] / last - 1),
            "median_change": float(bands[2, len(later) - 1] / last - 1),
        }
    return {
        "end_date": str(history.index[-1].date()),
        "last_price": last,
        "history": {"dates": [str(d.date()) for d in history.index[-250:]],
                    "price": history.iloc[-250:].tolist()},
        "forecast": {"dates": [str(pd.Timestamp(d).date()) for d in dates],
                     **{f"q{int(level * 100)}": bands[i].tolist() for i, level in enumerate(BAND_QUANTILES)}},
        "direct": [{"horizon": h, "date": str(pd.Timestamp(dates[h - 1]).date()),
                    **dict(zip(("low", "median", "high"),
                               (last * np.exp(direct_quantiles(prep, model, end, h, q))).tolist()))}
                   for h in HORIZONS if h <= horizon],
        "actual": {"dates": [str(d.date()) for d in later.index], "price": later.tolist()},
        "review": review,
        "evaluation": evaluate(prep, end, seed=seed),
        "weights": dict(zip([f"近{w}日" for w in WINDOWS], model["step"]["beta"].tolist())),
    }
