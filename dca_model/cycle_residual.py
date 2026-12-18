"""独立对照实验：人为猪周期定投与线性残差；不接管已有看板策略。"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DAILY_BASE, load_config
from .cycle_human import DEFAULT, MOMENTUM_WEEKS, human_signals, select_human
from .data import read_series
from .portfolio import simulate_cycle
from .training import compare_metrics, write_json


RATIO_COLUMN = "hog_corn_futures_ratio"
FEATURES = ["price_ratio_divergence", "stress_fraction"]
GROUP_YEARS = 2


def cycle_inputs(prices, ratio):
    # Compute weekly statistics on release order. Missing weeks stay missing.
    ratio = ratio.loc[ratio["observed"].cummax().eq(ratio["observed"])].copy()
    weeks = ratio["observed"].dt.to_period("W-SUN")
    weekly = ratio.assign(week=weeks).drop_duplicates("week", keep="first").set_index("week").sort_index()
    weekly = weekly.reindex(pd.period_range(weekly.index[0], weekly.index[-1], freq="W-SUN"))
    value = weekly["value"]
    rank = value.rolling(156, min_periods=104).rank(pct=True)
    weekly["rank"] = rank
    changes = [f"change_{w}" for w in MOMENTUM_WEEKS]
    for w in MOMENTUM_WEEKS:
        weekly[f"change_{w}"] = value.pct_change(w, fill_method=None)
    weekly["stress_fraction"] = rank.le(.30).where(rank.notna()).astype(float).rolling(26, min_periods=20).mean()
    aligned = pd.merge_asof(
        pd.DataFrame({"date": prices.index}),
        weekly.dropna(subset=["available"]).sort_values("available"),
        left_on="date", right_on="available", direction="backward",
    ).set_index("date")
    usable = (aligned.index.to_series() - aligned["observed"]).dt.days.le(28)
    aligned = aligned.where(usable, axis=0)
    aligned["price_ratio_divergence"] = (
        prices.pct_change(65, fill_method=None) - aligned["value"].pct_change(65, fill_method=None)
    )
    aligned["cycle_ready"] = aligned[["rank", *changes]].notna().all(axis=1)
    return aligned[["rank", *changes, "cycle_ready", *FEATURES]]


def adjusted(human, design, params):
    residual = .8 * np.tanh(design @ params)
    residual[~np.isfinite(residual)] = 0.0
    amounts = np.where(human > 0, np.clip(human + residual, np.where(human > 1., 1.01, 0.), 2),
                       np.where(human < 0, np.clip(human + residual, -1, -.05), 0))
    return pd.Series(amounts, index=human.index, name="residual_policy")


def fit_residual(prices, inputs, settings, cutoff, rng):
    past = prices.loc[prices.index < cutoff]
    split = cutoff - pd.Timedelta(days=380)
    train = past.loc[past.index < split]
    validation = past.loc[past.index >= split]
    if len(train) < 2 or len(validation) < 2 or train.index[-1] < train.index[0] + pd.DateOffset(years=3):
        return None, {"status": "insufficient_history"}
    train_x = inputs.loc[train.index, FEATURES].dropna()
    if train_x.empty:
        return None, {"status": "no_training_features"}
    mean = train_x.mean()
    scale = train_x.std(ddof=0).replace(0, 1)

    def window(dates):
        origin = past.index.get_loc(dates[0]) - 1
        x = inputs.loc[past.index[origin]:dates[-1]].iloc[:-1]
        human = x["human"].fillna(0.0)
        design = make_design(x, mean, scale)
        benchmark = simulate_cycle(past, dates, human, settings, record=False, annualize=False)[1]

        def score(params):
            amounts = adjusted(human, design, params)
            stats = simulate_cycle(past, dates, amounts, settings, record=False, annualize=False)[1]
            gain = stats["total_return"] - benchmark["total_return"]
            if stats["max_drawdown"] > benchmark["max_drawdown"] + 1e-12:
                return -math.inf, gain
            # Only charge for changes actually proposed, not residuals clipped away by regime limits.
            penalty = .02 * float(np.mean((amounts - human) ** 2))
            return gain - penalty, gain

        return score

    train_scores = [window(train.index[part]) for part in np.array_split(np.arange(1, len(train)), 3)]
    candidates = [np.zeros(len(FEATURES) + 1), *rng.normal(0, .35, (24, len(FEATURES) + 1))]
    ranked = []
    for candidate in candidates:
        scores = [score(candidate)[0] for score in train_scores]
        ranked.append((float(np.median(scores)) if all(math.isfinite(s) for s in scores) else -math.inf, candidate))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    validate = window(validation.index)
    best, params, gain = 0.0, None, 0.0
    for score, candidate in ranked[:5]:
        if score <= 0:
            break
        val_score, val_gain = validate(candidate)
        if val_score > best + 1e-12:
            best, params, gain = val_score, candidate, val_gain
    audit = {
        "status": "human_fallback" if params is None else "residual_enabled",
        "train_start": str(train.index[1].date()), "train_end": str(train.index[-1].date()),
        "validation_start": str(validation.index[0].date()), "validation_end": str(validation.index[-1].date()),
        "validation_excess_return": gain, "validation_score": best,
    }
    if params is None:
        return None, audit
    audit.update(mean=mean.to_dict(), scale=scale.to_dict(), params=params.tolist())
    return (mean, scale, params), audit


def make_design(inputs, mean, scale):
    x = ((inputs[FEATURES] - mean) / scale).clip(-3, 3).to_numpy()
    return np.column_stack((x, np.ones(len(x))))


def evaluate_groups(prices, policies, settings):
    signal_dates = policies["human"].index
    origin = prices.index[prices.index.get_loc(signal_dates[0]) + 1]
    start = origin
    fixed = pd.Series(1 / (1 + settings["fee_rate"]), index=signal_dates)
    policies = {"fixed": fixed, **policies}
    comparisons = {"human_vs_fixed": ("human", "fixed"), "human_vs_default": ("human", "human_default")}
    if "residual" in policies:
        comparisons["residual_vs_human"] = ("residual", "human")
    curves = {key: [] for key in policies}
    groups = []
    while start <= prices.index[-1]:
        end = origin + pd.DateOffset(years=GROUP_YEARS * (len(groups) + 1))
        left, right = prices.index.searchsorted([start, end])
        dates = prices.index[left:right]
        if dates.empty:
            raise ValueError(f"周期 {start.date()} 至 {end.date()} 没有目标交易日")
        key = f"T{len(groups) + 1}"
        metrics = {}
        for policy, signals in policies.items():
            curve, metrics[policy] = simulate_cycle(prices, dates, signals, settings)
            curves[policy].append(curve.assign(group=key))
        groups.append({
            "group": key, "start": str(dates[0].date()), "end": str(dates[-1].date()),
            "complete": end <= prices.index[-1], "metrics": metrics,
            "comparisons": {name: compare_metrics(metrics[a], metrics[b]) for name, (a, b) in comparisons.items()},
        })
        start = end

    complete = [group for group in groups if group["complete"]]
    summary = {}
    for name in comparisons:
        rows = [group["comparisons"][name] for group in complete]
        gains = [row["excess_total_return"] for row in rows]
        summary[name] = {
            "wins": sum(gain > 1e-12 for gain in gains),
            "median_excess_return": float(np.median(gains)) if gains else None,
            "worst_excess_return": min(gains) if gains else None,
            "median_drawdown_reduction": float(np.median([r["drawdown_reduction"] for r in rows])) if rows else None,
        }
    return {key: pd.concat(parts) for key, parts in curves.items()}, {
        "group_years": GROUP_YEARS, "complete_groups": len(complete), "groups": groups,
        "group_summary": summary,
    }


def walk_forward(prices, inputs, settings, *, with_residual=False, progress=None):
    ready = inputs.loc[inputs["cycle_ready"]]
    if ready.empty:
        raise ValueError("没有足够的共同有效历史，无法构建周期信号")
    prices = prices.loc[ready.index[0]:]
    inputs = inputs.loc[prices.index]
    anchors = prices.index.to_series().groupby(prices.index.to_period("W-FRI")).last()
    training_end = prices.index.searchsorted(prices.index[0] + pd.DateOffset(years=3))
    if training_end >= len(prices):
        raise ValueError("周期信号预热后，至少需要三年内层训练")
    earliest = prices.index[training_end] + pd.Timedelta(days=381)
    anchors = pd.DatetimeIndex(anchors[(anchors >= earliest) & (anchors < prices.index[-1])])[::26]
    if anchors.empty:
        raise ValueError("周期信号预热后，至少需要三年内层训练、380 日验证及样本外行情")

    original = human_signals(inputs, DEFAULT).fillna(0.).loc[anchors[0]:]
    human = original.copy()
    residual = human.copy()
    folds = []
    rng = np.random.default_rng(42)
    for start, end in zip(anchors, [*anchors[1:], prices.index[-1] + pd.Timedelta(days=1)]):
        if progress:
            progress({"stage": "fold", "fold": len(folds) + 1, "total": len(anchors)})
        dates = human.index[(human.index >= start) & (human.index < end)]
        train = prices.loc[prices.index < start - pd.Timedelta(days=380)]
        selected, rule_audit = select_human(train, inputs.loc[train.index], settings)
        frozen = inputs.assign(human=human_signals(inputs, selected))
        human.loc[dates] = frozen.loc[dates, "human"].fillna(0.)
        fold = {"signal_start": str(start.date()), "signal_end": str(dates[-1].date()), "human": rule_audit}
        if with_residual:
            fitted, fold["residual"] = fit_residual(prices, frozen, settings, start, rng)
            residual.loc[dates] = human.loc[dates]
            if fitted is not None:
                mean, scale, params = fitted
                residual.loc[dates] = adjusted(human.loc[dates], make_design(frozen.loc[dates], mean, scale), params)
        folds.append(fold)

    policies = {"human_default": original, "human": human}
    if with_residual:
        policies["residual"] = residual
    curves, report = evaluate_groups(prices, policies, settings)
    signals = pd.DataFrame(policies) * DAILY_BASE
    signals["cycle_data_available"] = inputs.loc[human.index, "cycle_ready"]
    return curves, signals, {
        **report,
        "latest_signal": {
            "signal_date": str(signals.index[-1].date()),
            "cycle_data_available": bool(signals["cycle_data_available"].iloc[-1]),
            "amount_yuan": {key: float(signals[key].iloc[-1]) for key in policies},
        },
        "folds": folds,
    }


def run_cycle(root, report_dir, output, *, as_of=None, with_residual=False, progress=None):
    cfg, _ = load_config(root / "dca_config.json")
    target_spec = cfg["target"] if report_dir is None else {**cfg["target"], "path": str(report_dir / "livestock.csv")}
    report_dir = report_dir if report_dir is not None else root / "reports"
    target = read_series(target_spec, root).set_index("observed")["value"].sort_index()
    if as_of:
        target = target.loc[:pd.Timestamp(as_of)]
    if target.empty:
        raise ValueError("截止日前没有目标价格")
    ratio = read_series({"path": str(report_dir / f"{RATIO_COLUMN}.csv"), "column": RATIO_COLUMN,
                         "lag_days": 7}, root)
    ratio = ratio.loc[ratio["available"].le(target.index[-1])]
    if ratio.empty:
        raise ValueError("截止日前没有已可用的周频研究比值")
    if progress:
        progress({"stage": "features"})
    curves, signals, report = walk_forward(target, cycle_inputs(target, ratio), cfg["execution"],
                                           with_residual=with_residual, progress=progress)
    report["ratio_source"] = RATIO_COLUMN
    report["ratio_lag_days"] = 7
    report["fee_rate"] = cfg["execution"]["fee_rate"]
    if progress:
        progress({"stage": "save"})
    output.mkdir(parents=True, exist_ok=True)
    for key, curve in curves.items():
        curve.to_csv(output / f"{key}.csv", encoding="utf-8-sig")
    signals.to_csv(output / "signals.csv", index_label="date", encoding="utf-8-sig")
    write_json(output / "summary.json", report)
    return report


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="独立猪周期定投与残差对照实验")
    parser.add_argument("--as-of", help="数据截止日 YYYY-MM-DD；默认本地价格最新观测")
    parser.add_argument("--with-residual", action="store_true", help="额外运行 AI 微调对照")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    args.output = args.output or root / "reports" / ("cycle_residual" if args.with_residual else "cycle_human")
    try:
        report = run_cycle(root, None, args.output, as_of=args.as_of, with_residual=args.with_residual)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"错误：{exc}\n")
    print(json.dumps({"output": str(args.output), **{k: v for k, v in report.items() if k != "folds"}},
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
