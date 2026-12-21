"""显式配置：固定 1 元/交易日 标准，所有相对路径相对于配置文件目录解析。"""

import copy
import json
import math
from pathlib import Path

from .objective import DEFAULT_OBJECTIVE


DAILY_BASE = 1.0

TOP_KEYS = {"target", "references", "walk_forward", "execution", "output_dir"}
OPTIONAL_TOP_KEYS = {"objective"}
OBJECTIVE_KEYS = {"horizon", "lam_buy", "lam_sell", "entry_lag", "back_weighted"}
TARGET_KEYS = {"name", "path", "column", "max_age_days"}
REFERENCE_KEYS = {"name", "path", "column", "lag_days", "max_age_days", "positive"}
WALK_FORWARD_KEYS = {"min_train_weeks", "refit_weeks", "validation_days", "search_candidates"}
EXECUTION_KEYS = {
    "min_weight", "neutral_weight", "max_weight", "tilt_band",
    "max_buy_multiple", "max_sell_multiple",
    "max_cash_buy_fraction", "max_holding_sell_fraction", "max_trade_fraction",
    "fee_rate", "cash_annual_rate",
}
BLOCKED_STEMS = {"hog_weekly_daily", "hog_weekly_corn_futures_ratio_daily", "pork_wholesale"}


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    validate_config(config)
    return config, path.parent


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("配置必须为 JSON 对象")
    missing_top = TOP_KEYS - set(config)
    extra_top = set(config) - TOP_KEYS - OPTIONAL_TOP_KEYS
    if missing_top or extra_top:
        raise ValueError(f"顶层配置字段必须为 {sorted(TOP_KEYS)}（可选 {sorted(OPTIONAL_TOP_KEYS)}）；缺少={sorted(missing_top)}，多余={sorted(extra_top)}")
    if not isinstance(config["output_dir"], str) or not config["output_dir"].strip():
        raise ValueError("output_dir 必须为非空字符串")
    if not isinstance(config["target"], dict) or set(config["target"]) != TARGET_KEYS:
        raise ValueError(f"target 字段必须严格为 {sorted(TARGET_KEYS)}")
    if not isinstance(config["references"], list):
        raise ValueError("references 必须为列表")

    names = set()
    for index, spec in enumerate([config["target"], *config["references"]]):
        if not isinstance(spec, dict):
            raise ValueError("数据项配置必须为对象")
        is_ref = index > 0
        if is_ref:
            required = {"name", "path", "column", "lag_days", "max_age_days"}
            if not required.issubset(spec) or set(spec) - REFERENCE_KEYS:
                raise ValueError("参考数据必须显式指定 name, path, column, lag_days, max_age_days（可选 positive）")
            if "positive" in spec and not isinstance(spec["positive"], bool):
                raise ValueError("positive 必须为布尔值")
            if not _is_int(spec["lag_days"]) or spec["lag_days"] < 0:
                raise ValueError("lag_days 必须为非负整数")
        if not all(isinstance(spec[k], str) and spec[k].strip() for k in ("name", "path", "column")):
            raise ValueError("数据 name, path, column 必须为非空字符串")
        if spec["name"] in names:
            raise ValueError(f"数据 name 必须唯一：{spec['name']}")
        names.add(spec["name"])
        if not _is_int(spec["max_age_days"]) or spec["max_age_days"] < 0:
            raise ValueError("max_age_days 必须为非负整数")
        if is_ref and spec["max_age_days"] < spec["lag_days"]:
            raise ValueError(f"{spec['name']}: max_age_days 不能小于 lag_days")
        if "interpolat" in spec["path"].lower() or Path(spec["path"]).stem in BLOCKED_STEMS:
            raise ValueError("不能使用包含未来端点的插值数据或已废弃序列")

    wf = config["walk_forward"]
    if not isinstance(wf, dict) or set(wf) != WALK_FORWARD_KEYS:
        raise ValueError(f"walk_forward 字段必须严格为 {sorted(WALK_FORWARD_KEYS)}")
    for key in WALK_FORWARD_KEYS:
        if not _is_int(wf[key]) or wf[key] < 1:
            raise ValueError(f"walk_forward.{key} 必须为正整数")
    if wf["min_train_weeks"] < 26:
        raise ValueError("walk_forward.min_train_weeks 至少为 26 周")
    if wf["validation_days"] < 365:
        raise ValueError("walk_forward.validation_days 至少为 365 天，以保证至少一年内层验证")
    if not 8 <= wf["search_candidates"] <= 128:
        raise ValueError("walk_forward.search_candidates 必须位于 [8, 128]")

    e = config["execution"]
    if not isinstance(e, dict):
        raise ValueError("execution 必须为对象")
    if {"base", "base_period", "frequency", "execution_mode", "initial_cash", "initial_equity"} & set(e):
        raise ValueError("base 已统一固定为 1 元/交易日 标准，不再支持自定义 base、频率、期初资金或旧执行模式")
    if set(e) != EXECUTION_KEYS:
        raise ValueError(f"execution 字段必须严格为 {sorted(EXECUTION_KEYS)}")
    for key, value in e.items():
        if not _is_number(value) or value < 0:
            raise ValueError(f"execution.{key} 必须为非负有限数")
    if not (0 <= e["min_weight"] <= e["neutral_weight"] <= e["max_weight"] <= 1 and e["min_weight"] < e["max_weight"]):
        raise ValueError("仓位须满足 0 <= min_weight <= neutral_weight <= max_weight <= 1 且 min_weight < max_weight")
    if not 0 < e["tilt_band"] <= 1:
        raise ValueError("execution.tilt_band 必须位于 (0, 1]")
    for key in ("max_buy_multiple", "max_sell_multiple"):
        if not 0 < e[key] <= 5:
            raise ValueError(f"execution.{key} 必须位于 (0, 5]")
    for key in ("max_cash_buy_fraction", "max_holding_sell_fraction"):
        if not 0 < e[key] < 1:
            raise ValueError(f"execution.{key} 必须严格介于 0 与 1 之间，禁止单次全买或全卖")
    if not 0 < e["max_trade_fraction"] <= 1:
        raise ValueError("execution.max_trade_fraction 必须位于 (0, 1]")
    if not 0 <= e["fee_rate"] < 1:
        raise ValueError("execution.fee_rate 必须位于 [0, 1)")
    if not 0 <= e["cash_annual_rate"] <= 1:
        raise ValueError("execution.cash_annual_rate 必须位于 [0, 1]")

    if "objective" in config:
        obj = config["objective"]
        if not isinstance(obj, dict):
            raise ValueError("objective 必须为 JSON 对象")
        extra_obj = set(obj) - OBJECTIVE_KEYS
        if extra_obj:
            raise ValueError(f"objective 仅支持字段 {sorted(OBJECTIVE_KEYS)}；多余={sorted(extra_obj)}")
        if "horizon" in obj and (not _is_int(obj["horizon"]) or not 1 <= obj["horizon"] <= 1500):
            raise ValueError("objective.horizon 必须为位于 [1, 1500] 的整数")
        for key in ("lam_buy", "lam_sell"):
            if key in obj and (not _is_number(obj[key]) or not 0 <= obj[key] <= 10):
                raise ValueError(f"objective.{key} 必须位于 [0, 10]")
        if "entry_lag" in obj and (not _is_int(obj["entry_lag"]) or not 0 <= obj["entry_lag"] <= 10):
            raise ValueError("objective.entry_lag 必须为位于 [0, 10] 的整数")
        if "back_weighted" in obj and not isinstance(obj["back_weighted"], bool):
            raise ValueError("objective.back_weighted 必须为布尔值")


def resolve(root, path):
    return (Path(root) / path).resolve()


def objective_config(config):
    result = copy.deepcopy(DEFAULT_OBJECTIVE)
    result.update(config.get("objective", {}))
    return result


def execution_config(config, **overrides):
    result = copy.deepcopy(config["execution"])
    result.update({k: v for k, v in overrides.items() if v is not None})
    check = copy.deepcopy(config)
    check["execution"] = result
    validate_config(check)
    return result