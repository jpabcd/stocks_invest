"""显式配置：所有相对路径相对于配置文件，而不是终端目录。"""

import copy
import json
import math
from pathlib import Path


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    validate_config(config)
    return config, path.parent


def validate_config(config):
    names = set()
    for spec in [config["target"], *config["references"]]:
        for key in ("name", "path", "column", "max_age_days"):
            if key not in spec:
                raise ValueError(f"数据配置缺少 {key}")
        if not spec["name"] or spec["name"] in names:
            raise ValueError("数据 name 必须非空且唯一")
        names.add(spec["name"])
        if spec["max_age_days"] < 0 or spec.get("lag_days", 0) < 0:
            raise ValueError("延迟和有效期不能为负")
        if "interpolat" in spec["path"].lower() or Path(spec["path"]).stem in {
            "hog_weekly_daily", "hog_weekly_corn_futures_ratio_daily"
        }:
            raise ValueError("不能使用包含未来端点的插值数据")
    for spec in config["references"]:
        if "lag_days" not in spec:
            raise ValueError("参考数据必须显式指定 lag_days；未知发布时间建议至少7天并做敏感性测试")
    for key in ("horizon_sessions", "min_train_weeks", "refit_weeks", "iterations", "depth"):
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
    if config["min_train_weeks"] < 26 or config["depth"] > 6:
        raise ValueError("至少26个训练周，树深不得超过6")
    e = config["execution"]
    if e["frequency"] not in ("daily", "weekly", "monthly"):
        raise ValueError("frequency 必须为 daily、weekly 或 monthly")
    if e.get("base_period", "execution") not in ("trading_day", "execution"):
        raise ValueError("base_period 必须为 trading_day 或 execution")
    if e.get("execution_mode", "target_weight") not in ("target_weight", "continuous_dca"):
        raise ValueError("execution_mode 必须为 target_weight 或 continuous_dca")
    if not 0 < e.get("dca_tilt_band", .05) <= 1:
        raise ValueError("dca_tilt_band必须位于(0,1]")
    for key, value in e.items():
        if key not in ("frequency", "base_period", "execution_mode") and (not math.isfinite(value) or value < 0):
            raise ValueError(f"execution.{key} 必须为非负有限数")
    if e["base"] <= 0 or not 0 <= e["neutral_weight"] <= e["max_weight"] <= 1:
        raise ValueError("base 必须为正，仓位须满足 0 <= neutral <= max <= 1")
    if not 0 < e["max_trade_fraction"] <= 1 or not 0 <= e["fee_rate"] < 1 or e["deadband"] > 1:
        raise ValueError("调仓比例、费率或 deadband 超出范围")
    if not math.isfinite(config["cash_annual_rate"]) or not 0 <= config["cash_annual_rate"] <= 1:
        raise ValueError("现金年利率必须位于[0,1]，为假设而非保证收益")
    if config.get("objective", "maximize_xirr") != "maximize_xirr":
        raise ValueError("新训练仅支持maximize_xirr策略目标")
    candidates = config.get("policy_search_candidates", 48)
    if isinstance(candidates, bool) or not isinstance(candidates, int) or not 8 <= candidates <= 128:
        raise ValueError("policy_search_candidates必须为8至128的整数")
    if not 0 <= e.get("min_weight", 0.1) < e["max_weight"]:
        raise ValueError("最小仓位必须小于最大仓位")
    for key, default in (("max_cash_buy_fraction", 0.25), ("max_holding_sell_fraction", 0.1)):
        if not 0 < e.get(key, default) < 1:
            raise ValueError(f"{key}必须严格介于0与1之间，禁止单次全买/全卖")
    for key, default in (("max_buy_base_multiple", 2.0), ("max_sell_base_multiple", 1.0)):
        if not 0 < e.get(key, default) <= 5:
            raise ValueError(f"{key}必须位于(0,5]")


def resolve(root, path):
    return (Path(root) / path).resolve()


def execution_config(config, **overrides):
    result = copy.deepcopy(config["execution"])
    result.update({k: v for k, v in overrides.items() if v is not None})
    check = copy.deepcopy(config)
    check["execution"] = result
    validate_config(check)
    return result