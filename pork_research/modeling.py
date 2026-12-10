"""本机可视化适配层：只接受服务端目录ID，不接受浏览器路径或任意配置。"""

from copy import deepcopy
from datetime import date
import json
import math
from pathlib import Path
import re
import threading

import pandas as pd

from .catalog import DERIVED_SPECS, SPECS
from .locking import data_lock


MODEL_ID = re.compile(r"[0-9]{8}T[0-9]{6}_[0-9]{6}Z")
BLOCKED = {"hog_weekly_daily", "hog_weekly_corn_futures_ratio_daily", "pork_wholesale"}


class ModelInputError(ValueError):
    """Only explicit, path-free messages from this class may be sent to a browser."""


def number(value, name, minimum=0, maximum=1e12):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ModelInputError(f"{name} 数值无效或超出允许范围")
    return value


class ModelManager:
    def __init__(self, config, root=None, trainer=None, predictor=None):
        self.root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
        self.report_dir = Path(config["report_dir"]).resolve()
        self.data_dir = Path(config.get("data_dir", self.report_dir / ".local-data")).resolve()
        self.output_dir = self.data_dir / "dca_model"
        self.trainer, self.predictor = trainer, predictor
        self._lock = threading.Lock()
        self._thread = None
        self._status = {"state": "idle", "running": False, "operation": None,
                        "progress": {}, "result": None, "error": None}

    def status(self):
        with self._lock:
            return deepcopy(self._status)

    def wait(self, timeout=None):
        if self._thread is not None:
            self._thread.join(timeout)

    def catalog(self):
        rows = []
        for key, spec in {**SPECS, **DERIVED_SPECS}.items():
            filename = "spreads.csv" if key in {"earnings_spread_pp", "dividend_spread_pp"} else f"{key}.csv"
            path = self.report_dir / filename
            if not path.is_file() or path.is_symlink():
                continue
            column = "value" if key in SPECS else key
            try:
                frame = pd.read_csv(path, usecols=["date", column])
                values = pd.to_numeric(frame[column], errors="coerce")
                dates = pd.to_datetime(frame["date"], errors="coerce")
                positive = key not in {"earnings_spread_pp", "dividend_spread_pp"}
                invalid = values.isna() | values.isin([float("inf"), float("-inf")]) | dates.isna()
                if positive:
                    invalid |= values.le(0)
                reason = ("含未来端点插值或已废弃，不允许训练" if key in BLOCKED else
                          "数据为空、含无效值或重复日期" if frame.empty or invalid.any() or dates.duplicated().any() else "")
                rows.append({"key": key, "name": spec.name, "column": column, "unit": spec.unit,
                             "frequency": spec.frequency, "rows": len(frame),
                             "first": None if dates.dropna().empty else str(dates.min().date()),
                             "last": None if dates.dropna().empty else str(dates.max().date()),
                             "enabled": not reason and key != "livestock", "reason": reason,
                             "lag_days": 7, "max_age_days": 28, "positive": positive})
            except (OSError, ValueError, KeyError):
                continue
        return rows

    def _model_path(self, model_id):
        if not isinstance(model_id, str) or not MODEL_ID.fullmatch(model_id):
            raise ModelInputError("模型ID无效，请在列表中选择")
        path = self.output_dir / model_id
        if path.is_symlink() or not (path / "manifest.json").is_file():
            raise ModelInputError("模型不存在，请刷新模型列表")
        return path

    def _manifest(self, model_id):
        manifest = json.loads((self._model_path(model_id) / "manifest.json").read_text(encoding="utf-8"))
        # 模型文件只能由本机可信模块生成；网页不能指定模型内的输入文件。
        if manifest.get("schema_version") not in (1, 2):
            raise ModelInputError("不支持该模型版本")
        return manifest

    def models(self):
        result = []
        if self.output_dir.is_dir():
            for path in sorted(self.output_dir.iterdir(), reverse=True):
                if not MODEL_ID.fullmatch(path.name):
                    continue
                try:
                    m = self._manifest(path.name)
                    result.append({"id": path.name, "as_of": m["as_of"],
                                   "references": m["reference_selection"], "train_samples": m["train_samples"],
                                   "metrics": m["metrics"], "frequency": m["config"]["execution"]["frequency"],
                                   "base": m["config"]["execution"]["base"],
                                   "base_period": m["config"]["execution"].get("base_period", "execution"),
                                   "execution_mode": m["config"]["execution"].get("execution_mode", "target_weight"),
                                   "training_objective": m.get("training_objective", "prediction_rmse")})
                except (OSError, ValueError, KeyError):
                    continue
        return result

    def details(self, model_id):
        manifest = self._manifest(model_id)
        curves = []
        account_history = None
        primary_frame = None
        path = self._model_path(model_id)
        keys = ("policy", "catboost", "ridge", "fixed_dca") if manifest["schema_version"] >= 2 else ("catboost", "ridge", "fixed_dca")
        for key in keys:
            frame = pd.read_csv(path / f"backtest_{key}.csv")
            # 旧模型也可从已保存现金流推导这些显示列，不重跑、不改变其本金口径。
            frame["profit"] = frame["wealth"] - frame["contributions"]
            frame["cumulative_buy"] = frame["amount"].clip(lower=0).cumsum()
            frame["cumulative_sell"] = -frame["amount"].clip(upper=0).cumsum()
            if account_history is None:
                primary_frame = frame.set_index(pd.to_datetime(frame["date"]))
                # 每日资金图及CSV必须保留全部日期，不能抽样漏掉入金或买卖尖峰。
                fields = ("date", "injection", "contributions", "amount", "cumulative_buy", "cumulative_sell",
                          "profit", "wealth", "cash", "equity", "fee")
                account_history = {"strategy": key, **{column: frame[column].tolist() for column in fields}}
            # 控制响应体：展示最多约1000个点，保留最后一点。
            indices = list(range(0, len(frame), max(1, len(frame) // 1000)))
            if len(frame) and (len(frame) - 1) not in indices:
                indices.append(len(frame) - 1)
            frame = frame.iloc[indices]
            curves.append({"key": key, "dates": frame["date"].tolist(),
                           "wealth": frame["wealth"].tolist(), "unit_nav": frame["unit_nav"].tolist(),
                           "profit": frame["profit"].tolist()})
        importance = pd.read_csv(path / "feature_importance.csv").head(20).to_dict("records")
        decision_evaluation = None
        if manifest.get("decision_evaluation", {}).get("available"):
            summary = json.loads((path / "decision_summary.json").read_text(encoding="utf-8"))
            decisions = pd.read_csv(path / "decision_log.csv")
            if "execution_reason" not in decisions:
                from dca_model.attribution import explain_decisions

                decisions = explain_decisions(decisions, primary_frame, manifest["config"]["execution"])
            # 最多约五千行；按期限等距抽样图表，最新日志保留，不把NaN发给浏览器。
            sampled = []
            for _, group in decisions.groupby("horizon_months", sort=True):
                stride = max(1, (len(group) + 999) // 1000)
                sampled.append(pd.concat([group.iloc[::stride], group.tail(30)]).drop_duplicates())
            rows = pd.concat(sampled) if sampled else decisions
            decision_evaluation = {"summary": summary,
                                   "records": json.loads(rows.to_json(orient="records", double_precision=12))}
        return {"id": model_id, "metrics": manifest["metrics"], "curves": curves,
            "account_history": account_history,
                "decision_evaluation": decision_evaluation,
                "references": manifest["reference_selection"], "train_samples": manifest["train_samples"],
                "as_of": manifest["as_of"], "warnings": manifest["warnings"],
                "importance": importance, "frequency": manifest["config"]["execution"]["frequency"],
                "base": manifest["config"]["execution"]["base"],
                "training_objective": manifest.get("training_objective", "prediction_rmse"),
                "policy_status": manifest.get("policy_status", "legacy"),
                "execution": manifest["config"]["execution"]}

    def prepare(self, operation, payload, today):
        if not isinstance(payload, dict):
            raise ModelInputError("请求必须是JSON对象")
        allowed = {"references", "frequency", "base", "as_of", "max_buy_base_multiple", "max_sell_base_multiple", "execution_mode"} if operation == "train" else {"model_id", "cash", "equity", "base", "as_of"}
        if set(payload) - allowed:
            raise ModelInputError("请求包含不允许的字段")
        as_of = payload.get("as_of") or today
        try:
            if not isinstance(as_of, str) or date.fromisoformat(as_of).isoformat() != as_of or as_of > today:
                raise ValueError()
        except ValueError:
            raise ModelInputError("截止日必须为不晚于今天的 YYYY-MM-DD") from None
        if operation == "predict":
            model_id = payload.get("model_id")
            self._manifest(model_id)
            cash, equity = payload.get("cash"), payload.get("equity")
            if (cash is None) != (equity is None):
                raise ModelInputError("现金和持仓市值需要同时填写，或同时留空")
            if cash is not None:
                number(cash, "现金")
                number(equity, "持仓市值")
            base = payload.get("base")
            if base is not None:
                number(base, "基准投入", 0.01)
            return {"model_id": model_id, "as_of": as_of, "cash": cash, "equity": equity, "base": base}
        from dca_model.config import load_config, validate_config

        config, _ = load_config(self.root / "dca_config.json")
        config["target"] = {**config["target"], "path": str(self.report_dir / "livestock.csv")}
        config["output_dir"] = str(self.output_dir)
        references = payload.get("references")
        if not isinstance(references, list) or len(references) > 24:
            raise ModelInputError("请明确选择参考数据（最多24条），也可保留空列表")
        catalog = {row["key"]: row for row in self.catalog()}
        config["references"] = []
        seen = set()
        for item in references:
            if not isinstance(item, dict) or set(item) != {"key", "lag_days", "max_age_days"}:
                raise ModelInputError("参考数据格式无效")
            key = item["key"]
            if not isinstance(key, str) or key in seen or key not in catalog or not catalog[key]["enabled"]:
                raise ModelInputError("参考数据不可用或重复，请重新选择")
            seen.add(key)
            lag, age = item["lag_days"], item["max_age_days"]
            for value in (lag, age):
                if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 180:
                    raise ModelInputError("延迟和有效期必须为0至180的整数")
            if age < lag:
                raise ModelInputError("有效期不能小于发布延迟")
            row = catalog[key]
            filename = "spreads.csv" if key in {"earnings_spread_pp", "dividend_spread_pp"} else f"{key}.csv"
            config["references"].append({"name": key, "path": str(self.report_dir / filename),
                                          "column": row["column"], "lag_days": lag,
                                          "max_age_days": age, "positive": row["positive"]})
        frequency = payload.get("frequency", config["execution"]["frequency"])
        if frequency not in ("daily", "weekly", "monthly"):
            raise ModelInputError("请选择每日、每周或每月执行")
        config["execution"]["frequency"] = frequency
        config["execution"]["base_period"] = "trading_day"
        mode = payload.get("execution_mode", config["execution"].get("execution_mode", "continuous_dca"))
        if mode not in ("continuous_dca", "target_weight"):
            raise ModelInputError("请选择持续定投或目标仓位再平衡")
        config["execution"]["execution_mode"] = mode
        config["execution"].setdefault("dca_tilt_band", .05)
        config["execution"]["base"] = number(payload.get("base", config["execution"]["base"]), "基准投入", 0.01)
        for key, default in (("max_buy_base_multiple", 2.0), ("max_sell_base_multiple", 1.0)):
            config["execution"][key] = number(payload.get(key, config["execution"].get(key, default)), "单期base倍数", 0.1, 5)
        validate_config(config)
        return {"config": config, "as_of": as_of}

    def start(self, operation, prepared):
        with self._lock:
            if self._status["running"]:
                return None
            self._status = {"state": "running", "running": True, "operation": operation,
                            "progress": {"stage": "preparing"}, "result": None, "error": None}
            accepted = deepcopy(self._status)
            self._thread = threading.Thread(target=self._run, args=(operation, deepcopy(prepared)), daemon=True)
            try:
                self._thread.start()
            except Exception:
                self._thread = None
                self._status.update(state="failed", running=False, error="无法启动模型任务，请重试。")
                raise
            return accepted

    def _progress(self, event):
        safe = {"stage": event.get("stage") if event.get("stage") in {"features", "fold", "save"} else "preparing"}
        for key in ("fold", "completed", "total"):
            if isinstance(event.get(key), int):
                safe[key] = event[key]
        with self._lock:
            self._status["progress"] = safe

    def _run(self, operation, prepared):
        try:
            from dca_model.training import predict, train

            # 阻止另一进程的采集/导出在本次训练读取中途替换CSV。
            with data_lock(self.data_dir):
                if operation == "train":
                    trainer = self.trainer or train
                    output, _ = trainer(prepared["config"], self.root, prepared["as_of"], progress=self._progress)
                    result = {"model_id": output.name, "details": self.details(output.name)}
                else:
                    predictor = self.predictor or predict
                    result = predictor(self._model_path(prepared["model_id"]), self.root, prepared["as_of"],
                                       cash=prepared["cash"], equity=prepared["equity"], base=prepared["base"])
            error = None
        except Exception as exc:
            result = None
            # 不把原始异常/磁盘路径暴露给浏览器。
            if isinstance(exc, ImportError):
                error = "模型依赖缺失，请在项目环境安装 dca_model 的依赖后重启。"
            elif isinstance(exc, ValueError) and "共同有效历史太短" in str(exc):
                error = "所选参考数据共同有效历史太短。请取消短历史数据，保留至少约4年的共同覆盖后重试。"
            elif isinstance(exc, ValueError) and ("过期" in str(exc) or "数据不足" in str(exc)):
                error = "最新目标或参考数据已过期/不足。请更新数据并核对所选序列的有效期。"
            elif isinstance(exc, ValueError) and "未来训练" in str(exc):
                error = "预测截止日早于该模型训练日，请选择更早的模型或调整日期。"
            elif isinstance(exc, RuntimeError) and "已有更新" in str(exc):
                error = "数据正被其他进程更新，请等待完成后重试。"
            else:
                error = "模型操作失败。请检查所选数据、依赖与模型文件后重试；不会自动交易。"
        with self._lock:
            self._status.update(state="failed" if error else "succeeded", running=False, result=result, error=error)