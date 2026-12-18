"""本机可视化适配层：统一 1 元/交易日 标准，只接受服务端目录 ID 与受控参数。"""

from copy import deepcopy
from datetime import date
import json
import math
from pathlib import Path
import re
import threading

import pandas as pd

from dca_model.config import BLOCKED_STEMS, DAILY_BASE
from dca_model.portfolio import simulate
from dca_model.training import SCHEMA_VERSION
from .catalog import DERIVED_SPECS, SPECS
from .locking import data_lock


MODEL_ID = re.compile(r"[0-9]{8}T[0-9]{6}_[0-9]{6}Z")


class ModelInputError(ValueError):
    """Only explicit, path-free messages from this class may be sent to a browser."""


def number(value, name, minimum=0.0, maximum=1e12):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ModelInputError(f"{name} 数值无效或超出允许范围")
    return float(value)


class ModelManager:
    def __init__(self, config, root=None, trainer=None, predictor=None):
        self.root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
        self.report_dir = Path(config["report_dir"]).resolve()
        self.data_dir = Path(config.get("data_dir", self.report_dir / ".local-data")).resolve()
        self.output_dir = self.data_dir / "dca_model"
        self.trainer, self.predictor = trainer, predictor
        self._lock = threading.Lock()
        self._thread = None
        self._status = {
            "state": "idle",
            "running": False,
            "operation": None,
            "progress": {},
            "result": None,
            "error": None,
        }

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
            column = "value" if key in SPECS else key
            positive = key not in {"earnings_spread_pp", "dividend_spread_pp"}
            count, first, last = 0, None, None
            if key in BLOCKED_STEMS:
                reason = "含未来端点插值或已废弃，不允许训练"
            elif not path.is_file() or path.is_symlink():
                reason = "找不到可用的 CSV，请先更新数据"
            else:
                try:
                    frame = pd.read_csv(path, usecols=["date", column])
                    count = len(frame)
                    values = pd.to_numeric(frame[column], errors="coerce")
                    dates = pd.to_datetime(frame["date"], errors="coerce", utc=True).dt.normalize()
                    invalid = values.isna() | values.isin([float("inf"), float("-inf")]) | dates.isna()
                    if positive:
                        invalid |= values.le(0)
                    if dates.notna().any():
                        first, last = str(dates.min().date()), str(dates.max().date())
                    reason = ("CSV 只有表头，没有数据，请先更新数据" if frame.empty else
                              "CSV 含无效数值或日期，或日期重复" if invalid.any() or dates.duplicated().any() else "")
                except (OSError, ValueError):
                    reason = "CSV 无法读取或缺少必要列，请检查数据"
            rows.append({
                "key": key,
                "name": spec.name,
                "column": column,
                "unit": spec.unit,
                "frequency": spec.frequency,
                "rows": count,
                "first": first,
                "last": last,
                "enabled": not reason and key != "livestock",
                "reason": reason,
                "lag_days": 7,
                "max_age_days": 28,
                "positive": positive,
            })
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
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ModelInputError("该模型为旧口径版本，请使用 1 元/天 标准重新训练")
        return manifest

    def models(self):
        result = []
        if self.output_dir.is_dir():
            for path in sorted(self.output_dir.iterdir(), reverse=True):
                if not MODEL_ID.fullmatch(path.name):
                    continue
                try:
                    m = self._manifest(path.name)
                    result.append({
                        "id": path.name,
                        "as_of": m["as_of"],
                        "daily_base": DAILY_BASE,
                        "references": m["reference_selection"],
                        "train_weeks": m["train_weeks"],
                        "oos_start": m["oos_start"],
                        "oos_end": m["oos_end"],
                        "oos_folds": len(m["folds"]),
                        "policy_status": m["policy_status"],
                        "metrics": m["metrics"],
                        "comparison": m["comparison"],
                    })
                except (OSError, ValueError, KeyError, ModelInputError):
                    continue
        return result

    def details(self, model_id):
        manifest = self._manifest(model_id)
        path = self._model_path(model_id)
        policy_frame = pd.read_csv(path / "backtest_policy.csv")
        fixed_frame = pd.read_csv(path / "backtest_fixed_dca.csv")

        fields = (
            "date", "price", "injection", "contributions", "cash", "equity", "wealth",
            "profit", "actual_weight", "reference_weight", "amount", "fee",
            "cumulative_buy", "cumulative_sell", "unit_nav", "drawdown", "reason",
        )
        # JSON 不允许 NaN，首日无信号的 reference_weight 转为 None。
        account_history = {
            "strategy": "policy",
            **{
                col: [None if pd.isna(v) else v for v in policy_frame[col].tolist()]
                for col in fields
            },
        }

        indices = list(range(0, len(policy_frame), max(1, len(policy_frame) // 1000)))
        if len(policy_frame) and (len(policy_frame) - 1) not in indices:
            indices.append(len(policy_frame) - 1)

        curves = []
        frames = [("policy", policy_frame), ("fixed_dca", fixed_frame)]
        if "pure_xirr" in manifest["metrics"]:
            frames.append(("pure_xirr", pd.read_csv(path / "backtest_pure_xirr.csv")))
        for key, frame in frames:
            sub = frame.iloc[indices]
            curves.append({
                "key": key,
                "dates": sub["date"].tolist(),
                "wealth": sub["wealth"].tolist(),
                "profit": sub["profit"].tolist(),
                "unit_nav": sub["unit_nav"].tolist(),
                "contributions": sub["contributions"].tolist(),
            })
        sub_policy = policy_frame.iloc[indices]
        sub_fixed = fixed_frame.iloc[indices]
        excess_curve = {
            "dates": sub_policy["date"].tolist(),
            "excess_profit": (sub_policy["profit"] - sub_fixed["profit"]).tolist(),
        }

        importance = pd.read_csv(path / "feature_importance.csv").head(20).to_dict("records")
        decision_evaluation = None
        if manifest.get("decision_evaluation", {}).get("available"):
            summary = json.loads((path / "decision_summary.json").read_text(encoding="utf-8"))
            decisions = pd.read_csv(path / "decision_log.csv")
            sampled = []
            for _, group in decisions.groupby("horizon_months", sort=True):
                stride = max(1, (len(group) + 999) // 1000)
                sampled.append(pd.concat([group.iloc[::stride], group.tail(30)]).drop_duplicates())
            rows = pd.concat(sampled) if sampled else decisions
            decision_evaluation = {
                "summary": summary,
                "records": json.loads(rows.to_json(orient="records", double_precision=12)),
            }

        config = manifest["config"]
        return {
            "id": model_id,
            "daily_base": DAILY_BASE,
            "as_of": manifest["as_of"],
            "oos_start": manifest["oos_start"],
            "oos_end": manifest["oos_end"],
            "oos_folds": len(manifest["folds"]),
            "train_weeks": manifest["train_weeks"],
            "references": manifest["reference_selection"],
            "training_inputs": {
                "target": {key: config["target"][key] for key in ("name", "column")},
                "references": [{key: spec[key] for key in ("name", "column", "lag_days", "max_age_days")}
                               for spec in config["references"]],
                "feature_columns": manifest["feature_columns"],
            },
            "policy_status": manifest["policy_status"],
            "training_objective": manifest["training_objective"],
            "fold_summary": manifest.get("fold_summary"),
            "fixed_dca_folds": [fold["fold"] + 1 for fold in manifest["folds"] if fold.get("execution_mode") == "fixed_dca"],
            "policy_audit": manifest["policy_audit"],
            "execution": manifest["config"]["execution"],
            "metrics": manifest["metrics"],
            "comparison": manifest["comparison"],
            "curves": curves,
            "excess_curve": excess_curve,
            "account_history": account_history,
            "importance": importance,
            "decision_evaluation": decision_evaluation,
            "warnings": manifest["warnings"],
        }

    def period_backtest(self, model_id, start, end):
        manifest = self._manifest(model_id)
        path = self._model_path(model_id)
        try:
            start_date, end_date = date.fromisoformat(start), date.fromisoformat(end)
            if start_date.isoformat() != start or end_date.isoformat() != end:
                raise ValueError
        except (ValueError, TypeError):
            raise ModelInputError("请输入有效的开始和结束日期（YYYY-MM-DD）")
        if start_date >= end_date:
            raise ModelInputError("结束日期必须晚于开始日期")
        if start < manifest["oos_start"] or end > manifest["oos_end"]:
            raise ModelInputError("日期必须位于此模型已保存的滚动样本外区间内")

        history = pd.read_csv(path / "backtest_policy.csv", parse_dates=["date"]).set_index("date")
        signals = pd.read_csv(path / "oos_signals.csv", parse_dates=["date"]).set_index("date")
        prices = history.loc[start:end, "price"]
        if len(prices) < 2:
            raise ModelInputError("该区间至少需要两个目标交易日（首日为信号起点）")
        signals = signals.loc[prices.index[0]:prices.index[-1]]
        weights = signals["reference_weight"]
        fixed_dates = signals.index[signals["fixed_dca"]] if "fixed_dca" in signals else []
        strategies = [
            ("policy", weights, False, fixed_dates),
            ("fixed_dca", weights, True, ()),
        ]
        if "xirr_reference_weight" in signals:
            strategies.append(("pure_xirr", signals["xirr_reference_weight"], False, ()))

        curves, metrics = [], {}
        for key, series, fixed, fixed_signals in strategies:
            curve, stats = simulate(prices, series, manifest["config"]["execution"], fixed=fixed,
                                    fixed_signals=fixed_signals)
            metrics[key] = stats
            curves.append({
                "key": key,
                "dates": [str(d.date()) for d in curve.index],
                "profit": curve["profit"].tolist(),
                "wealth": curve["wealth"].tolist(),
                "contributions": curve["contributions"].tolist(),
                "amount": curve["amount"].tolist(),
            })
        return {
            "model_id": model_id,
            "requested_start": start,
            "requested_end": end,
            "start": str(prices.index[0].date()),
            "end": str(prices.index[-1].date()),
            "metrics": metrics,
            "curves": curves,
        }

    def prepare(self, operation, payload, today):
        if not isinstance(payload, dict):
            raise ModelInputError("请求必须是JSON对象")
        allowed = (
            {"references", "as_of", "max_buy_multiple", "max_sell_multiple"}
            if operation == "train"
            else {"as_of", "with_residual"} if operation == "cycle"
            else {"model_id", "cash", "equity", "as_of"}
        )
        if set(payload) - allowed:
            raise ModelInputError("请求包含不允许的字段（base 已固定为 1 元/天 标准，无需传入）")
        as_of = payload.get("as_of") or today
        try:
            if not isinstance(as_of, str) or date.fromisoformat(as_of).isoformat() != as_of or as_of > today:
                raise ValueError()
        except ValueError:
            raise ModelInputError("截止日必须为不晚于今天的 YYYY-MM-DD") from None

        if operation == "cycle":
            with_residual = payload.get("with_residual", False)
            if not isinstance(with_residual, bool):
                raise ModelInputError("AI 微调选项必须为布尔值")
            return {"as_of": as_of, "with_residual": with_residual}

        if operation == "predict":
            model_id = payload.get("model_id")
            self._manifest(model_id)
            cash, equity = payload.get("cash"), payload.get("equity")
            if (cash is None) != (equity is None):
                raise ModelInputError("现金和持仓市值需要同时填写，或同时留空以使用 1 元/天 标准模拟账户")
            if cash is not None:
                cash = number(cash, "现金")
                equity = number(equity, "持仓市值")
            return {"model_id": model_id, "as_of": as_of, "cash": cash, "equity": equity}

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
            config["references"].append({
                "name": key,
                "path": str(self.report_dir / filename),
                "column": row["column"],
                "lag_days": lag,
                "max_age_days": age,
                "positive": row["positive"],
            })
        for key, default in (("max_buy_multiple", 2.0), ("max_sell_multiple", 1.0)):
            config["execution"][key] = number(payload.get(key, config["execution"].get(key, default)), "单日定投倍数上限", 0.1, 5.0)
        validate_config(config)
        return {"config": config, "as_of": as_of}

    def start(self, operation, prepared):
        with self._lock:
            if self._status["running"]:
                return None
            self._status = {
                "state": "running",
                "running": True,
                "operation": operation,
                "progress": {"stage": "preparing"},
                "result": None,
                "error": None,
            }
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

            with data_lock(self.data_dir):
                if operation == "train":
                    trainer = self.trainer or train
                    output, _ = trainer(prepared["config"], self.root, prepared["as_of"], progress=self._progress)
                    result = {"model_id": output.name, "details": self.details(output.name)}
                elif operation == "cycle":
                    from dca_model.cycle_residual import RATIO_COLUMN, run_cycle

                    if not all((self.report_dir / name).is_file() for name in ("livestock.csv", f"{RATIO_COLUMN}.csv")):
                        raise ModelInputError("缺少养殖指数或生猪现货／玉米期货周频比值，请先更新数据。")
                    output = self.data_dir / ("cycle_residual" if prepared["with_residual"] else "cycle_human")
                    report = run_cycle(self.root, self.report_dir, output, **prepared, progress=self._progress)
                    result = {"as_of": prepared["as_of"], **{key: value for key, value in report.items() if key != "folds"}}
                else:
                    predictor = self.predictor or predict
                    result = predictor(
                        self._model_path(prepared["model_id"]),
                        self.root,
                        prepared["as_of"],
                        cash=prepared["cash"],
                        equity=prepared["equity"],
                    )
            error = None
        except Exception as exc:
            result = None
            if isinstance(exc, ImportError):
                error = "模型依赖缺失，请在项目环境安装依赖后重启。"
            elif operation == "cycle" and isinstance(exc, ModelInputError):
                error = str(exc)
            elif operation == "cycle" and isinstance(exc, ValueError) and str(exc).startswith(
                ("周期信号预热后", "没有足够的共同有效历史", "截止日前没有")
            ):
                error = str(exc)
            elif isinstance(exc, ValueError) and "共同有效历史太短" in str(exc):
                error = "所选参考数据共同有效历史太短。请取消短历史数据，保留至少约4年的共同覆盖后重试。"
            elif isinstance(exc, ValueError) and ("过期" in str(exc) or "数据不足" in str(exc)):
                error = "最新目标或参考数据已过期/不足。请更新数据并核对所选序列的有效期。"
            elif isinstance(exc, ValueError) and "未来训练" in str(exc):
                error = "预测截止日早于该模型训练日，请选择更早的模型或调整日期。"
            elif isinstance(exc, RuntimeError) and "已有更新" in str(exc):
                error = "数据正被其他进程更新，请等待完成后重试。"
            else:
                error = "模型操作失败。请检查所选数据与模型文件后重试；不会自动交易。"
        with self._lock:
            self._status.update(state="failed" if error else "succeeded", running=False, result=result, error=error)