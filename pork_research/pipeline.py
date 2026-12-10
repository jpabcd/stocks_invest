"""采集编排：有界重试、独立进程硬超时、快照、缓存与覆盖报告。"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import pandas as pd

from .catalog import JOB_SERIES, SPECS
from .providers import extract
from .storage import Store
from .exports import export_collection, write_json
from .updates import DATE_RANGE_JOBS, change_summary, requested_start
from .validation import coverage, normalize


ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    for field in ["request_timeout", "job_timeout", "workers"]:
        if not isinstance(config[field], int) or config[field] < 1:
            raise ValueError(f"{field} 必须为正整数")
    for field in ["retries", "overlap_days"]:
        if not isinstance(config[field], int) or config[field] < 0:
            raise ValueError(f"{field} 必须为非负整数")
    config.setdefault("update_overlap_days", 7)
    if type(config["update_overlap_days"]) is not int or config["update_overlap_days"] < 1:
        raise ValueError("update_overlap_days 必须为正整数")
    if not config["jobs"] or len(set(config["jobs"])) != len(config["jobs"]):
        raise ValueError("jobs 不能为空或重复")
    for job in config["jobs"]:
        if job not in JOB_SERIES:
            raise ValueError(f"未知任务 {job}")
    config.setdefault("job_timeouts", {})
    if not isinstance(config["job_timeouts"], dict) or any(
            key not in JOB_SERIES or type(value) is not int or value < 1
            for key, value in config["job_timeouts"].items()):
        raise ValueError("job_timeouts 必须是已知任务到正整数秒数的映射")
    for field in ["data_dir", "report_dir"]:
        config[field] = (path.parent / config[field]).resolve()
    return config


def collect_job(job: str, config: dict, start: str, end: str,
                raw_dir: Path) -> dict:
    output = raw_dir / f"{job}.csv.gz"
    request_path = raw_dir / f"{job}.request.json"
    request = {"job": job, "start": start, "end": end,
               "timeout": config["request_timeout"], "output": str(output)}
    request_path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
    errors = []
    for attempt in range(config["retries"] + 1):
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pork_research.worker", str(request_path)],
                cwd=ROOT, capture_output=True,
                timeout=config.get("job_timeouts", {}).get(job, config["job_timeout"]),
                encoding="utf-8", errors="replace",
                env=_worker_env(), check=False)
            (raw_dir / f"{job}.attempt{attempt + 1}.log").write_text(
                result.stdout + result.stderr, encoding="utf-8")
            if result.returncode:
                raise RuntimeError(result.stderr.strip().splitlines()[-1]
                                   if result.stderr.strip() else f"exit={result.returncode}")
            return {"ok": True, "snapshot": str(output), "attempts": attempt + 1,
                    "requested_start": start,
                    "retrieved_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}
        except (subprocess.TimeoutExpired, RuntimeError, OSError) as exc:
            if isinstance(exc, subprocess.TimeoutExpired):
                captured = exc.stdout or b""
                text = captured.decode("utf-8", errors="replace") if isinstance(captured, bytes) else captured
                (raw_dir / f"{job}.attempt{attempt + 1}.timeout.log").write_text(text, encoding="utf-8")
            errors.append(f"{type(exc).__name__}: {exc}"[:700])
    return {"ok": False, "error": " | ".join(errors), "attempts": len(errors)}


def _worker_env() -> dict:
    import os

    return {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def acquire(config: dict, start: str, end: str, offline: bool = False,
        refresh_history: bool = False, *, update=False, progress=None
        ) -> tuple[dict[str, pd.DataFrame], list[dict], dict]:
    """采集、校验、合并及读取；不计算研究指标、不绘图、不导出报告CSV。"""
    if offline and (update or refresh_history):
        raise ValueError("离线模式不能同时请求更新或全历史刷新")
    store = Store(config["data_dir"] / "research.sqlite3")
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    run_id = now.strftime("%Y%m%dT%H%M%S_%f")
    raw_dir = config["data_dir"] / "raw" / run_id
    keys = [key for job in config["jobs"] for key in JOB_SERIES[job]]
    results = {}
    planned = {}
    if not offline:
        raw_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
            futures = {}
            for job in config["jobs"]:
                fetch_start = requested_start(store, job, config, start, end,
                                              update=update, refresh_history=refresh_history)
                planned[job] = fetch_start
                futures[pool.submit(collect_job, job, config, fetch_start, end, raw_dir)] = job
            for future in as_completed(futures):
                job = futures[future]
                try:
                    results[job] = future.result()
                except Exception as exc:
                    results[job] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                results[job].setdefault("requested_start", planned[job])
                print(f"[{job}] {'fetched' if results[job]['ok'] else 'FAILED'}", flush=True)
                if progress:
                    progress({"stage": "fetch", "key": job, "completed": len(results),
                              "total": len(config["jobs"]), "status": "fetched" if results[job]["ok"] else "failed"})

    states: dict[str, dict] = {}
    for job in config["jobs"]:
        result = results.get(job, {})
        for key in JOB_SERIES[job]:
            states[key] = {"status": "offline" if offline else "failed", "warnings": [],
                           "error": result.get("error", ""),
                           "attempts": result.get("attempts", 0), "new_or_revised": 0,
                           "new_rows": 0, "revised_rows": 0, "retracted_rows": 0,
                           "requested_start": result.get("requested_start"),
                           "checked_at": result.get("retrieved_at")}
        if not result.get("ok"):
            continue
        try:
            raw = pd.read_csv(result["snapshot"], compression="gzip")
            extracted = extract(job, raw)
        except Exception as exc:
            for key in JOB_SERIES[job]:
                states[key]["error"] = f"解析错误: {type(exc).__name__}: {exc}"
            continue
        for key, frame in extracted.items():
            try:
                clean, warnings = normalize(
                    frame, start, end, equity=key in {"livestock", "csi300", "csi_pe", "csi_dividend"},
                    positive=key not in {"csi_dividend", "treasury_yield"})
                # 不支持区间查询的源仍会下载全表，但日常仅合并追补/复查窗口。
                if update:
                    clean = clean.loc[clean["date"] >= result["requested_start"]].copy()
                changed = {"new_rows": 0, "revised_rows": 0, "retracted_rows": 0, "new_or_revised": 0}
                if not clean.empty:
                    changed = store.save_details(key, clean, result["retrieved_at"],
                                     str(Path(result["snapshot"]).relative_to(config["data_dir"])),
                                     queried_range=(result.get("requested_start", start), end)
                                     if job in DATE_RANGE_JOBS else None)
                else:
                    warnings.append("源站未返回复查窗口内观测；保留旧缓存，不代表有最新数据")
                store.record_fetch(key, result.get("requested_start", start), end,
                                   result["retrieved_at"])
                states[key].update(status="fetched", warnings=warnings,
                                   error="", **changed)
                if progress:
                    progress({"stage": "merge", "key": key, "status": "fetched", **changed})
            except Exception as exc:
                states[key]["error"] = f"校验错误: {type(exc).__name__}: {exc}"

    frames, rows = {}, []
    for key in keys:
        frame = store.read(key, start, end)
        state = states[key]
        if not frame.empty:
            frames[key] = frame
            if state["status"] == "failed":
                state["status"] = "cached_after_failure"
        spec = SPECS[key]
        row = {"key": key, "name": spec.name, "source": spec.source,
             "category": spec.category,
               "url": spec.url, "unit": spec.unit, "expected_frequency": spec.frequency,
               **state, **coverage(frame, start, end, spec.stale_days)}
        if row["max_gap_days"] and row["max_gap_days"] > spec.stale_days * 2:
            row["warnings"].append("存在较大观测间隔；请检查缺失或历史频率变化")
        rows.append(row)

    manifest = {
        "run_id": run_id, "generated_at": now.isoformat(), "start": start, "end": end,
        "offline": offline, "refresh_history": refresh_history,
        "update": update, "summary": change_summary(rows),
        "completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "python": sys.executable, "series": rows,
        "point_in_time_warning": "上游历史多为当前修订版；published_at未知。禁止视为历史当时已知数据。",
    }
    if not offline:
        write_json(raw_dir / "manifest.json", manifest)
    return frames, rows, manifest


def run(config: dict, start: str, end: str, offline: bool = False,
        refresh_history: bool = False, *, update=False, progress=None):
    """兼容现有脚本的采集+标准化导出入口；应用层另负责图表。"""
    frames, rows, manifest = acquire(config, start, end, offline, refresh_history,
                                     update=update, progress=progress)
    export_collection(frames, manifest, config["report_dir"])
    return frames, rows, manifest