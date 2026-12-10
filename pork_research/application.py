"""应用服务：同一入口供CLI和本地更新按钮使用，统一写锁及阶段编排。"""

import json

from .exports import export_collection, write_json
from .locking import data_lock
from .pipeline import acquire
from .reporting import generate_report


def refresh(config: dict, start: str, end: str, *, update=True, offline=False,
            refresh_history=False, collect_only=False, progress=None) -> dict:
    if start > end:
        raise ValueError("开始日期不得晚于结束日期")
    latest = config["data_dir"] / "latest_update.json"
    with data_lock(config["data_dir"]):
        frames, rows, manifest = acquire(config, start, end, offline, refresh_history,
                                         update=update, progress=progress)
        if not offline:
            last_update = {key: manifest[key] for key in
                           ["run_id", "generated_at", "completed_at", "start", "end", "summary"]}
            last_update["series"] = [{key: row.get(key) for key in
                                     ["key", "status", "last", "new_rows", "revised_rows", "retracted_rows", "requested_start"]}
                                    for row in rows]
            write_json(latest, last_update)
        try:
            manifest["last_update"] = json.loads(latest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest["last_update"] = None
        if progress:
            progress({"stage": "export"})
        export_collection(frames, manifest, config["report_dir"])
        output = config["report_dir"] / "dashboard.html"
        if not collect_only:
            if progress:
                progress({"stage": "report"})
            generate_report(frames, rows, manifest, output)
        return {"manifest": manifest, "report": str(output), "frames": frames, "rows": rows}