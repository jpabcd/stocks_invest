"""命令行入口；默认在线回补/增量，离线模式只读取缓存。"""

import argparse
from datetime import datetime
from pathlib import Path
import sys
import webbrowser
from zoneinfo import ZoneInfo

import pandas as pd

from .pipeline import ROOT, load_config, run
from .visualization import render


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="猪周期历史数据采集、覆盖验收与离线交互图表")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--start", help="起点 YYYY-MM-DD；默认取配置")
    parser.add_argument("--end", default=datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat())
    parser.add_argument("--offline", action="store_true", help="仅读取本地缓存，不访问网络")
    parser.add_argument("--refresh-history", action="store_true", help="忽略增量窗口，重查历史修订")
    parser.add_argument("--only", nargs="+", help="仅运行指定任务，如 livestock csi300 hog_weekly")
    parser.add_argument("--open", action="store_true", help="生成后打开浏览器")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config.resolve())
        start = pd.Timestamp(args.start or config["start"]).date().isoformat()
        end = pd.Timestamp(args.end).date().isoformat()
        if start > end:
            raise ValueError("开始日期不得晚于结束日期")
        today = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
        if end > today:
            raise ValueError("结束日期不得晚于北京时间今天")
        if args.offline and args.refresh_history:
            raise ValueError("--offline 与 --refresh-history 不能同时使用")
        if args.only:
            if not set(args.only).issubset(config["jobs"]):
                raise ValueError("--only 只能选择配置中的任务")
            config["jobs"] = list(dict.fromkeys(args.only))
        print(f"Python: {sys.executable}\nRange: {start} ~ {end}", flush=True)
        frames, rows, manifest = run(config, start, end, args.offline, args.refresh_history)
        output = render(frames, rows, manifest, config["report_dir"] / "dashboard.html")
        print(f"Report: {output}")
        for row in rows:
            print(f"{row['key']}: {row['status']}; {row['rows']} rows; "
                  f"{row['first']} ~ {row['last']}")
            if row["error"]:
                print(f"  {row['error']}")
        if args.open:
            webbrowser.open(output.as_uri())
        # 即使生成了部分报告，也向自动化任务暴露采集失败。
        if not frames:
            return 1
        return 2 if any(row["status"] in {"failed", "cached_after_failure"} for row in rows) else 0
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
        return 1