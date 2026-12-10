"""命令行入口；默认在线回补/增量，离线模式只读取缓存。"""

import argparse
from datetime import datetime
from pathlib import Path
import sys
import webbrowser
from zoneinfo import ZoneInfo

import pandas as pd

from .application import refresh
from .pipeline import ROOT, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="猪周期历史数据采集、覆盖验收与离线交互图表")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--start", help="起点 YYYY-MM-DD；默认取配置")
    parser.add_argument("--end", help="截止日期；默认北京时间今天，本地服务每次点击重新取今天")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline", action="store_true", help="仅读取本地缓存，不访问网络")
    modes.add_argument("--update", action="store_true", help="每日检查：追补缺口并复查最近重叠窗口")
    modes.add_argument("--refresh-history", action="store_true", help="忽略增量窗口，重查历史修订")
    modes.add_argument("--serve", action="store_true", help="启动仅限本机的看板；点击按钮才联网更新")
    parser.add_argument("--collect-only", action="store_true", help="只采集整理导出数据，不生成图表")
    parser.add_argument("--port", type=int, default=8765, help="本地看板端口，默认8765")
    parser.add_argument("--only", nargs="+", help="仅运行指定任务，如 livestock csi300 hog_weekly")
    parser.add_argument("--open", action="store_true", help="生成后打开浏览器")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config.resolve())
        start = pd.Timestamp(args.start or config["start"]).date().isoformat()
        end = pd.Timestamp(args.end or datetime.now(ZoneInfo("Asia/Shanghai")).date()).date().isoformat()
        if start > end:
            raise ValueError("开始日期不得晚于结束日期")
        today = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
        if end > today:
            raise ValueError("结束日期不得晚于北京时间今天")
        if not 0 <= args.port <= 65535:
            raise ValueError("端口必须在0至65535之间")
        if args.serve and args.collect_only:
            raise ValueError("--serve 不能与 --collect-only 同用")
        if args.only:
            if not set(args.only).issubset(config["jobs"]):
                raise ValueError("--only 只能选择配置中的任务")
            config["jobs"] = list(dict.fromkeys(args.only))
        print(f"Python: {sys.executable}\nRange: {start} ~ {end}", flush=True)
        if args.serve:
            from .server import create_server

            refresh(config, start, end, update=False, offline=True)
            server = create_server(config, start=start, end=end if args.end else None, port=args.port)
            print(f"看板: {server.origin}/\n点击“检查并更新”才会采集；关闭请按Ctrl+C。", flush=True)
            if args.open:
                webbrowser.open(server.origin + "/")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("停止接收请求；如有更新正在进行，等待其有界采集完成。", flush=True)
            finally:
                server.server_close()
                server.manager.wait()
                server.models.wait()
            return 0
        result = refresh(config, start, end, update=args.update, offline=args.offline,
                         refresh_history=args.refresh_history, collect_only=args.collect_only)
        frames, rows, manifest = result["frames"], result["rows"], result["manifest"]
        output = Path(result["report"])
        print(f"Report: {output}")
        if not args.offline:
            summary = manifest["summary"]
            print(f"新增 {summary['new_rows']}，修订 {summary['revised_rows']}，"
                  f"撤回 {summary['retracted_rows']}，失败序列 {summary['failed_series']}")
        for row in rows:
            print(f"{row['key']}: {row['status']}; {row['rows']} rows; "
                  f"{row['first']} ~ {row['last']}")
            if row["error"]:
                print(f"  {row['error']}")
        if args.open and not args.collect_only:
            webbrowser.open(output.as_uri())
        # 即使生成了部分报告，也向自动化任务暴露采集失败。
        if not frames:
            return 1
        return 2 if any(row["status"] in {"failed", "cached_after_failure"} for row in rows) else 0
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
        return 1