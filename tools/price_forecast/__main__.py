"""命令行：python -m tools.price_forecast --end-date 2025-12-10"""

import argparse
import json
from pathlib import Path

from .model import run
from .report import render


def main(argv=None):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(prog="tools.price_forecast", description="价格走势范围预测与截止日复盘")
    parser.add_argument("--csv", default=str(root / "reports" / "livestock.csv"), help="含 date 列的价格 CSV")
    parser.add_argument("--column", default="value")
    parser.add_argument("--end-date", help="假装今天是这一天；之后的数据只用于事后对照。默认取最新一天")
    parser.add_argument("--horizon", type=int, default=60, help="向前预测的交易日数")
    parser.add_argument("--output", help="HTML 报告路径")
    args = parser.parse_args(argv)
    try:
        if not 5 <= args.horizon <= 250:
            raise ValueError("--horizon 必须在 5 至 250 之间")
        result = run(args.csv, args.column, args.end_date, args.horizon)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"错误：{exc}\n")
    output = Path(args.output) if args.output else root / "reports" / f"price_forecast_{result['end_date']}.html"
    output.write_text(render(result), encoding="utf-8")
    print(json.dumps({"report": str(output), "end_date": result["end_date"], "review": result["review"],
                      "evaluation": result["evaluation"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
