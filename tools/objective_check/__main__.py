"""命令行：python -m tools.objective_check --csv reports/livestock.csv --open"""

import argparse
import json
from pathlib import Path
import webbrowser

from .analysis import build_payload, load_price_series
from .report import render


def main(argv=None):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        prog="tools.objective_check",
        description="生成定投目标函数（V_buy / V_sell）交互式离线 HTML 检验报告",
    )
    parser.add_argument("--csv", default=str(root / "reports" / "livestock.csv"), help="含 date 列的价格 CSV")
    parser.add_argument("--column", default="value", help="价格列名（默认 value）")
    parser.add_argument("--name", help="报告标题中的标的名称（默认取 CSV 文件名）")
    parser.add_argument("--cost", type=float, default=0.001, help="单边交易费率（默认 0.001）")
    parser.add_argument("--entry-lag", type=int, default=1, help="信号日到成交日的滞后天数（默认 1）")
    parser.add_argument("--output", help="输出 HTML 路径（默认 reports/objective_check_<name>.html）")
    parser.add_argument("--open", action="store_true", help="生成后在默认浏览器中打开")
    args = parser.parse_args(argv)

    csv_path = Path(args.csv)
    name = args.name or csv_path.stem
    try:
        prices = load_price_series(csv_path, args.column)
        payload = build_payload(prices, name=name, cost=args.cost, entry_lag=args.entry_lag)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"错误：{exc}\n")

    output = Path(args.output) if args.output else root / "reports" / f"objective_check_{name}.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(payload), encoding="utf-8")
    if args.open:
        webbrowser.open(output.resolve().as_uri())

    default_h = str(payload["default_h"])
    default_lam = f"{payload['default_lam']:.1f}"
    oracle = payload["oracles"].get(default_h, {})
    print(json.dumps({
        "report": str(output),
        "name": name,
        "rows": payload["rows"],
        "range": [payload["start_date"], payload["end_date"]],
        "default_oracle": {
            "H": payload["default_h"],
            "lam": payload["default_lam"],
            "fixed": oracle.get("fixed", {}).get("metrics"),
            "new": oracle.get("new", {}).get(default_lam, {}).get("metrics"),
            "legacy": oracle.get("legacy", {}).get("metrics"),
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
