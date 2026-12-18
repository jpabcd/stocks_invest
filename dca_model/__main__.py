"""独立命令行入口：python -m dca_model（统一 1 元/交易日 标准）。"""

import argparse
import copy
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .config import BLOCKED_STEMS, DAILY_BASE, load_config, resolve, validate_config


def list_data(directory):
    for path in sorted(directory.glob("*.csv")):
        try:
            frame = pd.read_csv(path, encoding="utf-8-sig")
            if "date" not in frame or frame.empty:
                continue
            columns = [c for c in frame.columns if c not in ("date", "retrieved_at", "snapshot", "published_at")]
            print(
                f"{path.stem}: columns={','.join(columns)} rows={len(frame)} "
                f"{frame['date'].min()}..{frame['date'].max()}"
                + (" [禁止:插值或已废弃]" if path.stem in BLOCKED_STEMS else "")
            )
        except (ValueError, OSError) as exc:
            print(f"{path.name}: 无法读取: {exc}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="独立定投研究模型：1 元/交易日 标准，用户自选参考 CSV，无自动交易")
    parser.add_argument("--config", default="dca_config.json", help="配置文件；相对路径以此文件目录解析")
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser("list-data", help="列出可选 CSV、数值列和历史长度")
    listing.add_argument("--directory", default="reports")

    select = sub.add_parser("select", help="生成新配置，只选你指定的参考数据；不会覆盖现有配置")
    select.add_argument("--reference", nargs="*", required=True, help="CSV 名（不带扩展名），空列表表示仅目标自身")
    select.add_argument("--directory", default="reports")
    select.add_argument("--lag-days", type=int, default=7)
    select.add_argument("--max-age-days", type=int, default=28)
    select.add_argument("--output", required=True)

    training = sub.add_parser("train", help="1 元/交易日 标准滚动样本外评估并保存模型")
    training.add_argument("--as-of")

    prediction = sub.add_parser("predict", help="载入已保存模型，输出 1 元/天 标准参考仓位与今日标准买卖额")
    prediction.add_argument("--model", required=True)
    prediction.add_argument("--as-of")
    prediction.add_argument("--cash", type=float, help="可选：自定义 1 元/天 口径可用现金（留空则使用标准模拟账户）")
    prediction.add_argument("--equity", type=float, help="可选：自定义 1 元/天 口径持仓市值（留空则使用标准模拟账户）")

    args = parser.parse_args(argv)
    try:
        config, root = load_config(args.config)
        if args.command == "list-data":
            list_data(resolve(root, args.directory))
            return 0
        if args.command == "select":
            chosen = copy.deepcopy(config)
            chosen["references"] = []
            for name in args.reference:
                if Path(name).name != name or "/" in name or "\\" in name:
                    raise ValueError("reference 应为目录中的 CSV 文件名，不含路径和扩展名")
                path = Path(args.directory) / f"{name}.csv"
                frame = pd.read_csv(resolve(root, path))
                columns = [c for c in frame.columns if c not in ("date", "retrieved_at", "snapshot", "published_at")]
                column = "value" if "value" in columns else columns[0] if len(columns) == 1 else None
                if column is None:
                    raise ValueError(f"{name} 有多个数值列，请手工配置 column")
                positive = name not in {"earnings_spread_pp", "dividend_spread_pp"}
                chosen["references"].append({
                    "name": name,
                    "path": path.as_posix(),
                    "column": column,
                    "lag_days": args.lag_days,
                    "max_age_days": args.max_age_days,
                    "positive": positive,
                })
            validate_config(chosen)
            output = resolve(root, args.output)
            if output.parent != root:
                raise ValueError("新配置请保存在原配置同目录；跨目录时需手工调整相对路径")
            with output.open("x", encoding="utf-8") as handle:
                json.dump(chosen, handle, ensure_ascii=False, indent=2)
            print(f"已生成 {output}；只包含你指定的 {len(chosen['references'])} 条参考数据（标准：1 元/交易日）。")
            return 0

        from .training import predict, train

        as_of = args.as_of or datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
        pd.Timestamp(as_of)
        if args.command == "train":
            output, manifest = train(config, root, as_of)
            print(json.dumps({
                "model_dir": str(output),
                "daily_base": DAILY_BASE,
                "references": manifest["reference_selection"],
                "policy_status": manifest["policy_status"],
                "training_objective": manifest["training_objective"],
                "train_weeks": manifest["train_weeks"],
                "oos_start": manifest["oos_start"],
                "oos_end": manifest["oos_end"],
                "oos_folds": len(manifest["folds"]),
                "comparison": manifest["comparison"],
                "pure_xirr_comparison": manifest["pure_xirr_comparison"],
                "fold_summary": manifest["fold_summary"],
                "metrics": manifest["metrics"],
                "research_only": True,
            }, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            result = predict(args.model, root, as_of, args.cash, args.equity)
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.exit(2, f"错误：{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())