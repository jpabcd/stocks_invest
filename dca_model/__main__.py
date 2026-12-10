"""独立入口：python -m dca_model。"""

import argparse
import copy
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .config import load_config, resolve, validate_config


def list_data(directory):
    blocked = {"hog_weekly_daily", "hog_weekly_corn_futures_ratio_daily"}
    for path in sorted(directory.glob("*.csv")):
        try:
            frame = pd.read_csv(path, encoding="utf-8-sig")
            if "date" not in frame or frame.empty:
                continue
            columns = [c for c in frame.columns if c not in ("date", "retrieved_at", "snapshot", "published_at")]
            print(f"{path.stem}: columns={','.join(columns)} rows={len(frame)} "
                  f"{frame['date'].min()}..{frame['date'].max()}"
                  + (" [禁止:未来端点插值]" if path.stem in blocked else ""))
        except (ValueError, OSError) as exc:
            print(f"{path.name}: 无法读取: {exc}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="独立定投研究模型：用户自选参考CSV，无自动交易")
    parser.add_argument("--config", default="dca_config.json", help="配置文件；相对路径以此文件目录解析")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list-data", help="列出可选CSV、数值列和历史长度")
    listing.add_argument("--directory", default="reports")
    select = sub.add_parser("select", help="生成新配置，只选你指定的参考数据；不会覆盖现有配置")
    select.add_argument("--reference", nargs="*", required=True, help="CSV名(不带扩展名)，空列表表示仅目标自身")
    select.add_argument("--directory", default="reports")
    select.add_argument("--lag-days", type=int, default=7)
    select.add_argument("--max-age-days", type=int, default=28)
    select.add_argument("--output", required=True)
    training = sub.add_parser("train", help="滚动样本外评估并保存模型")
    training.add_argument("--as-of")
    prediction = sub.add_parser("predict", help="只载入已有模型；不重新训练")
    prediction.add_argument("--model", required=True)
    prediction.add_argument("--as-of")
    prediction.add_argument("--cash", type=float, help="当前可用现金，包含已累计的新入金")
    prediction.add_argument("--equity", type=float, help="当前持仓市值，不是份额")
    prediction.add_argument("--base", type=float, help="本次周/月执行周期的基准投入")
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
                chosen["references"].append({"name": name, "path": path.as_posix(), "column": column,
                                             "lag_days": args.lag_days, "max_age_days": args.max_age_days})
            validate_config(chosen)
            output = resolve(root, args.output)
            # 不同目录需重定位，否则相对CSV路径会意外改变。
            if output.parent != root:
                raise ValueError("新配置请保存在原配置同目录；跨目录时需手工调整相对路径")
            with output.open("x", encoding="utf-8") as handle:
                json.dump(chosen, handle, ensure_ascii=False, indent=2)
            print(f"已生成 {output}；只包含你指定的 {len(chosen['references'])} 条参考数据。")
            return 0
        from .training import predict, train

        as_of = args.as_of or datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
        pd.Timestamp(as_of)  # 在开始写产物前验证日期。
        if args.command == "train":
            output, manifest = train(config, root, as_of)
            print(json.dumps({"model_dir": str(output), "references": manifest["reference_selection"],
                              "training_objective": manifest["training_objective"],
                              "policy_status": manifest["policy_status"],
                              "train_samples": manifest["train_samples"], "oos_folds": len(manifest["folds"]),
                              "metrics": manifest["metrics"], "research_only": True}, ensure_ascii=False, indent=2))
        else:
            result = predict(args.model, root, as_of, args.cash, args.equity, args.base)
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.exit(2, f"错误：{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())