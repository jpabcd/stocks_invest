"""每个上游任务隔离运行；主进程可终止不遵守网络超时的接口。"""

import json
from pathlib import Path
import sys

from .providers import fetch


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    checkpoint_dir = Path(request["output"]).parent / f"{request['job']}.parts"
    raw = fetch(request["job"], request["start"], request["end"], request["timeout"], checkpoint_dir)
    if raw.empty:
        raise ValueError("上游返回空表")
    raw.to_csv(request["output"], index=False, encoding="utf-8-sig", compression="gzip")


if __name__ == "__main__":
    main()