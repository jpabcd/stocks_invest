"""所有数据文件输出：与采集/金融计算/绘图解耦，单文件原子替换。"""

import json
from pathlib import Path
from uuid import uuid4

import pandas as pd

from .datasets import ResearchDataset


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, data: dict) -> None:
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


def write_csv(path: Path, frame: pd.DataFrame, *, index=False) -> None:
    text = frame.to_csv(index=index, index_label="date" if index else None)
    atomic_text(path, "\ufeff" + text)


def export_collection(frames: dict[str, pd.DataFrame], manifest: dict, directory: Path) -> None:
    for row in manifest["series"]:
        frame = frames.get(row["key"], pd.DataFrame(columns=["date", "value"]))
        write_csv(directory / f"{row['key']}.csv", frame)
    write_json(directory / "coverage.json", manifest)


def export_indicators(dataset: ResearchDataset, directory: Path) -> None:
    for name, frame in dataset.indicators.items():
        write_csv(directory / f"{name}.csv", frame, index=True)
    (directory / "normalized_prices.csv").unlink(missing_ok=True)