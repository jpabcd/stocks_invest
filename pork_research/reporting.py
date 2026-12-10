"""报告编排：准备一次研究数据，分别交给导出与纯展示模块。"""

from pathlib import Path

from .datasets import prepare_dataset
from .exports import export_indicators
from .visualization import render


def generate_report(frames, rows: list[dict], manifest: dict, output: Path) -> Path:
    dataset = prepare_dataset(frames)
    export_indicators(dataset, output.parent)
    return render(dataset, rows, manifest, output)