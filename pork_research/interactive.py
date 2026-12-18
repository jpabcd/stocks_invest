"""报告交互资源与序列目录；脚本内嵌，离线运行，不启动服务器。"""

import json
from pathlib import Path

import pandas as pd

from .catalog import DERIVED_SPECS, SPECS
from .datasets import ResearchDataset, prepare_dataset


WEB = Path(__file__).with_name("web")


def plot_catalog(frames: dict[str, pd.DataFrame] | ResearchDataset) -> list[dict]:
    """原始和派生序列统一为有限数值JSON；无数据仍保留目录项。"""
    values = prepare_dataset(frames).curves
    catalog = []
    for key, spec in {**SPECS, **DERIVED_SPECS}.items():
        series = values.get(key, pd.Series(dtype=float)).dropna().sort_index()
        catalog.append({"key": key, "name": spec.name, "unit": spec.unit,
                        "category": spec.category, "source": spec.source,
                        "frequency": spec.frequency, "dates": series.index.tolist(),
                        "values": [float(value) for value in series]})
    return catalog


def safe_json(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False)
    # 防止JSON中的标签或脚本结束符被浏览器解释为HTML。
    for old, new in [("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e"),
                     ("\u2028", "\\u2028"), ("\u2029", "\\u2029")]:
        payload = payload.replace(old, new)
    return payload


def update_panel(last_update: dict | None) -> str:
    css = (WEB / "update_panel.css").read_text(encoding="utf-8")
    markup = (WEB / "update_panel.html").read_text(encoding="utf-8")
    script = (WEB / "update_panel.js").read_text(encoding="utf-8")
    return (f"<style>{css}</style>{markup}"
            f'<script id="update-history" type="application/json">{safe_json(last_update)}</script>'
            f"<script>{script}</script>")


def model_panel() -> str:
    css = (WEB / "model_panel.css").read_text(encoding="utf-8")
    markup = (WEB / "model_panel.html").read_text(encoding="utf-8")
    script = (WEB / "model_panel.js").read_text(encoding="utf-8")
    return f"<style>{css}</style>{markup}<script>{script}</script>"


def live_model_panel(page: str) -> str:
    start = page.find('<section id="dca-panel"')
    if start != -1:
        # Previously generated reports embed the model script immediately after its markup.
        script = page.find("<script>", start)
        end = page.find("</script>", script) if script != -1 else -1
        if end != -1 and page[:script].rstrip().endswith("</section>"):
            style = page.rfind("<style>", 0, start) if page[:start].endswith("</style>") else start
            return page[:style if style >= 0 else start] + model_panel() + page[end + len("</script>"):]
        return page
    panel = model_panel()
    return page.replace("</body>", panel + "</body>", 1) if "</body>" in page else page + panel


def workbench(catalog: list[dict]) -> str:
    payload = safe_json(catalog)
    css = (WEB / "workbench.css").read_text(encoding="utf-8")
    markup = (WEB / "workbench.html").read_text(encoding="utf-8")
    math = (WEB / "lag_math.js").read_text(encoding="utf-8")
    script = (WEB / "workbench.js").read_text(encoding="utf-8")
    return (f"<style>{css}</style>{markup}"
            f'<script id="research-series" type="application/json">{payload}</script>'
            f'<script id="lag-math">{math}</script><script>{script}</script>')