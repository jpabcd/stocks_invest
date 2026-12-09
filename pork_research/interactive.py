"""报告交互资源与序列目录；脚本内嵌，离线运行，不启动服务器。"""

import json
from pathlib import Path

import pandas as pd

from .analytics import relative_price, spreads
from .catalog import DERIVED_SPECS, SPECS


WEB = Path(__file__).with_name("web")


def plot_catalog(frames: dict[str, pd.DataFrame]) -> list[dict]:
    """原始和派生序列统一为有限数值JSON；无数据仍保留目录项。"""
    values = {key: data.set_index("date")["value"] for key, data in frames.items()
              if key in SPECS and not data.empty}
    derived = spreads(frames)
    values.update({key: derived[key].dropna() for key in derived})
    ratio = relative_price(frames)
    if not ratio.empty:
        values["relative_price"] = ratio["relative_price"]
    catalog = []
    for key, spec in {**SPECS, **DERIVED_SPECS}.items():
        series = values.get(key, pd.Series(dtype=float)).dropna().sort_index()
        catalog.append({"key": key, "name": spec.name, "unit": spec.unit,
                        "category": spec.category, "source": spec.source,
                        "frequency": spec.frequency, "dates": series.index.tolist(),
                        "values": [float(value) for value in series]})
    return catalog


def workbench(catalog: list[dict]) -> str:
    payload = json.dumps(catalog, ensure_ascii=False, allow_nan=False)
    # 防止JSON中的标签或脚本结束符被浏览器解释为HTML。
    for old, new in [("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e"),
                     ("\u2028", "\\u2028"), ("\u2029", "\\u2029")]:
        payload = payload.replace(old, new)
    css = (WEB / "workbench.css").read_text(encoding="utf-8")
    markup = (WEB / "workbench.html").read_text(encoding="utf-8")
    math = (WEB / "lag_math.js").read_text(encoding="utf-8")
    script = (WEB / "workbench.js").read_text(encoding="utf-8")
    return (f"<style>{css}</style>{markup}"
            f'<script id="research-series" type="application/json">{payload}</script>'
            f'<script id="lag-math">{math}</script><script>{script}</script>')