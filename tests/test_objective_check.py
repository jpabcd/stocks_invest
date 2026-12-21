"""tools.objective_check 离线检验报告生成与互斥性烟雾测试。"""

import numpy as np
import pandas as pd

from tools.objective_check.__main__ import main
from tools.objective_check.analysis import build_payload, load_price_series
from tools.objective_check.report import render


def test_build_payload_and_render_offline_html(tmp_path):
    dates = pd.bdate_range("2020-01-01", periods=400)
    t = np.arange(len(dates))
    prices = 100.0 * np.exp(0.0002 * t + 0.2 * np.sin(t / 40.0))
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({"date": dates, "value": prices}).to_csv(csv_path, index=False)

    series = load_price_series(csv_path, "value")
    payload = build_payload(series, name="sample", horizons=(20, 60), lambdas=(0.0, 0.5))
    assert payload["horizons"] == [20, 60]
    assert set(payload["components"]) == {"20_0", "20_1", "60_0", "60_1"}
    assert "60" in payload["oracles"]
    assert payload["oracles"]["60"]["new"]["0.5"]["metrics"]["final_wealth"] > 0

    html = render(payload)
    assert "Plotly.react" in html
    assert "目标函数检验 · sample" in html


def test_cli_generates_html_file(tmp_path):
    dates = pd.bdate_range("2021-01-01", periods=250)
    prices = 50.0 + 10.0 * np.sin(np.arange(len(dates)) / 25.0)
    csv_path = tmp_path / "mini.csv"
    out_path = tmp_path / "out.html"
    pd.DataFrame({"date": dates, "value": prices}).to_csv(csv_path, index=False)

    code = main(["--csv", str(csv_path), "--output", str(out_path)])
    assert code == 0
    assert out_path.is_file()
    assert out_path.stat().st_size > 100_000
