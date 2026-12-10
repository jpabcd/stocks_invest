"""仅合成小样本单元测试；不会将测试数据写入真实数据目录。"""

import sqlite3
import subprocess
from unittest.mock import patch

import pandas as pd
import pytest

from pork_research.analytics import price_levels, relative_price, spreads
from pork_research.catalog import date_windows
from pork_research.cli import main
from pork_research.pipeline import collect_job, run
from pork_research.providers import extract, fetch
from pork_research.storage import Store
from pork_research.reporting import generate_report
from pork_research.validation import coverage, normalize
from pork_research.visualization import line_figure, multi_axis_figure, render


def frame(dates, values):
    return pd.DataFrame({"date": dates, "value": values})


def config(tmp_path):
    return {"data_dir": tmp_path / "data", "report_dir": tmp_path / "reports",
            "jobs": ["livestock"], "request_timeout": 1, "job_timeout": 1,
            "workers": 1, "retries": 1, "overlap_days": 30}


def test_normalization_rejects_bad_values_and_weekend():
    data = frame(["2026-12-07", "2026-12-06", "bad", "2026-12-08", "2026-12-09"],
                 [10, 11, 12, 0, float("inf")])
    clean, warnings = normalize(data, "2026-12-01", "2026-12-09", equity=True)
    assert clean.to_dict("list") == {"date": ["2026-12-07"], "value": [10.0]}
    assert len(warnings) == 2


def test_conflicting_duplicates_are_not_silently_overwritten():
    with pytest.raises(ValueError, match="冲突"):
        normalize(frame(["2026-12-07"] * 2, [10, 11]), "2026-01-01", "2026-12-09")


def test_identical_duplicates_and_date_filter():
    clean, _ = normalize(frame(["2009-01-01", "2010-01-04", "2010-01-04"], [1, 2, 2]),
                         "2010-01-01", "2010-12-31")
    assert len(clean) == 1


def test_zero_dividend_and_negative_yield_are_valid():
    clean, _ = normalize(frame(["2026-12-07", "2026-12-08"], [0, -0.5]),
                         "2026-12-01", "2026-12-09", positive=False)
    assert len(clean) == 2


def test_date_windows_are_contiguous_and_under_year():
    windows = list(date_windows("2019-01-01", "2021-01-01"))
    for (a, b), (c, _) in zip(windows, windows[1:]):
        assert pd.Timestamp(b) - pd.Timestamp(a) < pd.Timedelta(days=365)
        assert pd.Timestamp(c) - pd.Timestamp(b) == pd.Timedelta(days=1)
    assert windows[0][0] == "20190101"
    assert windows[-1][1] == "20210101"


def test_hog_uses_trade_price_not_index():
    raw = pd.DataFrame({"日期": ["2026-12-07"], "指数": [90], "成交均价": [13]})
    assert extract("hog_weekly", raw)["hog_weekly"]["value"].iloc[0] == 13


def test_bond_selects_only_treasury_curve():
    raw = pd.DataFrame({"日期": ["2026-12-07"] * 2,
                        "曲线名称": ["中债国债收益率曲线", "中债商业银行普通债收益率曲线(AAA)"],
                        "10年": [2, 4]})
    assert extract("treasury_yield", raw)["treasury_yield"]["value"].tolist() == [2]


def test_spreads_units_and_no_forward_filling():
    frames = {"csi_pe": frame(["2026-12-07", "2026-12-08"], [10, 20]),
              "csi_dividend": frame(["2026-12-08"], [3]),
              "treasury_yield": frame(["2026-12-08", "2026-12-09"], [2, 2.5])}
    result = spreads(frames)
    assert list(result.index) == ["2026-12-08"]
    assert result.iloc[0]["earnings_spread_pp"] == pytest.approx(3)
    assert result.iloc[0]["dividend_spread_pp"] == 1


@pytest.mark.parametrize("pe,yield_percent,expected_pp", [
    (20, 2, 3), (10, 2, 8), (25, 4, 0), (50, 3, -1), (10, -0.5, 10.5),
])
def test_earnings_spread_uses_decimal_yields_before_percentage_point_display(pe, yield_percent, expected_pp):
    frames = {"csi_pe": frame(["2026-12-07"], [pe]),
              "treasury_yield": frame(["2026-12-07"], [yield_percent])}
    actual = spreads(frames).iloc[0]["earnings_spread_pp"]
    assert actual / 100 == pytest.approx(1 / pe - yield_percent / 100)
    assert actual == pytest.approx(expected_pp, abs=1e-12)


def test_price_levels_keep_raw_values_full_dates_exclude_wealth():
    frames = {"livestock": frame(["2026-12-07", "2026-12-08"], [10, 20]),
              "csi300": frame(["2026-12-08"], [100]),
              "treasury_wealth": frame(["2026-12-08"], [200])}
    result = price_levels(frames)
    assert result.index.tolist() == ["2026-12-07", "2026-12-08"]
    assert result["livestock"].tolist() == [10, 20]
    assert pd.isna(result.loc["2026-12-07", "csi300"])
    assert result.loc["2026-12-08", "csi300"] == 100
    assert "treasury_wealth" not in result
    assert relative_price(frames).iloc[0, 0] == 0.2


def test_multiple_axes_preserve_values_and_independent_scales():
    series = [("养殖业", "养殖业（点）", pd.Series([2500, 2600], index=["2026-12-07", "2026-12-08"])),
              ("沪深300", "沪深300（点）", pd.Series([4000], index=["2026-12-08"])),
              ("国债", "国债净价（点）", pd.Series([120], index=["2026-12-07"]))]
    fig = multi_axis_figure("raw", series)
    assert [trace.yaxis for trace in fig.data] == ["y", "y2", "y3"]
    assert list(fig.data[0].y) == [2500, 2600]
    assert list(fig.data[1].y) == [4000]
    assert list(fig.data[2].x) == ["2026-12-07"]
    assert fig.layout.yaxis2.overlaying == fig.layout.yaxis3.overlaying == "y"
    assert fig.layout.yaxis2.position < fig.layout.yaxis3.position
    for index, axis in enumerate([fig.layout.yaxis, fig.layout.yaxis2, fig.layout.yaxis3]):
        assert axis.type == "linear" and axis.autorange and axis.matches is None
        assert axis.title.font.color == fig.data[index].line.color


def test_multiple_axes_handle_missing_series():
    assert len(multi_axis_figure("empty", []).layout.annotations) == 1
    one = multi_axis_figure("one", [("债券", "点", pd.Series([120], index=["2026-12-07"]))])
    assert one.data[0].yaxis == "y" and "yaxis2" not in one.layout


def test_revision_history_and_idempotency(tmp_path):
    store = Store(tmp_path / "data.sqlite3")
    data = frame(["2026-12-07"], [10])
    assert store.save("x", data, "2026-12-08T10:00:00+08:00", "raw/a") == 1
    assert store.save("x", data, "2026-12-08T11:00:00+08:00", "raw/b") == 0
    assert store.save("x", frame(["2026-12-07"], [11]),
                      "2026-12-09T10:00:00+08:00", "raw/c") == 1
    latest = store.read("x", "2026-01-01", "2026-12-09")
    assert latest["value"].tolist() == [11]
    assert latest["published_at"].isna().all()
    with sqlite3.connect(store.path) as con:
        assert con.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 2


def test_coverage_reports_actual_frequency_and_stale():
    result = coverage(frame(["2015-01-05", "2015-01-12"], [13, 14]),
                      "2010-01-01", "2026-12-09", 14)
    assert result["median_gap_days"] == 7
    assert result["stale"] and result["late_start"]
    assert coverage(pd.DataFrame(), "2010-01-01", "2026-12-09", 7)["rows"] == 0


def test_worker_hard_timeout_has_bounded_retries(tmp_path):
    cfg = config(tmp_path)
    with patch("pork_research.pipeline.subprocess.run", side_effect=subprocess.TimeoutExpired("x", 1)) as mock:
        result = collect_job("livestock", cfg, "2010-01-01", "2026-12-09", tmp_path)
    assert not result["ok"] and mock.call_count == 2


def test_failed_network_keeps_cache_and_reports_failure(tmp_path):
    cfg = config(tmp_path)
    Store(cfg["data_dir"] / "research.sqlite3").save(
        "livestock", frame(["2026-12-07"], [10]), "2026-12-08", "raw/a")
    with patch("pork_research.pipeline.collect_job", return_value={"ok": False, "error": "network"}):
        frames, rows, _ = run(cfg, "2010-01-01", "2026-12-09")
    assert frames["livestock"]["value"].tolist() == [10]
    assert rows[0]["status"] == "cached_after_failure"
    assert rows[0]["error"] == "network"


def test_offline_never_calls_network_and_renders_missing(tmp_path):
    cfg = config(tmp_path)
    with patch("pork_research.pipeline.collect_job", side_effect=AssertionError("network")):
        frames, rows, manifest = run(cfg, "2010-01-01", "2026-12-09", offline=True)
    assert not frames and rows[0]["status"] == "offline"
    output = render(frames, rows, manifest, cfg["report_dir"] / "dashboard.html")
    text = output.read_text(encoding="utf-8")
    assert "暂无有效数据" in line_figure("empty", "value", []).layout.annotations[0].text
    assert "plotly.js" in text
    assert '<script src="https://' not in text
    assert not (cfg["data_dir"] / "raw").exists()


def test_reporting_exports_raw_prices_and_removes_obsolete_normalized_file(tmp_path):
    cfg = config(tmp_path)
    _, rows, manifest = run(cfg, "2010-01-01", "2026-12-09", offline=True)
    output = cfg["report_dir"] / "dashboard.html"
    obsolete = output.parent / "normalized_prices.csv"
    obsolete.write_text("old", encoding="utf-8")
    frames = {"livestock": frame(["2026-12-07"], [2500]),
              "csi300": frame(["2026-12-08"], [4000])}
    generate_report(frames, rows, manifest, output)
    exported = pd.read_csv(output.parent / "raw_prices.csv", index_col="date")
    assert exported.loc["2026-12-07", "livestock"] == 2500
    assert pd.isna(exported.loc["2026-12-07", "csi300"])
    assert exported.loc["2026-12-08", "csi300"] == 4000
    assert not obsolete.exists()


def test_successful_pipeline_exports_real_shape_without_filling(tmp_path):
    cfg = config(tmp_path)
    snapshot = tmp_path / "source.csv.gz"
    pd.DataFrame({"日期": ["2026-12-07", "2026-12-08"], "收盘": [10, 12]}).to_csv(
        snapshot, index=False, compression="gzip")
    # 测试快照也必须处于本次数据目录下。
    cfg["data_dir"] = tmp_path
    result = {"ok": True, "snapshot": str(snapshot), "attempts": 1,
              "retrieved_at": "2026-12-09T10:00:00+08:00"}
    with patch("pork_research.pipeline.collect_job", return_value=result):
        frames, rows, manifest = run(cfg, "2010-01-01", "2026-12-09")
    assert rows[0]["status"] == "fetched"
    assert len(frames["livestock"]) == 2
    render(frames, rows, manifest, cfg["report_dir"] / "dashboard.html")
    assert (cfg["report_dir"] / "coverage.json").exists()


def test_cli_rejects_reversed_dates():
    with pytest.raises(SystemExit) as exc:
        main(["--start", "2026-12-09", "--end", "2026-01-01", "--offline"])
    assert exc.value.code == 2


def test_successful_worker_returns_success(tmp_path):
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="ok", stderr="")
    with patch("pork_research.pipeline.subprocess.run", return_value=completed) as mock:
        result = collect_job("livestock", config(tmp_path), "2010-01-01", "2026-12-09", tmp_path)
    assert result["ok"] and mock.call_count == 1
    assert result["requested_start"] == "2010-01-01"


def test_retraction_restoration_preserves_history_and_other_dates(tmp_path):
    store = Store(tmp_path / "data.sqlite3")
    original = frame(["2026-12-01", "2026-12-07", "2026-12-08"], [1, 2, 3])
    store.save("x", original, "2026-12-09T01:00", "raw/a")
    current = frame(["2026-12-08"], [3])
    assert store.save("x", current, "2026-12-09T02:00", "raw/b",
                      ("2026-12-07", "2026-12-09")) == 1
    assert store.read("x", "2026-01-01", "2026-12-09")["value"].tolist() == [1, 3]
    assert store.save("x", original, "2026-12-09T03:00", "raw/c") == 1
    assert store.read("x", "2026-01-01", "2026-12-09")["value"].tolist() == [1, 2, 3]
    with sqlite3.connect(store.path) as con:
        assert con.execute("SELECT COUNT(*) FROM observations WHERE deleted=1").fetchone()[0] == 1


def test_csi_request_lookback_excludes_start_placeholder():
    raw = pd.DataFrame({"日期": ["2009-12-25", "2010-01-04"], "收盘": [999, 3000]})
    with patch("akshare.index_hist_csindex", return_value=raw) as mock:
        result = fetch("csi300", "2010-01-01", "2010-01-05", 1)
    assert mock.call_args.kwargs["start_date"] == "20091225"
    assert result["收盘"].tolist() == [3000]


def test_rate_checkpoints_are_reused(tmp_path):
    raw = pd.DataFrame({"日期": ["2010-01-04"], "10年": [3]})
    with patch("akshare.bond_china_yield", return_value=raw) as mock:
        fetch("treasury_yield", "2010-01-01", "2010-04-15", 1, tmp_path)
        fetch("treasury_yield", "2010-01-01", "2010-04-15", 1, tmp_path)
    assert mock.call_count == 2
    assert len(list(tmp_path.glob("*.csv.gz"))) == 2


def test_incremental_query_with_late_starting_history(tmp_path):
    cfg = config(tmp_path)
    cfg["jobs"] = ["csi300"]
    store = Store(cfg["data_dir"] / "research.sqlite3")
    for key in ["csi300", "csi_pe"]:
        store.save(key, frame(["2026-12-08"], [10]), "2026-12-09", "raw/a")
        store.record_fetch(key, "2010-01-01", "2026-12-09", "2026-12-09")
    calls = []

    def collect(job, conf, start, end, raw_dir):
        calls.append(start)
        return {"ok": False, "error": "test"}

    with patch("pork_research.pipeline.collect_job", side_effect=collect):
        run(cfg, "2010-01-01", "2026-12-09")
        run(cfg, "2010-01-01", "2026-12-09", refresh_history=True)
    assert calls == ["2026-11-08", "2010-01-01"]