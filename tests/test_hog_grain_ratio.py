"""猪粮比单位换算、同日配对、缺失边界与报告阶段集成。"""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from pork_research.analytics import hog_grain_ratio
from pork_research.application import refresh
from pork_research.catalog import DERIVED_SPECS, SPECS
from pork_research.datasets import prepare_dataset
from pork_research.exports import export_indicators
from pork_research.interactive import plot_catalog
from pork_research.storage import Store


def frame(dates, values):
    return pd.DataFrame({"date": dates, "value": values})


def test_units_and_verified_source_page_example():
    assert SPECS["hog_daily"].unit == "元/公斤"
    assert SPECS["corn"].unit == "元/吨"
    assert DERIVED_SPECS["hog_grain_ratio"].category == "domain"
    result = hog_grain_ratio({"hog_daily": frame(["2026-12-10"], [9.33]),
                              "corn": frame(["2026-12-10"], [2291])})
    assert result.iloc[0, 0] == pytest.approx(9.33 / 2.291)
    assert round(result.iloc[0, 0], 2) == 4.07
    assert result.index.name == "date"


def test_exact_intersection_sorted_no_fill_and_sources_unchanged():
    frames = {"hog_daily": frame(["2026-12-10", "2026-12-08", "2026-12-07"], [15, 12, 14]),
              "corn": frame(["2026-12-08", "2026-12-09", "2026-12-10"], [2000, 2500, 3000]),
              "hog_weekly": frame(["2026-12-07"], [99])}
    before = {key: value.copy(deep=True) for key, value in frames.items()}
    result = hog_grain_ratio(frames)
    assert result.index.tolist() == ["2026-12-08", "2026-12-10"]
    assert result["hog_grain_ratio"].tolist() == [6, 5]
    for key in frames:
        pd.testing.assert_frame_equal(frames[key], before[key])


@pytest.mark.parametrize("frames", [
    {}, {"hog_daily": frame(["2026-12-10"], [12])},
    {"corn": frame(["2026-12-10"], [2000])},
    {"hog_daily": frame([], []), "corn": frame(["2026-12-10"], [2000])},
    {"hog_daily": frame(["2026-12-10"], [12]), "corn": frame([], [])},
    {"hog_daily": frame(["2026-12-09"], [12]), "corn": frame(["2026-12-10"], [2000])},
    {"hog_weekly": frame(["2026-12-10"], [12]), "corn": frame(["2026-12-10"], [2000])},
])
def test_missing_input_or_no_common_date_has_stable_empty_schema(frames):
    result = hog_grain_ratio(frames)
    assert result.empty
    assert result.columns.tolist() == ["hog_grain_ratio"]
    assert result.index.name == "date"
    item = next(item for item in plot_catalog(frames) if item["key"] == "hog_grain_ratio")
    assert item["dates"] == item["values"] == []


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), float("-inf"), None])
@pytest.mark.parametrize("key", ["hog_daily", "corn"])
def test_nonpositive_or_nonfinite_input_is_not_used(bad, key):
    frames = {"hog_daily": frame(["2026-12-09", "2026-12-10"], [12.0, 14.0]),
              "corn": frame(["2026-12-09", "2026-12-10"], [2000.0, 2000.0])}
    frames[key].loc[0, "value"] = bad
    result = hog_grain_ratio(frames)
    assert result.index.tolist() == ["2026-12-10"]
    assert result["hog_grain_ratio"].tolist() == [7]


def test_shared_dataset_calculates_once_and_exports_full_precision(tmp_path):
    frames = {"hog_daily": frame(["2026-12-10"], [9.33]),
              "corn": frame(["2026-12-10"], [2291])}
    with patch("pork_research.datasets.hog_grain_ratio", wraps=hog_grain_ratio) as formula:
        dataset = prepare_dataset(frames)
        assert prepare_dataset(dataset) is dataset
        catalog = {item["key"]: item for item in plot_catalog(dataset)}
        export_indicators(dataset, tmp_path)
    assert formula.call_count == 1
    expected = 9.33 / 2.291
    assert catalog["hog_grain_ratio"]["values"] == pytest.approx([expected])
    exported = pd.read_csv(tmp_path / "hog_grain_ratio.csv")
    assert exported.columns.tolist() == ["date", "hog_grain_ratio"]
    assert exported["hog_grain_ratio"].tolist() == pytest.approx([expected])
    assert exported["hog_grain_ratio"].iloc[0] != 4.07
    assert frames["corn"]["value"].tolist() == [2291]


def test_empty_export_retains_headers(tmp_path):
    export_indicators(prepare_dataset({}), tmp_path)
    for name in ["hog_grain_ratio", "hog_in_grain_ratio", "hog_local_grain_ratio",
                 "hog_weekly_daily", "hog_weekly_corn_futures_ratio_daily"]:
        exported = pd.read_csv(tmp_path / f"{name}.csv")
        assert exported.empty
        assert exported.columns.tolist() == ["date", name]


def test_incremental_source_update_recomputes_ratio_and_offline_keeps_history(tmp_path):
    config = {"data_dir": tmp_path / "data", "report_dir": tmp_path / "reports",
              "jobs": ["hog_daily", "corn"], "request_timeout": 1, "job_timeout": 1,
              "workers": 1, "retries": 0, "overlap_days": 30, "update_overlap_days": 7}
    store = Store(config["data_dir"] / "research.sqlite3")
    for key, value in [("hog_daily", 12), ("corn", 2000)]:
        store.save(key, frame(["2026-12-09"], [value]), "2026-12-09T12:00:00+08:00", "raw/old")

    def collect(job, config, start, end, raw_dir):
        snapshot = raw_dir / f"{job}.csv.gz"
        values = [14, 15] if job == "hog_daily" else [2000, 2500]
        frame(["2026-12-09", "2026-12-10"], values).to_csv(snapshot, index=False, compression="gzip")
        return {"ok": True, "snapshot": str(snapshot), "attempts": 1,
                "retrieved_at": "2026-12-10T12:00:00+08:00", "requested_start": start}

    with patch("pork_research.pipeline.collect_job", side_effect=collect):
        online = refresh(config, "2010-01-01", "2026-12-10")
    assert online["manifest"]["summary"]["new_rows"] == 2
    assert online["manifest"]["summary"]["revised_rows"] == 1
    csv = config["report_dir"] / "hog_grain_ratio.csv"
    assert pd.read_csv(csv)["hog_grain_ratio"].tolist() == [7, 6]
    history = (config["data_dir"] / "latest_update.json").read_bytes()
    with patch("pork_research.pipeline.collect_job", side_effect=AssertionError("network")):
        offline = refresh(config, "2010-01-01", "2026-12-10", update=False, offline=True)
    assert pd.read_csv(csv)["hog_grain_ratio"].tolist() == [7, 6]
    assert (config["data_dir"] / "latest_update.json").read_bytes() == history
    html = Path(offline["report"]).read_text(encoding="utf-8")
    assert 'data-series="hog_grain_ratio"' in html
    assert "猪粮比（计算值）" in html
    assert "非官方猪粮比价" in html


def test_linear_interpolate_daily_and_ratio():
    from pork_research.analytics import linear_interpolate_daily, hog_weekly_daily, hog_weekly_corn_futures_ratio_daily
    # Empty
    assert linear_interpolate_daily(pd.DataFrame()).empty
    # Single row
    single = frame(["2026-12-01"], [15.0])
    interp_single = linear_interpolate_daily(single)
    assert len(interp_single) == 1
    assert interp_single.loc["2026-12-01", "value"] == 15.0
    # Weekly interpolation: 2026-12-01 (10.0) to 2026-12-05 (14.0) -> step 1.0 per day
    weekly = frame(["2026-12-01", "2026-12-05"], [10.0, 14.0])
    interp = linear_interpolate_daily(weekly)
    assert len(interp) == 5
    assert interp.loc["2026-12-01", "value"] == 10.0
    assert interp.loc["2026-12-02", "value"] == 11.0
    assert interp.loc["2026-12-03", "value"] == 12.0
    assert interp.loc["2026-12-04", "value"] == 13.0
    assert interp.loc["2026-12-05", "value"] == 14.0

    frames = {
        "hog_weekly": weekly,
        "corn_futures": frame(["2026-12-01", "2026-12-02", "2026-12-03"], [2000, 2200, 2400])
    }
    h_daily = hog_weekly_daily(frames)
    assert len(h_daily) == 5
    ratio_df = hog_weekly_corn_futures_ratio_daily(frames)
    assert len(ratio_df) == 3
    # 2026-12-01: 10 / (2000/1000) = 5.0
    # 2026-12-02: 11 / (2200/1000) = 5.0
    # 2026-12-03: 12 / (2400/1000) = 5.0
    assert ratio_df.loc["2026-12-01", "hog_weekly_corn_futures_ratio_daily"] == pytest.approx(5.0)
    assert ratio_df.loc["2026-12-02", "hog_weekly_corn_futures_ratio_daily"] == pytest.approx(5.0)
    assert ratio_df.loc["2026-12-03", "hog_weekly_corn_futures_ratio_daily"] == pytest.approx(5.0)