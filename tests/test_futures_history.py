"""玉米/豆粕期货主力连续历史、独立缓存口径及研究比值。"""

from unittest.mock import patch

import pandas as pd
import pytest

from pork_research.analytics import hog_corn_futures_ratio, hog_futures_corn_ratio
from pork_research.catalog import DERIVED_SPECS, SPECS
from pork_research.datasets import prepare_dataset
from pork_research.exports import export_indicators
from pork_research.providers import extract, fetch
from pork_research.storage import Store
from pork_research.updates import DATE_RANGE_JOBS, requested_start


def frame(dates, values):
    return pd.DataFrame({"date": dates, "value": values})


def futures_frame(dates, closes):
    return pd.DataFrame({"日期": dates, "开盘价": closes, "最高价": closes,
                         "最低价": closes, "收盘价": closes,
                         "动态结算价": [value + 1 for value in closes]})


def test_fetch_requests_correct_dce_main_continuous_symbols_and_date_window():
    with patch("akshare.futures_main_sina", side_effect=[futures_frame([], []),
                                                         futures_frame([], []),
                                                         futures_frame([], [])]) as source:
        fetch("corn_futures", "2015-01-05", "2026-12-10", 1)
        fetch("soymeal_futures", "2020-01-01", "2026-12-10", 1)
        fetch("hog_futures", "2021-01-08", "2026-12-10", 1)
    assert [call.kwargs for call in source.call_args_list] == [
        {"symbol": "C0", "start_date": "20150105", "end_date": "20261210"},
        {"symbol": "M0", "start_date": "20200101", "end_date": "20261210"},
        {"symbol": "LH0", "start_date": "20210108", "end_date": "20261210"},
    ]


@pytest.mark.parametrize("job", ["corn_futures", "soymeal_futures", "hog_futures"])
def test_extract_uses_close_not_dynamic_settlement_and_keeps_separate_keys(job):
    raw = futures_frame(["2015-01-05", "2015-01-06"], [2377, 2389])
    result = extract(job, raw)
    assert list(result) == [job]
    assert result[job].to_dict("records") == [
        {"date": "2015-01-05", "value": 2377},
        {"date": "2015-01-06", "value": 2389},
    ]
    assert SPECS[job].unit == "元/吨"
    assert "主力连续" in SPECS[job].name


@pytest.mark.parametrize("raw", [
    pd.DataFrame({"日期": ["2015-01-05"], "动态结算价": [2300]}),
    pd.DataFrame({"收盘价": [2300]}),
])
def test_futures_schema_changes_fail_instead_of_guessing(raw):
    with pytest.raises(KeyError):
        extract("corn_futures", raw)


def test_futures_ratio_uses_exact_date_intersection_without_filling_or_mutation():
    frames = {
        "hog_weekly": frame(["2015-01-05", "2015-01-12", "2015-01-19"], [13.49, 14, 16]),
        "corn_futures": frame(["2015-01-05", "2015-01-19", "2015-01-26"], [2377, 2400, 0]),
        "corn": frame(["2015-01-12"], [1000]),
    }
    before = {key: value.copy(deep=True) for key, value in frames.items()}
    result = hog_corn_futures_ratio(frames)
    assert result.index.tolist() == ["2015-01-05", "2015-01-19"]
    assert result["hog_corn_futures_ratio"].tolist() == pytest.approx([13.49 / 2.377, 16 / 2.4])
    for key in frames:
        pd.testing.assert_frame_equal(frames[key], before[key])
    assert DERIVED_SPECS["hog_corn_futures_ratio"].name.startswith("生猪/玉米期货")
    assert "非官方猪粮比价" in DERIVED_SPECS["hog_corn_futures_ratio"].source


def test_dataset_calculates_and_exports_futures_ratio_once(tmp_path):
    frames = {
        "hog_weekly": frame(["2015-01-05", "2015-01-12"], [13.49, 14]),
        "corn_futures": frame(["2015-01-05", "2015-01-12"], [2377, 2400]),
    }
    with patch("pork_research.datasets.hog_corn_futures_ratio",
               wraps=hog_corn_futures_ratio) as formula:
        dataset = prepare_dataset(frames)
        assert prepare_dataset(dataset) is dataset
        export_indicators(dataset, tmp_path)
    assert formula.call_count == 1
    assert dataset.curves["hog_corn_futures_ratio"].tolist() == pytest.approx(
        [13.49 / 2.377, 14 / 2.4])
    exported = pd.read_csv(tmp_path / "hog_corn_futures_ratio.csv")
    assert exported.columns.tolist() == ["date", "hog_corn_futures_ratio"]
    assert exported.iloc[:, 1].tolist() == pytest.approx([13.49 / 2.377, 14 / 2.4])


@pytest.mark.parametrize("frames", [
    {}, {"hog_weekly": frame(["2015-01-05"], [13])},
    {"corn_futures": frame(["2015-01-05"], [2000])},
    {"hog_weekly": frame([], []), "corn_futures": frame(["2015-01-05"], [2000])},
])
def test_futures_ratio_empty_inputs_have_stable_export(tmp_path, frames):
    export_indicators(prepare_dataset(frames), tmp_path)
    result = pd.read_csv(tmp_path / "hog_corn_futures_ratio.csv")
    assert result.empty
    assert result.columns.tolist() == ["date", "hog_corn_futures_ratio"]


def test_futures_sources_are_incremental_date_range_jobs(tmp_path):
    store = Store(tmp_path / "research.sqlite3")
    dates = ["2015-01-05", "2026-12-01", "2026-12-08"]
    for key, values in [("corn_futures", [2377, 2200, 2250]),
                        ("soymeal_futures", [2805, 3100, 3200]),
                        ("hog_futures", [15000, 14800, 15100])]:
        store.save(key, frame(dates, values), "2026-12-09", "raw/old")
        store.record_fetch(key, "2010-01-01", "2026-12-09", "2026-12-09")
        assert requested_start(store, key, {}, "2010-01-01", "2026-12-10",
                               update=True) == "2026-12-01"
    assert {"corn_futures", "soymeal_futures", "hog_futures"}.issubset(DATE_RANGE_JOBS)


def test_pure_hog_futures_corn_ratio_calculation_and_export(tmp_path):
    frames = {
        "hog_futures": frame(["2021-01-08", "2021-01-11"], [28000, 26000]),
        "corn_futures": frame(["2021-01-08", "2021-01-11"], [2800, 2600]),
    }
    result = hog_futures_corn_ratio(frames)
    assert result.index.tolist() == ["2021-01-08", "2021-01-11"]
    assert result["hog_futures_corn_ratio"].tolist() == pytest.approx([10.0, 10.0])
    dataset = prepare_dataset(frames)
    export_indicators(dataset, tmp_path)
    exported = pd.read_csv(tmp_path / "hog_futures_corn_ratio.csv")
    assert exported.columns.tolist() == ["date", "hog_futures_corn_ratio"]
    assert exported.iloc[:, 1].tolist() == pytest.approx([10.0, 10.0])


def test_active_catalog_does_not_expose_retired_spot_long_history_keys():
    assert "corn_spot_weekly" not in SPECS
    assert "soymeal" not in SPECS
    assert {"corn_futures", "soymeal_futures", "hog_futures"}.issubset(SPECS)
