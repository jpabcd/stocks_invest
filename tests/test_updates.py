"""日常追补、窗口修订、模块边界及本地按钮端到端验收，无外网调用。"""

import json
from pathlib import Path
import sqlite3
import threading
from unittest.mock import patch

import pandas as pd
import pytest

from pork_research.application import refresh
from pork_research.datasets import prepare_dataset
from pork_research.locking import data_lock
from pork_research.pipeline import acquire, load_config
from pork_research.server import create_server
from pork_research.storage import Store
from pork_research.updates import requested_start
from pork_research.visualization import render


def cfg(path, jobs=None):
    return {"start": "2010-01-01", "data_dir": path / "data", "report_dir": path / "reports",
            "jobs": jobs or ["livestock"], "request_timeout": 1, "job_timeout": 1,
            "workers": 1, "retries": 0, "overlap_days": 30, "update_overlap_days": 7}


def data(dates, values):
    return pd.DataFrame({"date": dates, "value": values})


def seeded(config):
    store = Store(config["data_dir"] / "research.sqlite3")
    store.save("livestock", data(["2026-01-01", "2026-12-01", "2026-12-08"], [10, 11, 12]),
               "2026-12-08T01:00:00+08:00", "raw/old")
    return store


def collector(calls):
    def collect(job, config, start, end, raw_dir):
        calls.append((job, start, end))
        snapshot = raw_dir / f"{job}.csv.gz"
        pd.DataFrame({"日期": ["2026-01-01", "2026-12-01", "2026-12-08", "2026-12-09", "2026-12-10"],
                      "收盘": [999, 15, 12, 13, 14]}).to_csv(snapshot, index=False, compression="gzip")
        return {"ok": True, "snapshot": str(snapshot), "attempts": 1,
                "retrieved_at": "2026-12-10T12:00:00+08:00", "requested_start": start}
    return collect


def test_daily_update_only_merges_recent_window_and_is_idempotent(tmp_path):
    config = cfg(tmp_path)
    store = seeded(config)
    calls = []
    with patch("pork_research.pipeline.collect_job", side_effect=collector(calls)):
        first = refresh(config, "2010-01-01", "2026-12-10")
        second = refresh(config, "2010-01-01", "2026-12-10")
    assert calls == [("livestock", "2026-12-01", "2026-12-10"),
                     ("livestock", "2026-12-03", "2026-12-10")]
    assert first["manifest"]["summary"] == {"new_rows": 2, "revised_rows": 1,
                                             "retracted_rows": 0, "new_or_revised": 3, "failed_series": 0}
    assert second["manifest"]["summary"]["new_or_revised"] == 0
    assert store.read("livestock", "2010-01-01", "2026-12-10")["value"].tolist() == [10, 15, 12, 13, 14]
    with sqlite3.connect(store.path) as con:
        assert con.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 6
    assert Path(first["report"]).exists()
    assert (config["report_dir"] / "spreads.csv").exists()


def test_missing_days_are_caught_up_from_last_observation(tmp_path):
    config = cfg(tmp_path)
    store = Store(config["data_dir"] / "research.sqlite3")
    store.save("livestock", data(["2026-10-01"], [10]), "2026-10-02", "raw/a")
    assert requested_start(store, "livestock", config, "2010-01-01", "2026-12-10", update=True) == "2026-09-24"
    assert requested_start(store, "livestock", config, "2010-01-01", "2026-12-10", update=True, refresh_history=True) == "2010-01-01"


def test_daily_range_endpoint_does_not_repeat_backfill_without_audit_history(tmp_path):
    config = cfg(tmp_path, ["csi300"])
    store = Store(config["data_dir"] / "research.sqlite3")
    for key in ["csi300", "csi_pe"]:
        store.save(key, data(["2026-12-08"], [10]), "2026-12-09", "raw/a")
    assert requested_start(store, "csi300", config, "2010-01-01", "2026-12-10", update=True) == "2026-12-01"
    assert requested_start(store, "csi300", config, "2010-01-01", "2026-12-10") == "2010-01-01"


def test_empty_cache_initializes_from_configured_start(tmp_path):
    config = cfg(tmp_path)
    store = Store(config["data_dir"] / "research.sqlite3")
    assert requested_start(store, "livestock", config, "2010-01-01", "2026-12-10", update=True) == "2010-01-01"


def test_failed_daily_update_preserves_cache_and_reports_failure(tmp_path):
    config = cfg(tmp_path)
    store = seeded(config)
    with patch("pork_research.pipeline.collect_job", return_value={"ok": False, "error": "upstream unavailable"}):
        result = refresh(config, "2010-01-01", "2026-12-10")
    assert result["manifest"]["summary"]["failed_series"] == 1
    assert result["manifest"]["series"][0]["status"] == "cached_after_failure"
    assert store.read("livestock", "2010-01-01", "2026-12-10")["value"].tolist() == [10, 11, 12]
    assert result["manifest"]["last_update"]["summary"]["failed_series"] == 1


def test_last_attempt_survives_offline_report_without_network(tmp_path):
    config = cfg(tmp_path)
    seeded(config)
    with patch("pork_research.pipeline.collect_job", side_effect=collector([])):
        first = refresh(config, "2010-01-01", "2026-12-10")
    before = (config["data_dir"] / "latest_update.json").read_bytes()
    with patch("pork_research.pipeline.collect_job", side_effect=AssertionError("network")):
        second = refresh(config, "2010-01-01", "2026-12-10", update=False, offline=True)
    assert second["manifest"]["last_update"] == first["manifest"]["last_update"]
    assert (config["data_dir"] / "latest_update.json").read_bytes() == before


def test_modular_stages_have_no_visualization_side_effects(tmp_path):
    config = cfg(tmp_path)
    seeded(config)
    frames, rows, manifest = acquire(config, "2010-01-01", "2026-12-10", offline=True)
    assert not config["report_dir"].exists()
    with patch("pork_research.datasets.spreads", wraps=__import__("pork_research.analytics", fromlist=["spreads"]).spreads) as formula:
        dataset = prepare_dataset(frames)
        render(dataset, rows, manifest, config["report_dir"] / "dashboard.html")
        assert formula.call_count == 1
    assert not (config["report_dir"] / "raw_prices.csv").exists()


def test_collect_only_skips_indicator_and_html_generation(tmp_path):
    config = cfg(tmp_path)
    with patch("pork_research.pipeline.collect_job", side_effect=collector([])):
        result = refresh(config, "2010-01-01", "2026-12-10", collect_only=True)
    assert (config["report_dir"] / "livestock.csv").exists()
    assert not Path(result["report"]).exists()
    assert not (config["report_dir"] / "spreads.csv").exists()


def test_data_directory_lock_rejects_concurrent_writers_and_releases(tmp_path):
    with data_lock(tmp_path):
        with pytest.raises(RuntimeError, match="已有更新"):
            with data_lock(tmp_path):
                pytest.fail("must not acquire second writer")
    with data_lock(tmp_path):
        pass


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_update_overlap_config_is_positive_integer(tmp_path, bad):
    config = cfg(tmp_path)
    config["data_dir"] = "data"; config["report_dir"] = "reports"
    config["update_overlap_days"] = bad
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="update_overlap_days"):
        load_config(path)


def test_update_button_end_to_end_and_offline_never_calls_localhost(tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    config = cfg(tmp_path)
    seeded(config)
    refresh(config, "2010-01-01", "2026-12-10", update=False, offline=True)
    calls = []
    instance = create_server(config, port=0, end="2026-12-10")
    thread = threading.Thread(target=instance.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    try:
        with playwright.sync_playwright() as p:
            try:
                browser = p.chromium.launch(channel="msedge", headless=True)
            except playwright.Error as exc:
                pytest.skip(str(exc))
            page = browser.new_page()
            requests, errors = [], []
            page.on("request", lambda request: requests.append(request.url))
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto((config["report_dir"] / "dashboard.html").as_uri(), wait_until="load")
            assert page.locator("#update-data").is_disabled()
            assert not any(url.startswith("http") for url in requests)
            page.goto(instance.origin + "/", wait_until="load")
            page.wait_for_function("!document.getElementById('update-data').disabled")
            assert not calls
            with patch("pork_research.pipeline.collect_job", side_effect=collector(calls)):
                page.click("#update-data")
                page.wait_for_function("document.getElementById('update-panel').dataset.state === 'succeeded'", timeout=20000)
            assert "新增 2 条" in page.locator("#update-status").inner_text()
            assert "修订 1 条" in page.locator("#update-status").inner_text()
            assert page.locator("#reload-report").is_visible()
            assert len(calls) == 1
            page.click("#reload-report")
            page.wait_for_load_state("load")
            assert "上次持久化更新尝试" in page.locator("#update-last-attempt").inner_text()
            with patch("pork_research.pipeline.collect_job", side_effect=collector(calls)):
                page.wait_for_function("!document.getElementById('update-data').disabled")
                page.click("#update-data")
                page.wait_for_function("document.getElementById('update-panel').dataset.state === 'succeeded'", timeout=20000)
            assert "未发现新增或修订" in page.locator("#update-status").inner_text()
            assert len(calls) == 2 and not errors
            browser.close()
    finally:
        instance.shutdown(); instance.server_close(); thread.join(5); instance.manager.wait(5)