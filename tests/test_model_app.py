"""统一App的真实HTTP、安全边界、并发互斥和可选浏览器闭环。"""

from http.client import HTTPConnection
import json
from pathlib import Path
import threading
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pork_research.interactive import model_panel, update_panel
from pork_research.modeling import ModelInputError, ModelManager
from pork_research.server import create_server


@pytest.fixture
def app(tmp_path):
    root = Path(__file__).resolve().parents[1]
    template = json.loads((root / "dca_config.json").read_text(encoding="utf-8"))
    template.update(iterations=5, min_train_weeks=52, refit_weeks=52, horizon_sessions=20)
    (tmp_path / "dca_config.json").write_text(json.dumps(template), encoding="utf-8")
    reports = tmp_path / "reports"
    reports.mkdir()
    dates = pd.bdate_range("2015-01-01", periods=1300)
    x = np.arange(len(dates))
    pd.DataFrame({"date": dates, "value": 100 * np.exp(.0002 * x + .15 * np.sin(x / 60))}).to_csv(reports / "livestock.csv", index=False)
    pd.DataFrame({"date": dates[::5], "value": 10 + 3 * np.sin(x[::5] / 90)}).to_csv(reports / "hog_weekly.csv", index=False)
    pd.DataFrame({"date": dates, "hog_weekly_daily": 10.0}).to_csv(reports / "hog_weekly_daily.csv", index=False)
    config = {"report_dir": reports, "data_dir": tmp_path / "data", "start": "2010-01-01"}
    manager = ModelManager(config, root=tmp_path)
    runner = Mock(return_value={"manifest": {"series": []}})
    instance = create_server(config, port=0, runner=runner, model_manager=manager)
    thread = threading.Thread(target=instance.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    yield instance, manager, runner, dates
    instance.shutdown()
    instance.server_close()
    thread.join(5)
    instance.manager.wait(10)
    manager.wait(30)


def req(server, route, body=None, headers=None):
    method = "POST" if body is not None else "GET"
    base = {"Host": server.expected_host}
    if method == "POST":
        base.update(Origin=server.origin, **{"X-Update-Token": server.token, "Content-Type": "application/json"})
    base.update(headers or {})
    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        conn.request(method, route, body=None if body is None else body if isinstance(body, str) else json.dumps(body), headers=base)
        result = conn.getresponse()
        raw = result.read().decode("utf-8")
        return result.status, json.loads(raw) if result.getheader("Content-Type").startswith("application/json") else raw
    finally:
        conn.close()


def train_body(dates):
    return {"references": [{"key": "hog_weekly", "lag_days": 7, "max_age_days": 28}],
            "frequency": "monthly", "base": 1000, "as_of": str(dates[-1].date())}


def test_catalog_no_implicit_training_and_legacy_panel_injection(app):
    server, manager, runner, _ = app
    code, body = req(server, "/api/model/catalog")
    assert code == 200
    rows = {r["key"]: r for r in body["series"]}
    assert rows["hog_weekly"]["enabled"]
    assert not rows["livestock"]["enabled"]
    assert not rows["hog_weekly_daily"]["enabled"]
    assert req(server, "/api/model/models")[1] == {"models": []}
    assert req(server, "/api/model/status")[1]["state"] == "idle"
    code, html = req(server, "/")
    assert code == 200 and 'id="dca-panel"' in html
    assert html.count('id="dca-panel"') == 1
    assert manager._thread is None
    runner.assert_not_called()


@pytest.mark.parametrize("route", ["train", "predict"])
@pytest.mark.parametrize("headers", [{"Origin": "http://evil.test"}, {"X-Update-Token": "wrong"}, {"Host": "evil.test"}])
def test_model_posts_require_same_origin_and_token(app, route, headers):
    server, _, _, _ = app
    assert req(server, "/api/model/" + route, {}, headers)[0] == 403


@pytest.mark.parametrize("extra", [{"path": "D:/secret"}, {"output_dir": "../../escape"}, {"iterations": 999999}])
def test_browser_cannot_supply_paths_or_arbitrary_training_config(app, extra):
    server, _, _, dates = app
    code, body = req(server, "/api/model/train", {**train_body(dates), **extra})
    assert code == 400
    assert "secret" not in json.dumps(body)


@pytest.mark.parametrize("model_id", ["../../private", "C:/secret", "", "20261210T060829_446452Z/../x"])
def test_model_id_traversal_rejected(app, model_id):
    server, _, _, _ = app
    assert req(server, "/api/model/predict", {"model_id": model_id})[0] == 400


@pytest.mark.parametrize("reference", [
    {"key": "hog_weekly_daily", "lag_days": 7, "max_age_days": 28},
    {"key": "../../private", "lag_days": 7, "max_age_days": 28},
    {"key": "hog_weekly", "lag_days": -1, "max_age_days": 28},
    {"key": "hog_weekly", "lag_days": True, "max_age_days": 28},
    {"key": "hog_weekly", "lag_days": 30, "max_age_days": 7},
])
def test_invalid_and_interpolated_references_rejected(app, reference):
    server, _, _, dates = app
    body = train_body(dates)
    body["references"] = [reference]
    assert req(server, "/api/model/train", body)[0] == 400


@pytest.mark.parametrize("body", ["[]", "{bad", "null", "x" * 8193])
def test_malformed_and_oversized_body_rejected(app, body):
    server, _, _, _ = app
    assert req(server, "/api/model/train", body)[0] in {400, 413}


def test_train_update_mutual_exclusion_and_sanitized_errors(app):
    server, manager, runner, dates = app
    entered, release = threading.Event(), threading.Event()

    def blocked(*args, **kwargs):
        kwargs["progress"]({"stage": "fold", "fold": 1, "path": "D:/secret"})
        entered.set()
        assert release.wait(10)
        raise RuntimeError("D:/secret/password")

    manager.trainer = blocked
    try:
        code, body = req(server, "/api/model/train", train_body(dates))
        assert code == 202 and body["running"]
        assert entered.wait(5)
        assert req(server, "/api/model/train", train_body(dates))[0] == 409
        assert req(server, "/api/update", {})[0] == 409
        status = req(server, "/api/model/status")[1]
        assert status["progress"] == {"stage": "fold", "fold": 1}
    finally:
        release.set()
        manager.wait(10)
    failed = req(server, "/api/model/status")[1]
    assert failed["state"] == "failed"
    assert "secret" not in json.dumps(failed)
    runner.assert_not_called()
    assert req(server, "/api/update", {})[0] == 202


def test_training_rejected_while_update_is_running(app):
    server, _, runner, dates = app
    release, entered = threading.Event(), threading.Event()

    def blocked(*a, **k):
        entered.set()
        assert release.wait(10)
        return {"manifest": {"series": []}}

    runner.side_effect = blocked
    try:
        assert req(server, "/api/update", {})[0] == 202
        assert entered.wait(5)
        assert req(server, "/api/model/train", train_body(dates))[0] == 409
    finally:
        release.set()
        server.manager.wait(10)


def test_real_http_train_details_and_predict(app):
    pytest.importorskip("catboost")
    server, manager, _, dates = app
    body = train_body(dates)
    assert req(server, "/api/model/train", body)[0] == 202
    manager.wait(60)
    state = req(server, "/api/model/status")[1]
    assert state["state"] == "succeeded", state
    model_id = state["result"]["model_id"]
    listing = req(server, "/api/model/models")[1]["models"]
    assert listing[0]["references"] == ["hog_weekly"]
    details = req(server, "/api/model/details?id=" + model_id)[1]
    assert len(details["curves"]) == 4
    assert details["training_objective"] == "maximize_xirr"
    history = details["account_history"]
    assert details["execution"]["base_period"] == "trading_day"
    assert history["injection"][1:] == [1000] * (len(history["date"]) - 1)
    np.testing.assert_allclose(history["profit"], np.array(history["wealth"]) - np.array(history["contributions"]))
    assert all("private" not in str(r) for r in details["curves"])
    request = {"model_id": model_id, "cash": 2000, "equity": 3000, "base": 1000, "as_of": body["as_of"]}
    assert req(server, "/api/model/predict", request)[0] == 202
    manager.wait(30)
    state = req(server, "/api/model/status")[1]
    assert state["state"] == "succeeded", state
    result = state["result"]
    assert result["reference_selection"] == ["hog_weekly"]
    assert result["order"]["amount"] == pytest.approx(1000 * (1 + result["order"]["alpha"]))
    assert req(server, "/api/model/predict", {**request, "cash": float("nan")})[0] == 400
    assert req(server, "/api/model/details?id=" + model_id + "&path=x")[0] == 400
    assert req(server, "/api/model/train", {**body, "base": True})[0] == 400


def test_model_panel_browser_train_predict_and_offline(app):
    pytest.importorskip("catboost")
    playwright = pytest.importorskip("playwright.sync_api")
    from plotly.offline import get_plotlyjs

    server, _, runner, dates = app
    html = ('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<!--LOCAL_UPDATE_BOOTSTRAP--><script>' + get_plotlyjs() + '</script></head><body><main>' +
            update_panel(None) + model_panel() + '</main></body></html>')
    server.report_path.write_text(html, encoding="utf-8")
    with playwright.sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="msedge", headless=True)
        except playwright.Error as exc:
            pytest.skip(str(exc))
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 1100})
            errors, requests = [], []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("request", lambda r: requests.append(r.url))
            page.goto(server.report_path.as_uri(), wait_until="load")
            assert page.locator("#dca-train").is_disabled()
            assert not any(url.startswith("http") for url in requests)
            page.goto(server.origin + "/", wait_until="load")
            page.wait_for_function("!document.getElementById('dca-train').disabled")
            assert page.locator("#dca-frequency").input_value() == "daily"
            assert page.locator("#dca-execution-mode").input_value() == "continuous_dca"
            assert "已选择 0 条" in page.locator("#dca-selected").inner_text()
            page.locator('input[data-key="hog_weekly"]').check()
            assert page.locator('input[data-key="hog_weekly_daily"]').is_disabled()
            page.fill("#dca-as-of", str(dates[-1].date()))
            page.click("#dca-train")
            page.wait_for_function("document.getElementById('dca-status').dataset.state === 'succeeded'", timeout=60000)
            assert page.locator("#dca-evaluation").is_visible()
            assert "hog_weekly" in page.locator("#dca-model-info").inner_text()
            assert page.locator("#dca-metrics tr").count() == 4
            assert "XIRR" in page.locator("#dca-model-info").inner_text()
            assert page.locator("#dca-decisions").is_visible()
            assert page.locator("#dca-decision-summary tr").count() == 4
            assert page.locator("#dca-decision-log tr").count() > 0
            assert "待观察" in page.locator("#dca-decision-log").inner_text()
            assert "按偏差调节" in page.locator("#dca-decision-log").inner_text() or "明显超配" in page.locator("#dca-decision-log").inner_text()
            page.select_option("#dca-decision-horizon", "12")
            assert "未到期不评分" in page.locator("#dca-decision-info").inner_text()
            assert page.evaluate("document.getElementById('dca-chart').data.length") == 4
            assert page.locator("#dca-chart-kind").input_value() == "profit"
            assert page.evaluate("document.getElementById('dca-daily-chart').data.length") == 3
            assert page.evaluate("document.getElementById('dca-capital-chart').data.length") == 3
            daily_total = page.evaluate("Array.from(document.getElementById('dca-daily-chart').data[0].y).reduce((a,b)=>a+b,0)")
            page.select_option("#dca-cash-frequency", "weekly")
            assert page.evaluate("document.getElementById('dca-daily-chart').data[0].y.reduce((a,b)=>a+b,0)") == pytest.approx(daily_total)
            page.select_option("#dca-cash-frequency", "monthly")
            assert page.evaluate("document.getElementById('dca-daily-chart').data[0].y.reduce((a,b)=>a+b,0)") == pytest.approx(daily_total)
            with page.expect_download() as downloaded:
                page.click("#dca-export-cash")
            assert downloaded.value.suggested_filename.startswith("dca-cash-")
            page.fill("#dca-cash", "2000")
            page.fill("#dca-equity", "3000")
            page.click("#dca-predict")
            page.wait_for_function("!document.getElementById('dca-prediction').hidden", timeout=30000)
            assert "alpha" in page.locator("#dca-prediction-cards").inner_text()
            page.select_option("#dca-chart-kind", "unit_nav")
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=10000)
            assert page.locator("#dca-train").is_visible()
            assert not errors
            runner.assert_not_called()
        finally:
            browser.close()