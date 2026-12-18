"""统一 App 的真实 HTTP、1 元/交易日 标准边界、并发互斥与浏览器闭环验证。"""

from http.client import HTTPConnection
import json
from pathlib import Path
import threading
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pork_research.interactive import model_panel, update_panel
from pork_research.modeling import ModelManager
from pork_research.server import create_server


@pytest.fixture
def app(tmp_path):
    root = Path(__file__).resolve().parents[1]
    template = json.loads((root / "dca_config.json").read_text(encoding="utf-8"))
    template["walk_forward"].update(min_train_weeks=52, refit_weeks=52, search_candidates=8)
    (tmp_path / "dca_config.json").write_text(json.dumps(template), encoding="utf-8")
    reports = tmp_path / "reports"
    reports.mkdir()
    dates = pd.bdate_range("2015-01-01", periods=1300)
    x = np.arange(len(dates))
    pd.DataFrame({"date": dates, "value": 100 * np.exp(0.0002 * x + 0.15 * np.sin(x / 60))}).to_csv(reports / "livestock.csv", index=False)
    pd.DataFrame({"date": dates[::5], "value": 10 + 3 * np.sin(x[::5] / 90)}).to_csv(reports / "hog_weekly.csv", index=False)
    (reports / "hog_futures.csv").write_text("date,value\n", encoding="utf-8")
    pd.DataFrame({"date": dates, "hog_weekly_daily": 10.0}).to_csv(reports / "hog_weekly_daily.csv", index=False)
    config = {"report_dir": reports, "data_dir": tmp_path / "data", "start": "2010-01-01"}
    manager = ModelManager(config, root=tmp_path)
    runner = Mock(return_value={"manifest": {"series": []}})
    instance = create_server(config, port=0, runner=runner, model_manager=manager)
    thread = threading.Thread(target=instance.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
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
    return {
        "references": [{"key": "hog_weekly", "lag_days": 7, "max_age_days": 28}],
        "as_of": str(dates[-1].date()),
        "max_buy_multiple": 2.0,
        "max_sell_multiple": 1.0,
    }


def test_catalog_no_implicit_training_and_panel_injection(app):
    server, manager, runner, _ = app
    code, body = req(server, "/api/model/catalog")
    assert code == 200
    rows = {r["key"]: r for r in body["series"]}
    assert rows["hog_weekly"]["enabled"]
    assert not rows["livestock"]["enabled"]
    assert not rows["hog_weekly_daily"]["enabled"]
    assert not rows["hog_futures"]["enabled"]
    assert "只有表头" in rows["hog_futures"]["reason"]
    assert not rows["corn_futures"]["enabled"]
    assert "找不到" in rows["corn_futures"]["reason"]
    assert req(server, "/api/model/models")[1] == {"models": []}
    assert req(server, "/api/model/status")[1]["state"] == "idle"
    code, html = req(server, "/")
    assert code == 200 and 'id="dca-panel"' in html
    assert html.count('id="dca-panel"') == 1
    assert manager._thread is None
    runner.assert_not_called()


@pytest.mark.parametrize("route", ["train", "predict", "cycle"])
@pytest.mark.parametrize("headers", [{"Origin": "http://evil.test"}, {"X-Update-Token": "wrong"}, {"Host": "evil.test"}])
def test_model_posts_require_same_origin_and_token(app, route, headers):
    server, _, _, _ = app
    assert req(server, "/api/model/" + route, {}, headers)[0] == 403


def write_cycle_history(report_dir):
    dates = pd.bdate_range("2015-01-01", periods=2250)
    x = np.arange(len(dates))
    pd.DataFrame({"date": dates, "value": 100 * np.exp(.15 * np.sin(x / 60))}).to_csv(report_dir / "livestock.csv", index=False)
    ratio = "hog_corn_futures_ratio"
    pd.DataFrame({"date": dates[::5], ratio: 8 + 2 * np.sin(x[::5] / 120)}).to_csv(report_dir / f"{ratio}.csv", index=False)
    return str(dates[-1].date())


def test_cycle_http_validates_options_and_runs_real_training(app):
    server, manager, runner, _ = app
    route = "/api/model/cycle"
    assert req(server, route, {"with_residual": "false"})[0] == 400
    assert req(server, route, {"output_dir": "other"})[0] == 400
    assert req(server, route, {})[0] == 202
    manager.wait(10)
    assert "请先更新数据" in req(server, "/api/model/status")[1]["error"]

    as_of = write_cycle_history(manager.report_dir)
    code, pending = req(server, route, {"as_of": as_of, "with_residual": True})
    assert code == 202 and pending["operation"] == "cycle"
    manager.wait(30)
    state = req(server, "/api/model/status")[1]
    assert state["state"] == "succeeded", state["error"]
    result = state["result"]
    assert result["complete_groups"] >= 1
    assert result["latest_signal"]["signal_date"] == as_of
    assert "residual" in result["groups"][0]["metrics"]
    saved = json.loads((manager.data_dir / "cycle_residual" / "summary.json").read_text(encoding="utf-8"))
    assert saved["groups"] == result["groups"]
    assert req(server, "/api/model/models")[1] == {"models": []}
    runner.assert_not_called()


def test_dashboard_replaces_previously_embedded_model_panel(app):
    server, _, _, _ = app
    server.report_path.write_text(
        '<html><body><style>.old-only{}</style><section id="dca-panel">旧训练区</section>'
        '<script>window.oldPanel = true;</script><p>原报告内容</p></body></html>', encoding="utf-8")
    code, page = req(server, "/")
    assert code == 200
    assert page.count('id="dca-panel"') == 1
    assert 'id="dca-cycle-train"' in page
    assert "window.oldPanel" not in page
    assert "原报告内容" in page


@pytest.mark.parametrize("extra", [
    {"path": "D:/secret"},
    {"output_dir": "../../escape"},
    {"base": 1000},
    {"frequency": "monthly"},
    {"execution_mode": "target_weight"},
])
def test_browser_cannot_supply_paths_or_removed_base_knobs(app, extra):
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
        assert req(server, "/api/model/cycle", {})[0] == 409
    finally:
        release.set()
        server.manager.wait(10)


def test_real_http_train_details_and_predict_one_yuan_standard(app):
    server, manager, _, dates = app
    body = train_body(dates)
    assert req(server, "/api/model/train", body)[0] == 202
    manager.wait(60)
    state = req(server, "/api/model/status")[1]
    assert state["state"] == "succeeded", state
    model_id = state["result"]["model_id"]
    listing = req(server, "/api/model/models")[1]["models"]
    assert listing[0]["references"] == ["hog_weekly"]
    assert listing[0]["daily_base"] == 1.0
    details = req(server, "/api/model/details?id=" + model_id)[1]
    assert details["daily_base"] == 1.0
    assert details["training_inputs"] == {
        "target": {"name": "livestock", "column": "value"},
        "references": [{"name": "hog_weekly", "column": "value", "lag_days": 7, "max_age_days": 28}],
        "feature_columns": [
            "target_return_20", "target_return_65", "target_return_130",
            "target_volatility_65", "target_drawdown_130",
            "hog_weekly__level", "hog_weekly__change_20", "hog_weekly__change_65", "hog_weekly__rank_750",
        ],
    }
    assert [c["key"] for c in details["curves"]] == ["policy", "fixed_dca", "pure_xirr"]
    assert len({tuple(c["dates"]) for c in details["curves"]}) == 1
    assert len({tuple(c["contributions"]) for c in details["curves"]}) == 1
    assert set(details["fold_summary"]) == {"policy", "pure_xirr"}
    assert "excess_profit" in details["excess_curve"]
    history = details["account_history"]
    assert history["injection"][0] == 0.0
    assert history["injection"][1:] == [1.0] * (len(history["date"]) - 1)
    np.testing.assert_allclose(history["profit"], np.array(history["wealth"]) - np.array(history["contributions"]))

    start, end = history["date"][30], history["date"][70]
    query = "/api/model/period?id=" + model_id + "&start=" + start + "&end=" + end
    code, period = req(server, query)
    assert code == 200
    assert period["start"] == start and period["end"] == end
    assert set(period["metrics"]) == {"policy", "fixed_dca", "pure_xirr"}
    assert all(m["contributions"] == 40 for m in period["metrics"].values())
    from dca_model.portfolio import simulate
    saved = manager._model_path(model_id)
    signals = pd.read_csv(saved / "oos_signals.csv", parse_dates=["date"]).set_index("date").loc[start:end]
    prices = pd.Series(history["price"][30:71], index=pd.to_datetime(history["date"][30:71]))
    curve, stats = simulate(prices, signals["reference_weight"], manager._manifest(model_id)["config"]["execution"],
                            fixed_signals=signals.index[signals["fixed_dca"]])
    assert period["metrics"]["policy"]["profit"] == pytest.approx(stats["profit"])
    assert period["curves"][0]["amount"] == pytest.approx(curve["amount"].tolist())
    assert period["curves"][0]["contributions"][0] == 0
    full_query = "/api/model/period?id=" + model_id + "&start=" + history["date"][0] + "&end=" + history["date"][-1]
    full = req(server, full_query)[1]
    for key in ("policy", "fixed_dca", "pure_xirr"):
        assert full["metrics"][key]["final_wealth"] == pytest.approx(details["metrics"][key]["final_wealth"])
        assert full["metrics"][key]["max_drawdown"] == pytest.approx(details["metrics"][key]["max_drawdown"])
    friday = pd.Timestamp(start)
    while friday.weekday() != 4:
        friday += pd.Timedelta(days=1)
    weekend = (friday + pd.Timedelta(days=1)).date().isoformat()
    weekday = (friday + pd.Timedelta(days=4)).date().isoformat()
    weekend_result = req(server, "/api/model/period?id=" + model_id + "&start=" + weekend + "&end=" + weekday)[1]
    assert weekend_result["start"] == (friday + pd.Timedelta(days=3)).date().isoformat()
    assert weekend_result["metrics"]["policy"]["funding_days"] == 1
    assert req(server, query + "&start=" + start)[0] == 400
    assert req(server, "/api/model/period?id=" + model_id + "&start=bad&end=" + end)[0] == 400
    assert req(server, "/api/model/period?id=" + model_id + "&start=2000-01-01&end=" + end)[0] == 400
    assert req(server, "/api/model/period?id=" + model_id + "&start=" + end + "&end=" + start)[0] == 400
    assert req(server, "/api/model/period?id=" + model_id + "&start=" + start + "&end=" + history["date"][31])[0] == 200
    assert req(server, "/api/model/period?id=" + model_id + "&start=" + start + "&end=" + start)[0] == 400

    # 默认留空账户直接给出 1 元/天 标准动作：
    assert req(server, "/api/model/predict", {"model_id": model_id, "as_of": body["as_of"]})[0] == 202
    manager.wait(30)
    state = req(server, "/api/model/status")[1]
    assert state["state"] == "succeeded", state
    std_res = state["result"]
    assert std_res["daily_base"] == 1.0
    assert std_res["account_source"] == "standard_simulated"
    assert std_res["order"]["amount"] == std_res["order"]["multiple"]

    # 自定义 1 元/天 口径现金与持仓：
    request = {"model_id": model_id, "cash": 20, "equity": 30, "as_of": body["as_of"]}
    assert req(server, "/api/model/predict", request)[0] == 202
    manager.wait(30)
    state = req(server, "/api/model/status")[1]
    assert state["state"] == "succeeded", state
    assert state["result"]["account_source"] == "custom_input"

    # 传 base 被严格拒绝：
    assert req(server, "/api/model/predict", {**request, "base": 1000})[0] == 400
    assert req(server, "/api/model/predict", {**request, "cash": float("nan")})[0] == 400
    assert req(server, "/api/model/details?id=" + model_id + "&path=x")[0] == 400


def test_model_panel_browser_train_predict_and_offline(app):
    playwright = pytest.importorskip("playwright.sync_api")
    from plotly.offline import get_plotlyjs

    server, manager, runner, dates = app
    html = (
        '<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<!--LOCAL_UPDATE_BOOTSTRAP--><script>' + get_plotlyjs() + '</script></head><body><main>' +
        update_panel(None) + model_panel() + '</main></body></html>'
    )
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
            assert page.locator("#dca-cycle-train").is_disabled()
            assert "离线页面无法勾选" in page.locator("#dca-selected").inner_text()
            assert not any(url.startswith("http") for url in requests)

            page.goto(server.origin + "/", wait_until="load")
            page.wait_for_function("!document.getElementById('dca-train').disabled")
            assert page.locator("#dca-base").count() == 0
            assert page.locator("#dca-frequency").count() == 0
            assert page.locator("#dca-execution-mode").count() == 0
            assert "已选择 0 条" in page.locator("#dca-selected").inner_text()
            page.locator('input[data-key="hog_weekly"]').check()
            assert "hog_weekly" in page.locator("#dca-selected").inner_text()
            assert "livestock.value" in page.locator("#dca-target").inner_text()
            assert page.locator('input[data-key="hog_weekly_daily"]').is_disabled()
            page.fill("#dca-as-of", str(dates[-1].date()))
            page.click("#dca-train")
            page.wait_for_function("document.getElementById('dca-status').dataset.state === 'succeeded'", timeout=60000)

            assert page.locator("#dca-evaluation").is_visible()
            assert "hog_weekly" in page.locator("#dca-model-info").inner_text()
            page.click("#dca-clear")
            assert "已选择 0 条" in page.locator("#dca-selected").inner_text()
            assert "livestock" in page.locator("#dca-trained-y").inner_text()
            assert "hog_weekly" in page.locator("#dca-trained-x").inner_text()
            assert page.locator("#dca-feature-columns li").count() == 9
            assert page.locator("#dca-effect-kpis .dca-kpi").count() == 4
            assert page.locator("#dca-metrics tr").count() == 3
            assert page.locator("#dca-decisions").is_visible()
            assert page.locator("#dca-decision-summary tr").count() == 4
            assert page.locator("#dca-decision-log tr").count() > 0
            page.fill("#dca-period-start", str(dates[500].date()))
            page.fill("#dca-period-end", str(dates[600].date()))
            page.click("#dca-period-run")
            page.wait_for_selector("#dca-period-result:visible")
            assert page.locator("#dca-period-metrics tr").count() == 3
            assert page.evaluate("document.getElementById('dca-period-chart').data.length") == 3
            assert page.evaluate("document.getElementById('dca-period-trades').data.length") == 1

            assert page.evaluate("document.getElementById('dca-chart').data.length") == 3
            page.select_option("#dca-chart-kind", "excess")
            assert page.evaluate("document.getElementById('dca-chart').data.length") == 1
            page.select_option("#dca-chart-kind", "wealth")
            assert page.evaluate("document.getElementById('dca-chart').data.length") == 4

            daily_total = page.evaluate("Array.from(document.getElementById('dca-daily-chart').data[0].y).reduce((a,b)=>a+b,0)")
            page.select_option("#dca-cash-frequency", "weekly")
            assert page.evaluate("document.getElementById('dca-daily-chart').data[0].y.reduce((a,b)=>a+b,0)") == pytest.approx(daily_total)
            page.select_option("#dca-cash-frequency", "monthly")
            assert page.evaluate("document.getElementById('dca-daily-chart').data[0].y.reduce((a,b)=>a+b,0)") == pytest.approx(daily_total)

            with page.expect_download() as downloaded:
                page.click("#dca-export-cash")
            assert downloaded.value.suggested_filename.startswith("dca-1yuan-")

            # 留空账户直接点击生成今日 1 元/天 标准建议：
            page.click("#dca-predict")
            page.wait_for_function("!document.getElementById('dca-prediction').hidden", timeout=30000)
            assert "元/天" in page.locator("#dca-prediction-cards").inner_text()
            assert "定投倍数" in page.locator("#dca-prediction-cards").inner_text()

            cycle_as_of = write_cycle_history(manager.report_dir)
            page.fill("#dca-cycle-as-of", cycle_as_of)
            page.click("#dca-cycle-train")
            page.wait_for_selector("#dca-cycle-result:visible", timeout=60000)
            assert page.locator("#dca-cycle-signals .dca-kpi").count() == 2
            assert cycle_as_of in page.locator("#dca-cycle-status").inner_text()
            assert "固定定投" in page.locator("#dca-cycle-metrics").inner_text()
            assert page.locator("#dca-prediction").is_visible()

            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=10000)
            assert page.locator("#dca-train").is_visible()
            assert not errors
            runner.assert_not_called()
        finally:
            browser.close()