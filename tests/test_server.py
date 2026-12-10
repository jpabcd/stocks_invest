"""Real loopback HTTP tests, with no external collection and no timing sleeps."""

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import threading
from types import ModuleType
from unittest.mock import Mock, patch

import pytest

from pork_research import server as module


def result(*rows):
    return {"manifest": {"series": list(rows)}, "report": "D:/private/dashboard.html"}


@pytest.fixture
def local(tmp_path):
    active = []

    def make(runner=None, report=True, **kwargs):
        if report:
            (tmp_path / "dashboard.html").write_text(
                "<html><head><!--LOCAL_UPDATE_BOOTSTRAP--></head><body>report</body></html>",
                encoding="utf-8")
        config = {"report_dir": tmp_path, "data_dir": tmp_path / "private", "start": "2010-01-01"}
        runner = runner if runner is not None else Mock(return_value=result())
        instance = module.create_server(config, port=0, runner=runner, **kwargs)
        thread = threading.Thread(target=instance.serve_forever,
                                  kwargs={"poll_interval": 0.01}, daemon=True)
        active.append((instance, thread))
        thread.start()
        return instance, runner

    yield make
    for instance, thread in active:
        instance.shutdown()
        instance.server_close()
        thread.join(5)
        instance.manager.wait(5)
        assert not thread.is_alive()


def request(instance, path="/api/status", method="GET", body=None, headers=None):
    defaults = {"Host": instance.expected_host}
    if method == "POST":
        defaults.update({"Origin": instance.origin, "X-Update-Token": instance.token,
                         "Content-Type": "application/json"})
        body = "{}" if body is None else body
    for key, value in (headers or {}).items():
        if value is None:
            defaults.pop(key, None)
        else:
            defaults[key] = value
    connection = HTTPConnection("127.0.0.1", instance.server_port, timeout=5)
    try:
        connection.request(method, path, body=body, headers=defaults)
        response = connection.getresponse()
        raw = response.read().decode("utf-8")
        response_headers = dict(response.getheaders())
        assert response_headers["Cache-Control"] == "no-store"
        assert not any(key.lower().startswith("access-control-") for key in response_headers)
        return response.status, raw, response_headers
    finally:
        connection.close()


def status(instance):
    code, body, _ = request(instance)
    assert code == 200
    return json.loads(body)


def test_root_injection_status_and_fresh_session(local):
    first, runner = local()
    assert first.server_address == ("127.0.0.1", first.server_port)
    for path in ("/", "/dashboard.html"):
        code, page, headers = request(first, path)
        assert code == 200
        assert module.BOOTSTRAP not in page
        assert f'window.PORK_UPDATE={{"token": "{first.token}"}};' in page
        assert headers["Content-Type"].startswith("text/html")
    idle = status(first)
    assert idle["state"] == "idle" and not idle["running"]
    assert idle["last_completion"] is None
    assert first.token not in json.dumps(idle)
    runner.assert_not_called()
    second, _ = local()
    assert second.token != first.token
    assert second.token in request(second, "/")[1]
    assert request(second, "/api/update", "POST", headers={"X-Update-Token": first.token})[0] == 403


def test_no_report_friendly_and_no_automatic_update(local):
    instance, runner = local(report=False)
    code, page, _ = request(instance, "/")
    assert code == 200 and "报告尚未生成" in page
    assert instance.token in page
    assert status(instance)["state"] == "idle"
    runner.assert_not_called()


def test_injection_is_safe_even_with_malicious_token(local):
    instance, _ = local()
    instance.token = '</script><img src=x onerror=alert(1)>&\u2028'
    page = request(instance, "/")[1]
    assert "</script><img" not in page
    encoded = page.split("window.PORK_UPDATE=", 1)[1].split(";</script>", 1)[0]
    assert json.loads(encoded)["token"] == instance.token


def test_existing_report_without_placeholder_gets_bootstrap(local):
    instance, _ = local()
    instance.report_path.write_text("<html>legacy report</html>", encoding="utf-8")
    page = request(instance, "/")[1]
    assert "legacy report" in page and instance.token in page


def test_update_async_duplicate_progress_and_summary(local):
    entered, release = threading.Event(), threading.Event()
    callback = []

    def run(config, start, end, *, update, progress):
        assert update is True and start == "2010-01-01"
        callback.append(progress)
        progress({"event": "series_complete", "key": "corn", "completed": 1,
                  "total": 2, "new_rows": 3, "message": "D:/secret/token",
                  "path": str(config["data_dir"]), "token": instance.token})
        entered.set()
        assert release.wait(5)
        return result({"key": "corn", "status": "fetched", "new_or_revised": 5,
                       "new_rows": 3, "revised_rows": 2, "retracted_rows": 1})

    instance, _ = local(run)
    try:
        code, body, _ = request(instance, "/api/update", "POST")
        assert code == 202 and json.loads(body)["state"] == "running"
        assert entered.wait(5)
        running = status(instance)
        assert running["progress"] == {"event": "series_complete", "key": "corn",
                                       "completed": 1, "total": 2, "new_rows": 3}
        assert "secret" not in json.dumps(running) and instance.token not in json.dumps(running)
        assert request(instance, "/api/update", "POST")[0] == 409
        copied = instance.manager.status()
        copied["progress"]["key"] = "mutated"
        assert status(instance)["progress"]["key"] == "corn"
    finally:
        release.set()
        instance.manager.wait(5)
    done = status(instance)
    assert done["state"] == "succeeded" and not done["running"]
    assert done["summary"] == {"total_series": 1, "succeeded_series": 1,
                               "failed_series": 0, "new_or_revised": 5,
                               "new_rows": 3, "revised_rows": 2, "retracted_rows": 1}
    assert done["completed_at"] and done["last_completion"]["state"] == "succeeded"
    callback[0]({"key": "late"})
    assert status(instance) == done
    assert "D:/private" not in json.dumps(done)


def test_manager_start_is_atomic(local):
    release = threading.Event()
    runner = Mock(side_effect=lambda *a, **k: (release.wait(5), result())[1])
    instance, _ = local(runner)
    barrier = threading.Barrier(8)

    def click(_):
        barrier.wait(5)
        return instance.manager.start_update()

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            accepted = list(pool.map(click, range(8)))
        assert sum(item is not None for item in accepted) == 1
    finally:
        release.set()
        instance.manager.wait(5)
    assert runner.call_count == 1


def test_date_fresh_each_click_and_start_default(local):
    instance, runner = local()
    with patch.object(module, "today_shanghai", side_effect=["2026-12-10", "2026-12-11"]):
        for day in ("2026-12-10", "2026-12-11"):
            assert request(instance, "/api/update", "POST")[0] == 202
            instance.manager.wait(5)
            assert status(instance)["end"] == day
    assert [call.args[1:] for call in runner.call_args_list] == [
        ("2010-01-01", "2026-12-10"), ("2010-01-01", "2026-12-11")]


def test_explicit_dates_are_fixed(local):
    instance, runner = local(start="2020-01-01", end="2026-12-01")
    with patch.object(module, "today_shanghai", side_effect=AssertionError("Must not read clock")):
        for _ in range(2):
            assert request(instance, "/api/update", "POST")[0] == 202
            instance.manager.wait(5)
    assert all(call.args[1:] == ("2020-01-01", "2026-12-01") for call in runner.call_args_list)


def test_exception_unlocks_and_preserves_last_error(local):
    runner = Mock(side_effect=[RuntimeError("D:/secret/raw/path token=secret"), result()])
    instance, _ = local(runner)
    assert request(instance, "/api/update", "POST")[0] == 202
    instance.manager.wait(5)
    failed = status(instance)
    assert failed["state"] == "failed" and not failed["running"]
    assert failed["last_error"] and failed["completed_at"]
    assert "secret" not in json.dumps(failed) and "Traceback" not in json.dumps(failed)
    assert request(instance, "/api/update", "POST")[0] == 202
    instance.manager.wait(5)
    succeeded = status(instance)
    assert succeeded["state"] == "succeeded"
    assert succeeded["last_error"] == failed["last_error"]
    assert succeeded["last_completion"]["state"] == "succeeded"


def test_worker_start_failure_unlocks(local):
    instance, runner = local()
    with patch.object(threading.Thread, "start", side_effect=RuntimeError("private path")):
        with pytest.raises(RuntimeError):
            instance.manager.start_update()
    instance.manager.wait(5)
    assert status(instance)["state"] == "failed"
    assert request(instance, "/api/update", "POST")[0] == 202
    instance.manager.wait(5)
    assert status(instance)["state"] == "succeeded"
    runner.assert_called_once()


def test_previous_completion_survives_next_running_update(local):
    entered, release = threading.Event(), threading.Event()

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return result()

    runner = Mock(side_effect=[RuntimeError("private"), result()])
    instance, _ = local(runner)
    instance.manager.start_update()
    instance.manager.wait(5)
    previous = status(instance)
    runner.side_effect = blocked
    try:
        instance.manager.start_update()
        assert entered.wait(5)
        current = status(instance)
        assert current["last_completion"] == previous["last_completion"]
        assert current["last_error"] == previous["last_error"]
        current["last_completion"]["summary"]["mutated"] = True
        assert "mutated" not in status(instance)["last_completion"]["summary"]
    finally:
        release.set()
        instance.manager.wait(5)


def test_default_runner_import_is_lazy(tmp_path):
    fake_application = ModuleType("pork_research.application")
    refresh = Mock(return_value=result())
    fake_application.refresh = refresh
    with patch.dict("sys.modules", {"pork_research.application": fake_application}):
        instance = module.create_server({"report_dir": tmp_path, "start": "2010-01-01"}, port=0)
        try:
            refresh.assert_not_called()
            instance.manager.start_update()
            instance.manager.wait(5)
            refresh.assert_called_once()
            assert instance.manager.status()["state"] == "succeeded"
        finally:
            instance.server_close()


def test_today_uses_shanghai_not_host_timezone():
    with patch.object(module, "datetime") as clock:
        clock.now.return_value.date.return_value.isoformat.return_value = "2026-12-11"
        assert module.today_shanghai() == "2026-12-11"
        zone = clock.now.call_args.args[0]
        assert zone.utcoffset(None).total_seconds() == 8 * 60 * 60


@pytest.mark.parametrize("all_failed,expected", [(False, "partial"), (True, "failed")])
def test_series_failures_reported(local, all_failed, expected):
    rows = [{"key": "corn", "status": "cached_after_failure", "error": "D:/private/error"}]
    if not all_failed:
        rows.append({"key": "soymeal", "status": "fetched", "error": "", "new_or_revised": 2})
    instance, _ = local(Mock(return_value=result(*rows)))
    request(instance, "/api/update", "POST")
    instance.manager.wait(5)
    done = status(instance)
    assert done["state"] == expected
    assert done["summary"]["failed_series"] == 1
    assert done["failed_series"][0]["key"] == "corn"
    assert done["last_error"] and "D:/private" not in json.dumps(done)


@pytest.mark.parametrize("headers,body,expected", [
    ({"Origin": None}, "{}", 403),
    ({"Origin": "null"}, "{}", 403),
    ({"Origin": "http://evil.example"}, "{}", 403),
    ({"Origin": "http://127.0.0.1:1"}, "{}", 403),
    ({"X-Update-Token": None}, "{}", 403),
    ({"X-Update-Token": "wrong"}, "{}", 403),
    ({"Host": "evil.example"}, "{}", 403),
    ({"Host": "localhost:8765"}, "{}", 403),
    ({"Content-Type": "text/plain"}, "{}", 415),
    ({"Content-Type": None}, "{}", 415),
    ({}, "[]", 400), ({}, "null", 400), ({}, '"string"', 400),
    ({}, "{", 400), ({}, " ", 400),
    ({}, "[" * module.MAX_BODY, 400), ({}, b"\xff", 400),
    ({}, '{"start":"2020-01-01"}', 400),
    ({}, '{"end":"2099-01-01"}', 400),
    ({}, '{"config":{},"path":"D:/private"}', 400),
    ({}, " " * (module.MAX_BODY + 1), 413),
    ({"Content-Length": "-1"}, "{}", 400),
    ({"Content-Length": "no"}, "{}", 400),
    ({"Transfer-Encoding": "chunked"}, "{}", 400),
])
def test_rejected_updates_never_run(local, headers, body, expected):
    instance, runner = local()
    assert request(instance, "/api/update", "POST", body, headers)[0] == expected
    runner.assert_not_called()
    assert status(instance)["state"] == "idle"


@pytest.mark.parametrize("path", ["/../config.json", "/%2e%2e/config.json", "/config.json",
                                  "/raw/anything", "/dashboard.html?path=x", "/api/update"])
def test_unknown_gets_and_traversal(local, path):
    instance, runner = local()
    assert request(instance, path)[0] == 404
    runner.assert_not_called()


def test_status_host_origin_unknown_post_and_no_cors(local):
    instance, runner = local()
    assert request(instance, headers={"Host": "evil.example"})[0] == 403
    assert request(instance, headers={"Origin": "http://evil.example"})[0] == 403
    assert request(instance, headers={"Origin": instance.origin})[0] == 200
    assert request(instance, "/missing", "POST")[0] == 404
    assert request(instance, "/api/update", "OPTIONS")[0] == 405
    runner.assert_not_called()


def test_duplicate_security_headers_and_missing_length(local):
    instance, runner = local()
    for duplicate in ("Host", "Origin", "X-Update-Token", "Content-Length", "Content-Type"):
        connection = HTTPConnection("127.0.0.1", instance.server_port, timeout=5)
        try:
            connection.putrequest("POST", "/api/update", skip_host=True)
            headers = {"Host": instance.expected_host, "Origin": instance.origin,
                       "X-Update-Token": instance.token, "Content-Type": "application/json",
                       "Content-Length": "2"}
            for name, value in headers.items():
                connection.putheader(name, value)
                if name == duplicate:
                    connection.putheader(name, value)
            connection.endheaders(b"{}")
            response = connection.getresponse()
            assert response.status in {400, 403, 415}
            response.read()
        finally:
            connection.close()
    connection = HTTPConnection("127.0.0.1", instance.server_port, timeout=5)
    try:
        connection.putrequest("POST", "/api/update")
        for name, value in {"Origin": instance.origin, "X-Update-Token": instance.token,
                            "Content-Type": "application/json"}.items():
            connection.putheader(name, value)
        connection.endheaders()
        assert connection.getresponse().status == 400
    finally:
        connection.close()
    runner.assert_not_called()