"""Loopback-only report server; collection happens only after an authenticated POST.

No CLI, browser launching, file browser, or collection is performed at import/startup.
Progress deliberately exposes only identifiers and counters, never provider messages,
exception text, manifests, filesystem paths, or configuration.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import threading
from typing import Callable
from urllib.parse import parse_qs, urlsplit


BOOTSTRAP = "<!--LOCAL_UPDATE_BOOTSTRAP-->"
MAX_BODY = 1024
MAX_MODEL_BODY = 8192
_SHANGHAI = timezone(timedelta(hours=8), "Asia/Shanghai")
_COUNTS = ("new_or_revised", "new_rows", "revised_rows", "retracted_rows")
_FALLBACK = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>本地研究报告</title><!--LOCAL_UPDATE_BOOTSTRAP--></head><body>
<h1>报告尚未生成</h1><p>本地服务已就绪。尚未发起网络采集；请通过更新界面显式更新后刷新此页。</p>
</body></html>"""


def today_shanghai() -> str:
    """Return today's Shanghai calendar date (evaluated separately on each click)."""
    return datetime.now(_SHANGHAI).date().isoformat()


def _now() -> str:
    return datetime.now(_SHANGHAI).isoformat()


def _identifier(value: object) -> str:
    text = str(value)
    return text if re.fullmatch(r"[A-Za-z0-9_-]{1,80}", text) else "unknown"


def _counts(row: dict) -> dict:
    return {key: value for key in _COUNTS
            if isinstance(value := row.get(key), int) and not isinstance(value, bool)
            and value >= 0}


def _summarize(manifest: dict) -> tuple[str, dict, list]:
    rows = manifest["series"]
    failed = []
    summary = {"total_series": len(rows), "succeeded_series": 0,
               "failed_series": 0, "new_or_revised": 0}
    for row in rows:
        for key, value in _counts(row).items():
            summary[key] = summary.get(key, 0) + value
        if row.get("error") or row.get("status") in {"failed", "cached_after_failure", "error"}:
            # Upstream error messages may contain paths, credentials, or raw responses.
            failed.append({"key": _identifier(row["key"]),
                           "status": _identifier(row.get("status", "failed")),
                           "error": "Series update failed."})
    summary["failed_series"] = len(failed)
    summary["succeeded_series"] = len(rows) - len(failed)
    state = ("partial" if len(failed) < len(rows) else "failed") if failed else "succeeded"
    return state, summary, failed


class UpdateManager:
    """Serialize updates and return detached, JSON-safe status snapshots.

    start_update() returns the accepted running snapshot, or None when busy.
    wait() is useful for orderly callers/tests, but HTTP never waits for collection.
    last_error and last_completion survive subsequent starts and progress events.
    """

    def __init__(self, config: dict, start=None, end=None, runner: Callable | None = None):
        self._config = deepcopy(config)
        self._start = start if start is not None else config["start"]
        self._end = end
        self._runner = runner
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._generation = 0
        self._status = {
            "state": "idle", "running": False, "start": self._start, "end": end,
            "started_at": None, "completed_at": None, "progress": {},
            "summary": {}, "failed_series": [], "last_error": None,
            "last_completion": None, "report": "/dashboard.html",
        }

    def status(self) -> dict:
        with self._lock:
            return deepcopy(self._status)

    def start_update(self) -> dict | None:
        with self._lock:
            if self._status["running"]:
                return None
            end = self._end if self._end is not None else today_shanghai()
            self._generation += 1
            generation = self._generation
            self._status.update(state="running", running=True, end=end,
                                started_at=_now(), completed_at=None, progress={},
                                summary={}, failed_series=[])
            accepted = deepcopy(self._status)
            self._thread = threading.Thread(target=self._run, args=(generation, end),
                                            name="pork-update", daemon=True)
            try:
                self._thread.start()
            except Exception:
                self._thread = None
                self._finish("failed", {}, [], "Could not start update worker.")
                raise
            return accepted

    def wait(self, timeout: float | None = None) -> None:
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _progress(self, generation: int, event: dict) -> None:
        if not isinstance(event, dict):
            return
        safe = {key: _identifier(event[key]) for key in ("event", "stage", "key", "status")
                if key in event}
        safe.update(_counts(event))
        for key in ("completed", "total"):
            value = event.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                safe[key] = value
        with self._lock:
            if self._status["running"] and generation == self._generation:
                self._status["progress"] = safe

    def _finish(self, state: str, summary: dict, failed: list, error: str | None) -> None:
        # Caller holds the lock.
        completed_at = _now()
        completion = {"state": state, "start": self._start, "end": self._status["end"],
                      "started_at": self._status["started_at"],
                      "completed_at": completed_at, "summary": summary,
                      "failed_series": failed, "error": error}
        self._status.update(state=state, running=False, completed_at=completed_at,
                            summary=summary, failed_series=failed,
                            last_completion=completion)
        if error is not None:
            self._status["last_error"] = error

    def _run(self, generation: int, end: str) -> None:
        try:
            runner = self._runner
            if runner is None:
                from .application import refresh

                runner = refresh
            result = runner(deepcopy(self._config), self._start, end, update=True,
                            progress=lambda event: self._progress(generation, event))
            state, summary, failed = _summarize(result["manifest"])
            error = "One or more series failed to update." if failed else None
        except Exception:
            # Do not publish exception messages or tracebacks to the browser.
            state, summary, failed, error = "failed", {}, [], "Update failed. Please retry."
        with self._lock:
            self._finish(state, summary, failed, error)


class _LocalServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, config, start, end, port, runner, model_manager=None):
        from .modeling import ModelManager

        self.manager = UpdateManager(config, start, end, runner)
        self.models = model_manager or ModelManager(config)
        self.operation_gate = threading.Lock()
        self.report_path = Path(config["report_dir"]) / "dashboard.html"
        self.token = secrets.token_urlsafe(32)
        super().__init__(("127.0.0.1", port), _Handler)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.expected_host = f"127.0.0.1:{self.server_port}"


class _Handler(BaseHTTPRequestHandler):
    server: _LocalServer

    def setup(self):
        super().setup()
        self.connection.settimeout(5)

    def log_message(self, format, *args):
        # In particular, never log caller-controlled request targets or headers.
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def _reply(self, code: int, value, html: bool = False):
        if code >= 400 and self.command == "POST" and not getattr(self, "_body_read", False):
            # Closing a Windows socket with an unread body can discard the error
            # response. Discard only a bounded, already arriving chunk; never trust
            # an unauthenticated Content-Length or wait indefinitely for its body.
            self.connection.settimeout(0.1)
            try:
                self.rfile.read1(MAX_BODY + 1)
            except OSError:
                pass
            finally:
                self.connection.settimeout(5)
        body = (value if html else json.dumps(value, ensure_ascii=True)).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8" if html
                         else "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _single(self, name: str) -> str | None:
        values = self.headers.get_all(name, [])
        return values[0] if len(values) == 1 else None

    def _allowed(self, post: bool = False) -> bool:
        origins = self.headers.get_all("Origin", [])
        if (self._single("Host") != self.server.expected_host
                or (origins and self._single("Origin") != self.server.origin)
                or (post and self._single("Origin") != self.server.origin)):
            self._reply(403, {"error": "Local same-origin access required."})
            return False
        return True

    def do_GET(self):
        if not self._allowed():
            return
        if self.path == "/api/status":
            self._reply(200, self.server.manager.status())
        elif self.path.startswith("/api/model/"):
            try:
                from .modeling import ModelInputError

                if self.path == "/api/model/catalog":
                    result = {"series": self.server.models.catalog(), "today": today_shanghai()}
                elif self.path == "/api/model/models":
                    result = {"models": self.server.models.models()}
                elif self.path == "/api/model/status":
                    result = {**self.server.models.status(), "update_running": self.server.manager.status()["running"]}
                elif urlsplit(self.path).path == "/api/model/details":
                    query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
                    if set(query) != {"id"} or len(query["id"]) != 1:
                        raise ModelInputError("请选择一个有效模型")
                    result = self.server.models.details(query["id"][0])
                elif urlsplit(self.path).path == "/api/model/period":
                    query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
                    if set(query) != {"id", "start", "end"} or any(len(values) != 1 for values in query.values()):
                        raise ModelInputError("请选择模型和有效的开始、结束日期")
                    result = self.server.models.period_backtest(query["id"][0], query["start"][0], query["end"][0])
                else:
                    self._reply(404, {"error": "Not found."})
                    return
                self._reply(200, result)
            except ModelInputError as exc:
                self._reply(400, {"error": str(exc)})
            except Exception:
                self._reply(503, {"error": "模型列表或数据暂不可用，请稍后刷新。"})
        elif self.path in {"/", "/dashboard.html"}:
            try:
                page = self.server.report_path.read_text(encoding="utf-8-sig")
            except FileNotFoundError:
                page = _FALLBACK
            except (OSError, UnicodeError):
                self._reply(503, {"error": "Report temporarily unavailable."})
                return
            payload = json.dumps({"token": self.server.token}, ensure_ascii=True)
            payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            script = f"<script>window.PORK_UPDATE={payload};</script>"
            page = page.replace(BOOTSTRAP, script) if BOOTSTRAP in page else script + page
            from .interactive import live_model_panel

            page = live_model_panel(page)
            self._reply(200, page, html=True)
        else:
            self._reply(404, {"error": "Not found."})

    def do_POST(self):
        if not self._allowed(post=True):
            return
        operations = {"/api/model/train": "train", "/api/model/predict": "predict", "/api/model/cycle": "cycle"}
        operation = operations.get(self.path)
        is_model = operation is not None
        if self.path != "/api/update" and not is_model:
            self._reply(404, {"error": "Not found."})
            return
        supplied = self._single("X-Update-Token") or ""
        if not secrets.compare_digest(supplied.encode("utf-8"), self.server.token.encode("utf-8")):
            self._reply(403, {"error": "Invalid update token."})
            return
        content_type = self._single("Content-Type") or ""
        if content_type.split(";", 1)[0].strip().lower() != "application/json":
            self._reply(415, {"error": "application/json required."})
            return
        length = self._single("Content-Length")
        if self.headers.get_all("Transfer-Encoding") or length is None or not re.fullmatch(r"[0-9]{1,8}", length):
            self._reply(400, {"error": "A single bounded Content-Length is required."})
            return
        if int(length) > (MAX_MODEL_BODY if is_model else MAX_BODY):
            self._reply(413, {"error": "Request body too large."})
            return
        try:
            self._body_read = True
            body = self.rfile.read(int(length))
            if len(body) != int(length):
                raise ValueError("Incomplete body")
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict) or (not is_model and data):
                raise ValueError("Only an empty object is permitted")
        except (ValueError, OSError, RecursionError):
            self._reply(400, {"error": "Invalid JSON object." if is_model else "Only an empty JSON object is accepted."})
            return
        if is_model:
            from .modeling import ModelInputError

            try:
                prepared = self.server.models.prepare(operation, data, today_shanghai())
                with self.server.operation_gate:
                    if self.server.manager.status()["running"] or self.server.models.status()["running"]:
                        self._reply(409, {"error": "更新或模型任务正在进行，请等待完成。"})
                        return
                    state = self.server.models.start(operation, prepared)
                self._reply(202 if state else 409, state or {"error": "模型任务已在运行。"})
            except ModelInputError as exc:
                self._reply(400, {"error": str(exc)})
            except Exception:
                self._reply(503, {"error": "模型任务暂不可用，请稍后重试。"})
            return
        try:
            with self.server.operation_gate:
                if self.server.models.status()["running"]:
                    self._reply(409, {"error": "模型任务正在进行，完成后再更新数据。"})
                    return
                state = self.server.manager.start_update()
        except Exception:
            self._reply(503, {"error": "Update worker unavailable."})
            return
        self._reply(202 if state is not None else 409,
                    state if state is not None else {"error": "Update already running.",
                                                     **self.server.manager.status()})

    def do_OPTIONS(self):
        self._reply(405, {"error": "Method not allowed."})


def create_server(config: dict, start=None, end=None, port: int = 8765,
                  runner: Callable | None = None, model_manager=None) -> _LocalServer:
    """Create (but do not start) a server bound exclusively to 127.0.0.1.

    config contains resolved report_dir and configured start. runner follows
    application.refresh(config, start, end, *, update=True, progress=None).
    port=0 requests an ephemeral port; the token/Origin use the actual bound port.
    """
    return _LocalServer(config, start, end, port, runner, model_manager=model_manager)