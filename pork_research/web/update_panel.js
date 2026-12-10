(function () {
  "use strict";

  const button = document.getElementById("update-data");
  const status = document.getElementById("update-status");
  if (!button || !status) return;
  const panel = document.getElementById("update-panel");
  const reload = document.getElementById("reload-report");
  const history = document.getElementById("update-last-attempt");
  const details = document.getElementById("update-series-details");
  const seriesList = document.getElementById("update-series-history");
  const config = window.PORK_UPDATE;
  const local = window.location.protocol === "http:" &&
    window.location.hostname === "127.0.0.1" &&
    config && typeof config.token === "string" && config.token.length > 0;
  const terminalStates = ["succeeded", "partial", "failed"];
  const stages = { fetch: "采集", merge: "合并", export: "导出", report: "生成报告" };
  let persisted = null;
  let inFlight = false;
  let timer = null;
  let running = false;
  let forbidden = false;
  let observedRun = false;
  let modelRunning = false;

  function object(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value);
  }

  function text(value, fallback) {
    return typeof value === "string" || typeof value === "number" ? String(value) : fallback;
  }

  function count(value) {
    return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : 0;
  }

  function failures(data) {
    const rows = Array.isArray(data.failed_series) ? data.failed_series :
      (Array.isArray(data.series) ? data.series.filter(function (row) {
        return object(row) && ["failed", "cached_after_failure", "error"].includes(row.status);
      }) : []);
    return rows.filter(object).map(function (row) { return text(row.key, "未知序列"); });
  }

  function counts(data) {
    const summary = object(data.summary) ? data.summary : {};
    const keys = failures(data);
    const failed = Math.max(count(summary.failed_series), keys.length);
    return "新增 " + count(summary.new_rows) + " 条 · 修订 " + count(summary.revised_rows) +
      " 条 · 撤回 " + count(summary.retracted_rows) + " 条 · 新增或修订 " +
      count(summary.new_or_revised) + " 条 · 失败 " + failed + " 个序列" +
      (keys.length ? "；失败序列：" + keys.join("、") : "");
  }

  function renderHistory(data, label) {
    if (!object(data)) {
      if (history) history.textContent = "上次持久化更新尝试：暂无记录；这不代表数据已是最新。";
      return;
    }
    if (history) history.textContent = label + "：" + text(data.completed_at, "完成时间未知") +
      "；目标截止日期 " + text(data.end, "未知") + "；" + counts(data) +
      "。此为历史记录，不代表本次已检查或已是最新。";
    const rows = Array.isArray(data.series) ? data.series.filter(object) : [];
    if (seriesList) {
      seriesList.textContent = "";
      rows.forEach(function (row) {
        const item = document.createElement("li");
        item.textContent = text(row.key, "未知序列") + " · 状态 " + text(row.status, "未知") +
          " · 最后数据日期 " + text(row.last, "未知") + "（非采集时间）";
        seriesList.appendChild(item);
      });
    }
    if (details) details.hidden = rows.length === 0;
  }

  function message(value, state) {
    status.textContent = value;
    if (panel) panel.dataset.state = state;
  }

  function controls() {
    button.disabled = !local || inFlight || running || forbidden || modelRunning;
    button.textContent = "检查并更新";
    if (panel) panel.setAttribute("aria-busy", running || inFlight ? "true" : "false");
    window.dispatchEvent(new CustomEvent("pork:update-busy", { detail: running || inFlight }));
  }

  function stopPolling() {
    if (timer !== null) window.clearTimeout(timer);
    timer = null;
  }

  function render(data) {
    if (!object(data) || !["idle", "running"].concat(terminalStates).includes(data.state)) {
      throw new Error("Invalid status");
    }
    running = data.running === true || data.state === "running";
    if (!persisted && object(data.last_completion)) {
      renderHistory(data.last_completion, "上次已完成尝试（服务记录，非本次检查）");
    }
    if (running) {
      observedRun = true;
      const progress = object(data.progress) ? data.progress : {};
      let detail = stages[progress.stage] || "准备更新";
      if (progress.key) detail += " · " + text(progress.key, "");
      if (typeof progress.total === "number" && progress.total > 0) {
        detail += " · " + count(progress.completed) + "/" + count(progress.total);
      }
      message("本地服务正在更新：" + detail + "。目标截止日期 " + text(data.end, "待确定") +
        "；完成前请勿重复提交。当前图表暂不刷新。", "running");
      return;
    }
    if (data.state === "idle") {
      if (object(data.last_completion)) {
        renderCompletion(data.last_completion, "本地服务最近一次更新");
      } else {
        message("本地服务已连接；尚未进行本次数据检查。点击“检查并更新”才会开始采集。", "idle");
      }
      return;
    }
    renderCompletion(data, observedRun ? "本地服务本次更新" : "本地服务最近一次更新");
  }

  function renderCompletion(data, label) {
    const summary = object(data.summary) ? data.summary : {};
    const failed = Math.max(count(summary.failed_series), failures(data).length);
    const state = data.state === "succeeded" && failed > 0 ? "partial" : data.state;
    let result;
    if (state === "succeeded") {
      const changed = count(summary.new_or_revised) + count(summary.new_rows) + count(summary.revised_rows);
      result = changed === 0 ? "未发现新增或修订" : "更新成功";
    } else if (state === "partial") {
      result = "部分完成，存在失败序列；不能据此认定没有变更，可重试";
    } else {
      result = "更新失败，可点击“检查并更新”重试";
    }
    message(label + "：" + result + "。\n" + counts(data) +
      "。完成时间 " + text(data.completed_at, "未知") + "；目标截止日期 " + text(data.end, "未知") +
      "。\n当前图表尚未刷新；可手动刷新查看已生成的报告，若未生成则仍为原报告。", state || "failed");
    if (reload) reload.hidden = false;
  }

  async function request(update) {
    if (!local || forbidden || inFlight || (update && running)) return;
    stopPolling();
    inFlight = true;
    controls();
    if (update) message("正在提交更新请求；当前图表及工作台设置保持不变。", "running");
    try {
      const options = { method: update ? "POST" : "GET", cache: "no-store", credentials: "same-origin" };
      if (update) {
        options.headers = { "X-Update-Token": config.token, "Content-Type": "application/json" };
        options.body = "{}";
      }
      const response = await window.fetch(update ? "/api/update" : "/api/status", options);
      if (response.status === 403) {
        forbidden = true;
        running = false;
        message("更新授权已失效（403）。请刷新页面以获取新的令牌，再检查并更新；刷新可能重置未保存的工作台设置。", "unavailable");
        if (reload) reload.hidden = false;
        return;
      }
      if (!response.ok && !(update && response.status === 409)) throw new Error("Service unavailable");
      const data = await response.json();
      // A busy/accepted response is a running job even if its snapshot is minimal.
      if (update && [202, 409].includes(response.status) && object(data) && !data.state) {
        data.state = "running";
        data.running = true;
      }
      render(data);
    } catch (_) {
      running = false;
      message("本地更新服务不可用或连接已中断，更新结果尚无法确认。已停止后台查询；恢复服务后可点击“检查并更新”重试（若任务仍在运行，将继续显示进度）。离线图表仍可使用。", "unavailable");
    } finally {
      inFlight = false;
      controls();
      if (running && !forbidden) {
        timer = window.setTimeout(function () { timer = null; request(false); }, 1000);
      }
    }
  }

  const historyNode = document.getElementById("update-history");
  if (historyNode) {
    try {
      const parsed = JSON.parse(historyNode.textContent);
      persisted = object(parsed) ? parsed : null;
    } catch (_) { persisted = null; }
  }
  renderHistory(persisted, "上次持久化更新尝试（非本次检查）");
  if (reload) reload.addEventListener("click", function () { window.location.reload(); });
  button.addEventListener("click", function () { request(true); });
  window.addEventListener("pork:model-busy", function (event) {
    modelRunning = event.detail === true;
    button.disabled = !local || inFlight || running || forbidden || modelRunning;
  });
  controls();
  if (!local) {
    message("离线浏览模式，不连接本地更新服务。双击项目根目录“启动看板.cmd”，或运行VS Code任务“猪周期：启动更新看板”。所有离线图表与分析功能仍可使用。", "idle");
    return;
  }
  message("正在读取本地服务状态（不会自动采集数据）…", "idle");
  request(false);
}());