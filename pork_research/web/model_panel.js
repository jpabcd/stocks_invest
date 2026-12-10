(function () {
  "use strict";
  const panel = document.getElementById("dca-panel");
  if (!panel) return;
  const el = (id) => document.getElementById("dca-" + id);
  const session = window.PORK_UPDATE;
  const local = location.protocol === "http:" && location.hostname === "127.0.0.1" && session && session.token;
  let candidates = [], models = [], selected = new Map(), busy = false, updateBusy = false, submitting = false;
  let forbidden = false, timer = null, details = null, lastCompletion = null;
  let baseEdited = false;
  const labels = { policy: "年化优化·渐进定投", catboost: "CatBoost辅助", ridge: "Ridge辅助", fixed_dca: "固定定投" };
  const currency = (v) => Number.isFinite(v) ? Number(v).toLocaleString("zh-CN", {minimumFractionDigits: 2, maximumFractionDigits: 2}) : "—";
  const percent = (v) => Number.isFinite(v) ? (v * 100).toFixed(2) + "%" : "—";
  const frequencies = {daily: "每日", weekly: "每周", monthly: "每月"};
  const reasonNames = {within_deadband: "落在再平衡死区内，暂停交易", no_assets: "账户无资金", no_cash: "无可用现金", no_holdings: "无可卖持仓", at_target: "已到目标仓位", target_buy: "低于目标，分批买入", target_sell: "高于目标，分批卖出", dca_buy: "持续定投，按偏差调节买入", dca_sell: "明显超配，分批卖出", max_weight_limit: "触及最大仓位，停止加仓", dca_balance: "定投与调节项抵消", unavailable: "历史原因无法可靠复原"};

  function status(text, state) { el("status").textContent = text; el("status").dataset.state = state || "idle"; }
  function controls() {
    el("train").disabled = !local || busy || submitting || updateBusy || forbidden;
    el("predict").disabled = !local || busy || submitting || updateBusy || forbidden || !el("model").value;
    el("refresh").disabled = !local || busy || submitting || forbidden;
    panel.setAttribute("aria-busy", busy || submitting ? "true" : "false");
    window.dispatchEvent(new CustomEvent("pork:model-busy", {detail: busy || submitting}));
  }
  async function api(path, body) {
    const options = {cache: "no-store", credentials: "same-origin"};
    if (body !== undefined) {
      options.method = "POST";
      options.headers = {"Content-Type": "application/json", "X-Update-Token": session.token};
      options.body = JSON.stringify(body);
    }
    const response = await fetch("/api/model/" + path, options);
    const data = await response.json();
    if (response.status === 403) { forbidden = true; throw new Error("授权已失效，请刷新页面后重试。"); }
    if (!response.ok) throw new Error(data.error || "模型服务暂不可用");
    return data;
  }
  function persist() {
    try { localStorage.setItem("pork-dca-selection-v1", JSON.stringify(Array.from(selected.values()))); } catch (_) { /* storage optional */ }
  }
  function selectedLabel() {
    el("selected").textContent = "已选择 " + selected.size + " 条" + (selected.size ? " · 仅选中数据参与训练" : " · 仅目标价格基线");
  }
  function renderCandidates() {
    const body = el("series"); body.textContent = "";
    const search = el("filter").value.trim().toLowerCase();
    candidates.filter((row) => row.key !== "livestock" && (row.key + row.name).toLowerCase().includes(search)).forEach((row) => {
      const tr = document.createElement("tr"); tr.dataset.disabled = String(!row.enabled);
      const td = document.createElement("td"), label = document.createElement("label"), check = document.createElement("input");
      check.type = "checkbox"; check.checked = selected.has(row.key); check.disabled = !row.enabled;
      check.setAttribute("aria-label", "选用 " + row.name); check.dataset.key = row.key;
      const title = document.createElement("span"); title.textContent = row.name;
      label.append(check, title); td.appendChild(label);
      const meta = document.createElement("small"); meta.textContent = row.key + " · " + row.rows + "条 · " + (row.reason || row.unit); td.appendChild(meta); tr.appendChild(td);
      const dates = document.createElement("td"); dates.textContent = (row.first || "—") + " → " + (row.last || "—"); tr.appendChild(dates);
      const lagInputs = {};
      ["lag_days", "max_age_days"].forEach((key) => {
        const cell = document.createElement("td"), input = document.createElement("input");
        input.type = "number"; input.min = "0"; input.max = "180"; input.step = "1";
        input.value = String(selected.has(row.key) ? selected.get(row.key)[key] : row[key]);
        input.disabled = !row.enabled; input.setAttribute("aria-label", row.name + (key === "lag_days" ? "发布延迟" : "有效期"));
        input.addEventListener("change", () => { if (selected.has(row.key)) { selected.get(row.key)[key] = Number(input.value); persist(); } });
        lagInputs[key] = input; cell.appendChild(input); tr.appendChild(cell);
      });
      check.addEventListener("change", () => {
        if (check.checked) selected.set(row.key, {key: row.key, lag_days: Number(lagInputs.lag_days.value), max_age_days: Number(lagInputs.max_age_days.value)});
        else selected.delete(row.key);
        selectedLabel(); persist();
      });
      body.appendChild(tr);
    });
    selectedLabel();
  }
  function drawChart() {
    if (!details || !window.Plotly) return;
    const kind = el("chart-kind").value;
    const colors = ["#20d7b5", "#77a8ff", "#d39bff", "#ffca73"];
    const traces = details.curves.map((curve, i) => ({x: curve.dates, y: curve[kind], name: labels[curve.key], mode: "lines", line: {color: colors[i], width: 2}}));
    window.Plotly.react(el("chart"), traces, {paper_bgcolor: "#101b2e", plot_bgcolor: "#101b2e", font: {color: "#b8cce4"},
      margin: {l: 65, r: 20, t: 25, b: 55}, height: 365, hovermode: "x unified",
      xaxis: {type: "date", gridcolor: "#24364d"}, yaxis: {title: {text: {wealth: "总资产 / 元", profit: "累计收益 / 元", unit_nav: "剔除入金影响的净值"}[kind]}, gridcolor: "#24364d", zerolinecolor: "#9baec8"},
      legend: {orientation: "h", y: -0.2}}, {responsive: true, displaylogo: false});
  }
  function drawFunding() {
    const history = details && details.account_history;
    el("export-cash").disabled = !history;
    if (!history || !window.Plotly) return;
    const buckets = new Map(), frequency = el("cash-frequency").value;
    history.date.forEach((date, i) => {
      let key = date;
      if (frequency === "monthly") key = date.slice(0, 7) + "-01";
      else if (frequency === "weekly") {
        const monday = new Date(date + "T00:00:00Z");
        monday.setUTCDate(monday.getUTCDate() - (monday.getUTCDay() + 6) % 7);
        key = monday.toISOString().slice(0, 10);
      }
      if (!buckets.has(key)) buckets.set(key, {injection: 0, buy: 0, sell: 0});
      const row = buckets.get(key);
      row.injection += history.injection[i]; row.buy += Math.max(0, history.amount[i]); row.sell += Math.min(0, history.amount[i]);
    });
    const dates = Array.from(buckets.keys()), rows = Array.from(buckets.values());
    const layout = (title) => ({paper_bgcolor: "#101b2e", plot_bgcolor: "#101b2e", font: {color: "#b8cce4"},
      margin: {l: 75, r: 20, t: 40, b: 60}, height: 320, title: {text: title, font: {size: 14}}, hovermode: "x unified",
      xaxis: {type: "date", gridcolor: "#24364d"}, yaxis: {title: {text: "金额 / 元"}, gridcolor: "#24364d", zerolinecolor: "#9baec8"}, legend: {orientation: "h", y: -0.25}});
    const traces = [["injection", "新增本金（入金）", "#77a8ff"], ["buy", "实际买入", "#20d7b5"], ["sell", "实际卖出（负值）", "#ffca73"]]
      .map(([key, name, color]) => ({x: dates, y: rows.map((r) => r[key]), name: name, type: "bar", marker: {color: color}}));
    window.Plotly.react(el("daily-chart"), traces, {...layout(frequencies[frequency] + "资金投入与买卖 · " + labels[history.strategy]), barmode: "group"}, {responsive: true, displaylogo: false});
    const cumulative = [["contributions", "累计本金（含期初）", "#77a8ff"], ["cumulative_buy", "累计实际买入", "#20d7b5"], ["cumulative_sell", "累计实际卖出", "#ffca73"]]
      .map(([key, name, color]) => ({x: history.date, y: history[key], name: name, mode: "lines", line: {color: color, width: 2}}));
    window.Plotly.react(el("capital-chart"), cumulative, layout("累计本金与买卖 · 卖出回款不计作新本金"), {responsive: true, displaylogo: false});
  }
  function exportCash() {
    const h = details && details.account_history;
    if (!h) return;
    const fields = ["date", "injection", "contributions", "amount", "cumulative_buy", "cumulative_sell", "profit", "wealth", "cash", "equity", "fee"];
    const headers = ["日期", "当日新增本金", "累计本金含期初", "当日买卖额正买负卖", "累计买入", "累计卖出", "累计收益", "账户总资产", "现金", "持仓市值", "当日手续费"];
    const lines = [headers.join(","), ...h.date.map((_, i) => fields.map((key) => h[key][i]).join(","))];
    const url = URL.createObjectURL(new Blob(["\ufeff" + lines.join("\r\n")], {type: "text/csv;charset=utf-8"}));
    const link = document.createElement("a"); link.href = url; link.download = "dca-cash-" + details.id + ".csv";
    document.body.appendChild(link); link.click(); link.remove(); window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function renderDetails(value) {
    details = value; el("evaluation").hidden = false;
    el("model-info").textContent = "训练截止 " + value.as_of + " · " + value.train_samples + "个成熟训练周 · " +
      frequencies[value.frequency] + "执行 · " + (value.execution.base_period === "trading_day" ? "每日base " : "旧版每执行期base ") + currency(value.base) + "元 · " + (value.training_objective === "maximize_xirr" ?
        (value.policy_status === "optimized" ? "XIRR年化优化策略" : "历史不足，当前为中性分批基线，未完成年化优化") : "旧版RMSE模型：需重训以启用年化优化与渐进金额") +
      " · 执行逻辑：" + (value.execution.execution_mode === "continuous_dca" ? "持续定投＋信号调节" : "目标仓位再平衡（可能长期停投）") +
      " · 冻结参考：" + (value.references.join("、") || "无（仅目标自身；未使用猪价/猪粮比低位信息）") + "。左侧修改不会改变旧模型。";
    if (!baseEdited) el("base").value = String(value.base);
    el("metrics").textContent = "";
    Object.keys(labels).forEach((key) => {
      const m = value.metrics[key];
      if (!m) return;
      const tr = document.createElement("tr");
      [labels[key], percent(m.xirr), percent(m.annualized_twr), currency(m.contributions), currency(m.final_wealth), currency(m.profit), percent(m.max_drawdown_flow_adjusted), currency(m.fees), percent(m.weekly_prediction_rmse)]
        .forEach((text) => { const td = document.createElement("td"); td.textContent = text; tr.appendChild(td); });
      if (m.annualization_note) tr.title = m.annualization_note;
      el("metrics").appendChild(tr);
    });
    el("account-kpis").textContent = "";
    const h = value.account_history;
    if (h) {
      const last = h.date.length - 1;
      [["累计本金", h.contributions[last]], ["累计实际买入", h.cumulative_buy[last]], ["累计实际卖出", h.cumulative_sell[last]], ["累计收益（含浮盈亏）", h.profit[last]]]
        .forEach(([name, amount]) => { const card = document.createElement("div"), strong = document.createElement("strong"); card.className = "dca-kpi"; card.textContent = name + " / 元"; strong.textContent = currency(amount); card.appendChild(strong); el("account-kpis").appendChild(card); });
    }
    el("account-info").textContent = (value.execution.base_period === "trading_day" ? "每日base按有效目标交易日入金（休市日不入金），首日为信号起点，下一交易日起入金。" : "这是旧模型：base仍按原执行期入金，图表如实展示历史；须重新训练才能改为每日base，不能仅把旧本金放大。") +
      "图中新增本金不等于实际买入，未买部分留在现金；累计本金包含期初资金，累计买卖只统计回测交易。可以按周/月汇总本金，但汇总每日订单不代表同等的周/月成交回测。";
    el("importance").textContent = "";
    value.importance.forEach((row) => { const li = document.createElement("li"); li.textContent = row.feature + "：" + Number(row.importance).toFixed(2); el("importance").appendChild(li); });
    const evaluation = value.decision_evaluation;
    el("decisions").hidden = !evaluation;
    el("decision-info").textContent = evaluation ? "对照：只跳过当期交易，保留入金，之后沿用相同滚动样本外信号与分批约束。按1/3/6/12个自然月观察，未到期不评分。数据截至 " + evaluation.summary.as_of + "；共" + evaluation.summary.trade_count + "期交易、" + evaluation.summary.hold_count + "期不交易。此项仅评价过去，不预测今天操作的未来收益。" : "此模型尚未保存逐期反事实评估；重新训练后可查看。旧模型不会自动回填或改变。";
    el("decision-summary").textContent = "";
    if (evaluation) evaluation.summary.horizons.forEach((row) => {
      const tr = document.createElement("tr");
      [row.months + "个月", row.matured, row.pending, percent(row.positive_rate), currency(row.mean_incremental_wealth), currency(row.median_incremental_wealth), percent(row.mean_incremental_return), currency(row.buy.mean_incremental_wealth), currency(row.sell.mean_incremental_wealth)]
        .forEach((text) => { const td = document.createElement("td"); td.textContent = text; tr.appendChild(td); });
      el("decision-summary").appendChild(tr);
    });
    drawChart();
    drawFunding();
    drawDecisions();
  }
  function drawDecisions() {
    if (!details || !details.decision_evaluation) return;
    const records = details.decision_evaluation.records.filter((row) => row.horizon_months === Number(el("decision-horizon").value));
    el("decision-log").textContent = "";
    records.slice().sort((a, b) => b.decision_date.localeCompare(a.decision_date)).slice(0, 30).forEach((row) => {
      const tr = document.createElement("tr");
      [row.decision_date, currency(row.injection), currency(row.account_before), percent(row.current_weight), percent(row.target_weight), {BUY: "买入", SELL: "卖出", HOLD: "不交易"}[row.action], currency(row.amount), reasonNames[row.execution_reason] || "历史未记录原因", row.evaluation_date || row.due_date + "以后", row.status === "matured" ? "已到期" : "待观察", currency(row.actual_wealth), currency(row.counterfactual_wealth), currency(row.incremental_wealth)]
        .forEach((text) => { const td = document.createElement("td"); td.textContent = text; tr.appendChild(td); });
      tr.title = "调节前金额 " + currency(row.requested_amount) + "元；再平衡死区阈值 " + currency(row.deadband_threshold) + "元。到期列的破折号表示尚未到期，不是当前账户无资产。";
      el("decision-log").appendChild(tr);
    });
    if (!window.Plotly) return;
    const traces = ["BUY", "SELL"].map((action, i) => {
      const rows = records.filter((row) => row.action === action && row.status === "matured");
      return {x: rows.map((r) => r.decision_date), y: rows.map((r) => r.incremental_return), mode: "markers", name: action === "BUY" ? "买入贡献" : "卖出贡献", marker: {color: ["#20d7b5", "#ffca73"][i], size: 6}};
    });
    window.Plotly.react(el("decision-chart"), traces, {paper_bgcolor: "#101b2e", plot_bgcolor: "#101b2e", font: {color: "#b8cce4"},
      margin: {l: 65, r: 20, t: 25, b: 55}, height: 300, xaxis: {type: "date", title: {text: "历史决策执行日"}, gridcolor: "#24364d"},
      yaxis: {title: {text: "账户增益率（非年化）"}, tickformat: ".1%", gridcolor: "#24364d", zerolinecolor: "#9baec8"}, legend: {orientation: "h", y: -0.3}}, {responsive: true, displaylogo: false});
  }
  async function chooseModel() {
    const id = el("model").value;
    el("prediction").hidden = true;
    if (!id) { details = null; el("evaluation").hidden = true; controls(); return; }
    const value = await api("details?id=" + encodeURIComponent(id));
    // 快速切换模型时，较旧响应不能覆盖当前选择。
    if (el("model").value !== id) return;
    renderDetails(value); controls();
  }
  async function refreshModels(preferred) {
    const old = preferred || el("model").value;
    models = (await api("models")).models;
    el("model").textContent = "";
    models.forEach((m) => { const option = document.createElement("option"); option.value = m.id; option.textContent = m.as_of + " · " + (m.training_objective === "maximize_xirr" ? "XIRR" : "旧RMSE") + " · " + (m.base_period === "trading_day" ? "每日base" : "旧周期base") + " · " + (m.execution_mode === "continuous_dca" ? "持续定投" : "再平衡") + " · " + m.references.length + "条参考 · " + m.id; el("model").appendChild(option); });
    if (!models.length) { const option = document.createElement("option"); option.value = ""; option.textContent = "暂无模型，请先训练"; el("model").appendChild(option); }
    if (models.some((m) => m.id === old)) el("model").value = old;
    await chooseModel(); controls();
  }
  function renderPrediction(value) {
    el("prediction").hidden = false; el("prediction-cards").textContent = "";
    const order = value.order;
    const cards = [["辅助预测：约13周超现金收益", percent(value.predicted_excess_return)], ["年化策略参考仓位", percent(value.target_weight)],
      ["本次执行金额 / 元", order ? (order.action === "BUY" ? "买入 " : order.action === "SELL" ? "卖出 " : "不交易 ") + currency(Math.abs(order.amount)) : "未输入账户"],
      ["系数 alpha", order ? order.alpha.toFixed(4) : "—"]];
    cards.forEach(([label, text]) => { const div = document.createElement("div"), strong = document.createElement("strong"); div.className = "dca-kpi"; div.textContent = label; strong.textContent = text; if (order) strong.dataset.action = order.action; div.appendChild(strong); el("prediction-cards").appendChild(div); });
    el("prediction-note").textContent = "信号数据日 " + value.signal_date + " · 模型训练截止 " + value.model_trained_as_of +
      " · Ridge辅助估计 " + percent(value.ridge_predicted_excess_return) + "（以上区间收益不是年化预测）。" + (order ? (value.base_period === "trading_day" ? "每日base " : "旧模型执行期base ") + currency(order.base) + "元；手续费估计 " + currency(order.fee) + "元。" + order.note : "新版本模型且现金与持仓同时填写后才能计算金额。") + "\n" + value.warnings.join("\n");
  }
  function clearTimer() { if (timer !== null) window.clearTimeout(timer); timer = null; }
  async function poll() {
    clearTimer();
    try {
      const value = await api("status"); busy = value.running; updateBusy = value.update_running;
      if (busy) {
        const p = value.progress || {}, stages = {preparing: "准备数据", features: "生成因果特征", fold: "滚动样本外训练", save: "保存模型"};
        const text = value.operation === "predict" ? "正在加载模型并计算预测…" : (stages[p.stage] || "正在训练") + (p.fold ? " · 第" + p.fold + "折" : "");
        status(text, "running"); el("progress").textContent = text;
      } else if (value.state !== "idle" && value.result !== lastCompletion) {
        // 服务仅保存一个最近任务；一次完成后停止轮询。
        lastCompletion = value.result;
        if (value.state === "failed") { status(value.error || "操作失败，请重试。", "failed"); el("progress").textContent = ""; }
        else if (value.operation === "train") { await refreshModels(value.result.model_id); status("训练完成，模型已保存。可查看样本外对照并生成预测。", "succeeded"); el("progress").textContent = "完成"; }
        else { renderPrediction(value.result); status("预测完成。仅供研究，请勿累加每日订单。", "succeeded"); el("progress").textContent = ""; }
      }
      controls();
      if (busy) timer = window.setTimeout(poll, 1000);
    } catch (error) { busy = false; status(error.message + "；服务恢复后点击刷新列表。", "failed"); controls(); }
  }
  function numeric(id, minimum) {
    const input = el(id), value = Number(input.value);
    if (!input.value.trim() || !Number.isFinite(value) || value < minimum || value > 1e12) throw new Error("请检查" + (id === "base" ? "基准投入" : id === "cash" ? "可用现金" : "持仓市值"));
    return value;
  }
  async function submit(operation) {
    if (busy || submitting || updateBusy || !local || forbidden) return;
    try {
      const body = {as_of: el("as-of").value, base: numeric("base", 0.01)};
      if (operation === "train") {
        body.references = Array.from(selected.values()); body.frequency = el("frequency").value;
        body.execution_mode = el("execution-mode").value;
        body.max_buy_base_multiple = numeric("buy-cap", 0.1); body.max_sell_base_multiple = numeric("sell-cap", 0.1);
      }
      else {
        body.model_id = el("model").value;
        if (el("cash").value.trim() || el("equity").value.trim()) { body.cash = numeric("cash", 0); body.equity = numeric("equity", 0); }
      }
      submitting = true; controls(); el("prediction").hidden = true;
      await api(operation, body); busy = true; submitting = false; controls(); await poll();
    } catch (error) { submitting = false; status(error.message, "failed"); controls(); }
  }
  el("filter").addEventListener("input", renderCandidates);
  el("base").addEventListener("input", () => { baseEdited = true; });
  el("clear").addEventListener("click", () => { selected.clear(); persist(); renderCandidates(); });
  el("chart-kind").addEventListener("change", drawChart);
  el("cash-frequency").addEventListener("change", drawFunding);
  el("export-cash").addEventListener("click", exportCash);
  el("decision-horizon").addEventListener("change", drawDecisions);
  el("model").addEventListener("change", () => chooseModel().catch((e) => status(e.message, "failed")));
  el("train").addEventListener("click", () => submit("train"));
  el("predict").addEventListener("click", () => submit("predict"));
  window.addEventListener("pork:update-busy", (event) => { updateBusy = event.detail === true; controls(); });
  async function initialize() {
    if (!local) { status("离线页面只展示研究说明。请双击“启动看板.cmd”，在本机可视化App中选择数据、训练和预测。", "idle"); controls(); return; }
    try {
      const catalog = await api("catalog"); candidates = catalog.series;
      if (!el("as-of").value) el("as-of").value = catalog.today;
      el("as-of").max = catalog.today;
      try {
        const stored = JSON.parse(localStorage.getItem("pork-dca-selection-v1") || "[]");
        if (Array.isArray(stored)) stored.forEach((row) => { if (row && candidates.some((c) => c.key === row.key && c.enabled)) selected.set(row.key, {key: row.key, lag_days: row.lag_days, max_age_days: row.max_age_days}); });
      } catch (_) { /* invalid local draft is ignored */ }
      renderCandidates(); await refreshModels();
      status("本地模型服务已就绪。请选择参考数据后训练；不会自动训练或交易。", "idle");
      await poll(); controls();
    } catch (error) { status(error.message + "；如刚升级，请关闭旧服务并重新启动看板。", "failed"); controls(); }
  }
  el("refresh").addEventListener("click", initialize);
  controls(); initialize();
}());