(function () {
  "use strict";
  const panel = document.getElementById("dca-panel");
  if (!panel) return;
  const el = (id) => document.getElementById("dca-" + id);
  const session = window.PORK_UPDATE;
  const local = location.protocol === "http:" && location.hostname === "127.0.0.1" && session && session.token;
  let candidates = [], models = [], selected = new Map(), busy = false, updateBusy = false, submitting = false;
  let forbidden = false, timer = null, details = null, lastCompletion = null;
  let runPeriod;
  let targetReady = false;

  const labels = { policy: "价值效用策略", fixed_dca: "1元/天·固定定投（基准）", pure_xirr: "纯 XIRR 选参（对照）" };
  function strategyName(key) {
    if (key === "policy" && details) {
      if (details.training_objective === "maximize_xirr") return "纯 XIRR 选参（旧模型）";
      if (details.training_objective === "maximize_wealth_under_fixed_dca_drawdown") return "回撤约束策略（旧模型）";
    }
    return labels[key] || key;
  }
  const currency = (v, digits = 2) => Number.isFinite(v) ? Number(v).toLocaleString("zh-CN", { minimumFractionDigits: digits, maximumFractionDigits: digits }) : "—";
  const signedCurrency = (v, digits = 2) => Number.isFinite(v) ? (v > 0 ? "+" : "") + currency(v, digits) : "—";
  const percent = (v) => Number.isFinite(v) ? (v * 100).toFixed(2) + "%" : "—";
  const signedPercent = (v) => Number.isFinite(v) ? (v > 0 ? "+" : "") + (v * 100).toFixed(2) + "%" : "—";
  const frequencies = { daily: "逐日", weekly: "按周", monthly: "按月" };
  const reasonNames = {
    no_assets: "账户无资金",
    no_cash: "无可用现金",
    no_holdings: "无可卖持仓",
    dca_buy: "按仓位偏差调节买入",
    dca_sell: "明显超配，分批卖出",
    max_weight_limit: "触及最大仓位上限，暂停买入",
    dca_balance: "定投与超配减项抵消，暂停交易",
    no_signal: "前一日无可用信号",
    signal_origin: "信号起点日（次日起入金）",
  };

  const targetFeatures = {
    target_return_20: "目标近 1 个月涨跌幅", target_return_65: "目标近 3 个月涨跌幅", target_return_130: "目标近 6 个月涨跌幅",
    target_volatility_65: "目标近 3 个月波动", target_drawdown_130: "目标相对近 6 个月高点的位置",
  };
  const referenceFeatures = { level: "当前水平", change_20: "近 1 个月变化", change_65: "近 3 个月变化", rank_750: "在近 3 年中的高低位置" };
  function featureLabel(name) {
    if (targetFeatures[name]) return targetFeatures[name];
    const [key, kind] = name.split("__");
    const row = candidates.find((candidate) => candidate.key === key);
    return (row ? row.name : key) + "的" + (referenceFeatures[kind] || kind);
  }

  function status(text, state) { el("status").textContent = text; el("status").dataset.state = state || "idle"; }
  function controls() {
    el("train").disabled = !local || !targetReady || busy || submitting || updateBusy || forbidden;
    const cycleDisabled = !local || !el("cycle-as-of").max || busy || submitting || updateBusy || forbidden;
    ["cycle-train", "cycle-as-of", "cycle-residual"].forEach((id) => { el(id).disabled = cycleDisabled; });
    el("predict").disabled = !local || busy || submitting || updateBusy || forbidden || !el("model").value;
    el("refresh").disabled = !local || busy || submitting || forbidden;
    panel.setAttribute("aria-busy", busy || submitting ? "true" : "false");
    window.dispatchEvent(new CustomEvent("pork:model-busy", { detail: busy || submitting }));
  }
  async function api(path, body) {
    const options = { cache: "no-store", credentials: "same-origin" };
    if (body !== undefined) {
      options.method = "POST";
      options.headers = { "Content-Type": "application/json", "X-Update-Token": session.token };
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
    const references = candidates.filter((row) => row.key !== "livestock");
    const chosen = references.filter((row) => selected.has(row.key));
    const available = references.filter((row) => row.enabled).length;
    el("selected").textContent = "当前草稿：已选择 " + chosen.length + " 条附加 X 曲线" +
      (chosen.length ? "（" + chosen.map((row) => row.name + " " + row.key).join("、") + "）" : "，仅使用目标自身历史特征") +
      "。可选 " + available + " 条" + (available ? "。" : "；请先更新数据，再刷新数据与模型列表。");
  }
  function makeKpi(container, title, mainText, subText, tone) {
    const card = document.createElement("div"), strong = document.createElement("strong");
    card.className = "dca-kpi";
    card.textContent = title;
    strong.textContent = mainText;
    if (tone) strong.dataset.tone = tone;
    card.appendChild(strong);
    if (subText) {
      const small = document.createElement("small");
      small.textContent = subText;
      card.appendChild(small);
    }
    container.appendChild(card);
    return strong;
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
        if (check.checked) selected.set(row.key, { key: row.key, lag_days: Number(lagInputs.lag_days.value), max_age_days: Number(lagInputs.max_age_days.value) });
        else selected.delete(row.key);
        selectedLabel(); persist();
      });
      body.appendChild(tr);
    });
    if (!body.children.length) {
      const tr = body.insertRow(), cell = tr.insertCell();
      cell.colSpan = 4;
      cell.textContent = "没有匹配的参考曲线，请调整筛选条件。";
    }
    selectedLabel();
  }
  function drawChart() {
    if (!details || !window.Plotly) return;
    const kind = el("chart-kind").value;
    const colors = { policy: "#20d7b5", fixed_dca: "#ffca73" };
    let traces = [];
    let yTitle = "";
    if (kind === "excess") {
      traces = [{
        x: details.excess_curve.dates,
        y: details.excess_curve.excess_profit,
        name: "策略超额净收益（策略 − 固定定投）",
        mode: "lines",
        line: { color: "#20d7b5", width: 2.2 },
        fill: "tozeroy",
        fillcolor: "rgba(32, 215, 181, 0.12)",
      }];
      yTitle = "超额净收益 / 元";
    } else {
      traces = details.curves.map((curve) => ({
        x: curve.dates,
        y: curve[kind],
        name: strategyName(curve.key),
        mode: "lines",
        line: { color: colors[curve.key] || "#77a8ff", width: 2.2 },
      }));
      if (kind === "wealth" && details.curves.length) {
        traces.push({
          x: details.curves[0].dates,
          y: details.curves[0].contributions,
          name: "累计投入本金（1元/天）",
          mode: "lines",
          line: { color: "#77a8ff", width: 1.5, dash: "dot" },
        });
      }
      yTitle = { profit: "累计净收益 / 元", wealth: "总资产与累计本金 / 元", unit_nav: "剔除入金影响的单位净值" }[kind];
    }
    window.Plotly.react(el("chart"), traces, {
      paper_bgcolor: "#101b2e", plot_bgcolor: "#101b2e", font: { color: "#b8cce4" },
      margin: { l: 65, r: 20, t: 25, b: 55 }, height: 365, hovermode: "x unified",
      xaxis: { type: "date", gridcolor: "#24364d" },
      yaxis: { title: { text: yTitle }, gridcolor: "#24364d", zerolinecolor: "#9baec8" },
      legend: { orientation: "h", y: -0.2 },
    }, { responsive: true, displaylogo: false });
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
      if (!buckets.has(key)) buckets.set(key, { injection: 0, buy: 0, sell: 0 });
      const row = buckets.get(key);
      row.injection += history.injection[i]; row.buy += Math.max(0, history.amount[i]); row.sell += Math.min(0, history.amount[i]);
    });
    const dates = Array.from(buckets.keys()), rows = Array.from(buckets.values());
    const layout = (title) => ({
      paper_bgcolor: "#101b2e", plot_bgcolor: "#101b2e", font: { color: "#b8cce4" },
      margin: { l: 75, r: 20, t: 40, b: 60 }, height: 320, title: { text: title, font: { size: 14 } }, hovermode: "x unified",
      xaxis: { type: "date", gridcolor: "#24364d" }, yaxis: { title: { text: "金额 / 元（1元/天标准）" }, gridcolor: "#24364d", zerolinecolor: "#9baec8" },
      legend: { orientation: "h", y: -0.25 },
    });
    const traces = [["injection", "新增本金（1元/天）", "#77a8ff"], ["buy", "实际买入", "#20d7b5"], ["sell", "实际卖出（负值）", "#ffca73"]]
      .map(([key, name, color]) => ({ x: dates, y: rows.map((r) => r[key]), name: name, type: "bar", marker: { color: color } }));
    window.Plotly.react(el("daily-chart"), traces, { ...layout(frequencies[frequency] + "资金入金与买卖 · 1 元/天 标准"), barmode: "group" }, { responsive: true, displaylogo: false });
    const cumulative = [["contributions", "累计投入本金", "#77a8ff"], ["cumulative_buy", "累计实际买入", "#20d7b5"], ["cumulative_sell", "累计实际卖出", "#ffca73"]]
      .map(([key, name, color]) => ({ x: history.date, y: history[key], name: name, mode: "lines", line: { color: color, width: 2 } }));
    window.Plotly.react(el("capital-chart"), cumulative, layout("累计本金与累计买卖 · 卖出回款留存现金，不计作新本金"), { responsive: true, displaylogo: false });
  }
  function exportCash() {
    const h = details && details.account_history;
    if (!h) return;
    const fields = ["date", "price", "injection", "contributions", "cash", "equity", "wealth", "profit", "actual_weight", "reference_weight", "amount", "fee", "cumulative_buy", "cumulative_sell", "unit_nav", "drawdown", "reason"];
    const headers = ["日期", "目标价格", "当日入金_元", "累计本金_元", "账户现金_元", "持仓市值_元", "账户总资产_元", "累计净收益_元", "实际仓位", "策略参考仓位", "当日买卖额_元每天", "当日手续费_元", "累计买入_元", "累计卖出_元", "单位净值", "净值回撤", "执行原因"];
    const lines = [headers.join(","), ...h.date.map((_, i) => fields.map((key) => h[key][i] === null || h[key][i] === undefined ? "" : h[key][i]).join(","))];
    const url = URL.createObjectURL(new Blob(["\ufeff" + lines.join("\r\n")], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a"); link.href = url; link.download = "dca-1yuan-" + details.id + ".csv";
    document.body.appendChild(link); link.click(); link.remove(); window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function renderDetails(value) {
    details = value; el("evaluation").hidden = false;
    ["period-start", "period-end"].forEach((id) => {
      el(id).min = value.oos_start;
      el(id).max = value.oos_end;
    });
    el("period-start").value = value.oos_start;
    el("period-end").value = value.oos_end;
    el("period-result").hidden = true;
    el("period-status").textContent = "可选区间：" + value.oos_start + " 至 " + value.oos_end + "。";
    const {target, references, feature_columns: features} = value.training_inputs;
    const seriesName = (name) => {
      const row = candidates.find((candidate) => candidate.key === name);
      return row ? row.name + "（" + name + "）" : name;
    };
    el("trained-y").textContent = "Y · 回测目标价格：" + seriesName(target.name) + " / " + target.column +
      "。用于成交估值与账户 XIRR 计算，不是监督标签。";
    function renderList(id, entries) {
      const list = el(id);
      list.replaceChildren(...entries.map((text) => {
        const li = document.createElement("li");
        li.textContent = text;
        return li;
      }));
    }
    runPeriod = async function () {
      if (!details) return;
      const id = details.id;
      const query = new URLSearchParams({ id: id, start: el("period-start").value, end: el("period-end").value });
      el("period-run").disabled = true;
      el("period-result").hidden = true;
      el("period-status").textContent = "正在计算区间收益…";
      try {
        const result = await api("period?" + query.toString());
        if (!details || details.id !== id) return;
        const p = result.metrics.policy, fixed = result.metrics.fixed_dca;
        el("period-status").textContent = "实际交易日区间：" + result.start + " 至 " + result.end +
          "；首日不入金，期末收益包含未卖出的持仓浮盈亏。";
        el("period-kpis").replaceChildren();
        makeKpi(el("period-kpis"), "累计投入", currency(p.contributions) + " 元", p.funding_days + " 个入金交易日");
        makeKpi(el("period-kpis"), "策略净收益", signedCurrency(p.profit) + " 元", "扣费后期末资产 " + currency(p.final_wealth) + " 元");
        makeKpi(el("period-kpis"), "相对固定定投超额", signedCurrency(p.profit - fixed.profit) + " 元", "固定定投净收益 " + signedCurrency(fixed.profit) + " 元");
        makeKpi(el("period-kpis"), "策略净值最大回撤", percent(p.max_drawdown), "固定定投 " + percent(fixed.max_drawdown));
        const body = el("period-metrics");
        body.replaceChildren();
        result.curves.forEach((curve) => {
          const m = result.metrics[curve.key], tr = document.createElement("tr");
          [strategyName(curve.key), currency(m.contributions), currency(m.final_wealth), signedCurrency(m.profit),
            signedCurrency(m.profit - fixed.profit), percent(m.max_drawdown),
            m.buy_days + " / " + m.sell_days + " / " + m.hold_days, currency(m.fees, 4)]
            .forEach((text) => { const td = document.createElement("td"); td.textContent = text; tr.appendChild(td); });
          body.appendChild(tr);
        });
        el("period-result").hidden = false;
        if (window.Plotly) {
          const layout = (title, ylabel) => ({
            title: { text: title, font: { size: 14 } }, paper_bgcolor: "#101b2e", plot_bgcolor: "#101b2e",
            font: { color: "#b8cce4" }, margin: { l: 70, r: 20, t: 40, b: 55 },
            xaxis: { type: "date", gridcolor: "#24364d" }, yaxis: { title: { text: ylabel }, gridcolor: "#24364d" },
            legend: { orientation: "h" }, hovermode: "x unified",
          });
          window.Plotly.react(el("period-chart"), result.curves.map((curve) => ({
            x: curve.dates, y: curve.profit, name: strategyName(curve.key), mode: "lines",
          })), layout("从零开始的区间累计净收益", "净收益 / 元"), { responsive: true, displaylogo: false });
          const main = result.curves.find((curve) => curve.key === "policy");
          window.Plotly.react(el("period-trades"), [{
            x: main.dates, y: main.amount, name: "策略买卖额（卖出为负）", type: "bar",
            marker: { color: main.amount.map((v) => v < 0 ? "#ffca73" : "#20d7b5") },
          }], layout("区间每日操作", "买卖额 / 元"), { responsive: true, displaylogo: false });
        } else {
          el("period-status").textContent += " 图表组件不可用，已显示收益表。";
        };
      } catch (error) {
        if (details && details.id === id) el("period-status").textContent = error.message;
      } finally {
        el("period-run").disabled = false;
      }
    }
    renderList("trained-x", [
      "基础特征：" + seriesName(target.name) + " / " + target.column + " 的历史收益、波动率和回撤",
      ...references.map((ref) => seriesName(ref.name) + " / " + ref.column +
        "（延迟 " + ref.lag_days + " 天，有效期 " + ref.max_age_days + " 天）"),
      ...(references.length ? [] : ["未使用额外参考曲线"]),
    ]);
    el("feature-summary").textContent = "查看全部 " + features.length + " 个训练特征列";
    renderList("feature-columns", features);
    const p = value.metrics.policy, f = value.metrics.fixed_dca, c = value.comparison;
    const valueObj = value.training_objective === "dca_harmonic_ulcer_utility";
    const constrained = value.training_objective === "maximize_wealth_under_fixed_dca_drawdown";
    const strategyStatus = value.policy_status === "optimized"
      ? (valueObj ? "最终模型通过价值效用验证（含隔离带）" : constrained ? "最终模型通过回撤与超额财富验证" : "已完成 XIRR 优化")
      : ((valueObj || constrained) ? (value.policy_status === "insufficient_history" ? "历史不足，最终模型执行固定定投" : "验证未通过，最终模型执行固定定投")
        : "历史不足，退回中性分批基线");
    el("model-info").textContent =
      "训练截止 " + value.as_of + " · 样本外区间 " + value.oos_start + " → " + value.oos_end + "（" + value.oos_folds + "折，共入金 " + p.funding_days + " 天 = " + currency(p.contributions) + " 元） · " +
      strategyStatus +
      " · 冻结参考：" + (value.references.join("、") || "无（仅目标自身历史基线）") + "。";

    el("effect-kpis").textContent = "";
    makeKpi(el("effect-kpis"), "样本外累计投入（1元/天）", currency(p.contributions) + " 元", "共 " + p.funding_days + " 个入金日 · " + value.oos_start + " 起");
    makeKpi(el("effect-kpis"), "策略 XIRR 年化", percent(p.xirr), "固定定投 " + percent(f.xirr) + " · 超额 " + signedPercent(c.excess_xirr), c.excess_xirr !== null && c.excess_xirr < 0 ? "warn" : "");
    makeKpi(el("effect-kpis"), "策略累计净收益", signedCurrency(p.profit) + " 元", "固定定投 " + signedCurrency(f.profit) + " 元 · 超额 " + signedCurrency(c.excess_profit) + " 元", c.excess_profit < 0 ? "warn" : "");
    makeKpi(el("effect-kpis"), "净值最大回撤", percent(p.max_drawdown), "固定定投 " + percent(f.max_drawdown) + " · 回撤降低 " + signedPercent(c.drawdown_reduction), c.drawdown_reduction !== null && c.drawdown_reduction < 0 ? "warn" : "");

    el("metrics").textContent = "";
    el("fold-summary").textContent = value.fold_summary ? ["policy", "pure_xirr"].map((key) => {
      const fold = value.fold_summary[key];
      return strategyName(key) + "：" + fold.wins + "/" + fold.evaluated + " 折跑赢固定定投" +
        (fold.worst_fold === null ? "" : "，最差第 " + (fold.worst_fold + 1) + " 折 " + signedCurrency(fold.worst_excess_wealth) + " 元");
    }).join("；") + "。固定定投回退折：" + (value.fixed_dca_folds.join("、") || "无") +
      "。逐折比较均从零资金起算；总曲线延续账户，不是逐折收益的相加。" : "";
    ["policy", "fixed_dca", "pure_xirr"].forEach((key) => {
      const m = value.metrics[key];
      if (!m) return;
      const tr = document.createElement("tr");
      [
        strategyName(key),
        percent(m.xirr),
        signedPercent(m.total_return),
        percent(m.annualized_twr),
        currency(m.contributions) + " 元（" + m.funding_days + "天）",
        currency(m.final_wealth) + " 元",
        currency(m.final_cash) + " / " + currency(m.final_equity) + "（" + percent(m.final_weight) + "）",
        signedCurrency(m.profit) + " 元",
        percent(m.max_drawdown),
        m.buy_days + " / " + m.sell_days + " / " + m.hold_days,
        currency(m.fees, 4) + " 元",
      ].forEach((text) => { const td = document.createElement("td"); td.textContent = text; tr.appendChild(td); });
      if (m.annualization_note) tr.title = m.annualization_note;
      el("metrics").appendChild(tr);
    });

    el("account-kpis").textContent = "";
    makeKpi(el("account-kpis"), "累计投入本金 / 元", currency(p.contributions), "每日标准 1.00 元 × " + p.funding_days + " 天");
    makeKpi(el("account-kpis"), "累计实际买入 / 元", currency(p.cumulative_buy), "共买入 " + p.buy_days + " 天");
    makeKpi(el("account-kpis"), "累计实际卖出 / 元", currency(p.cumulative_sell), "共卖出 " + p.sell_days + " 天（回款留存现金）");
    makeKpi(el("account-kpis"), "期末总资产 / 元", currency(p.final_wealth), "现金 " + currency(p.final_cash) + " + 持仓 " + currency(p.final_equity));

    el("account-info").textContent = "每日标准：每个有效目标交易日外部注入 1.00 元（首日为信号起点不入金，休市日不入金）。未买入资金留在现金账户，卖出回款回流现金、不计为新增外部本金。";

    el("importance").textContent = "";
    value.importance.forEach((row) => {
      const li = document.createElement("li");
      const sign = Number(row.coef) > 1e-12 ? "（+增配）" : Number(row.coef) < -1e-12 ? "（−减配）" : "（中性）";
      li.textContent = row.feature + "：标准化系数 " + Number(row.coef).toFixed(4) + sign + " · 权重占比 " + Number(row.importance).toFixed(2) + "%";
      el("importance").appendChild(li);
    });

    const evaluation = value.decision_evaluation;
    el("decisions").hidden = !evaluation;
    el("decision-info").textContent = evaluation
      ? "对照口径：仅跳过当期买卖与手续费，保留当日 1.00 元入金，后续沿用相同滚动样本外信号与风控重算。数据截至 " + evaluation.summary.as_of + "；共 " + evaluation.summary.trade_count + " 天成交、" + evaluation.summary.hold_count + " 天暂停交易。未到期交易不提前打分。"
      : "暂无逐期反事实评估记录。";
    el("decision-summary").textContent = "";
    if (evaluation) evaluation.summary.horizons.forEach((row) => {
      const tr = document.createElement("tr");
      [
        row.months + "个月", row.matured, row.pending, percent(row.positive_rate),
        signedCurrency(row.mean_incremental_wealth, 4), signedCurrency(row.median_incremental_wealth, 4),
        signedPercent(row.mean_incremental_return), signedCurrency(row.buy.mean_incremental_wealth, 4),
        signedCurrency(row.sell.mean_incremental_wealth, 4),
      ].forEach((text) => { const td = document.createElement("td"); td.textContent = text; tr.appendChild(td); });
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
      [
        row.decision_date,
        currency(row.injection),
        currency(row.account_before),
        percent(row.current_weight),
        percent(row.reference_weight),
        { BUY: "买入", SELL: "卖出", HOLD: "暂停" }[row.action],
        signedCurrency(row.amount, 3),
        reasonNames[row.execution_reason] || row.execution_reason,
        row.evaluation_date || row.due_date + "以后",
        row.status === "matured" ? "已到期" : "待观察",
        currency(row.actual_wealth),
        currency(row.counterfactual_wealth),
        signedCurrency(row.incremental_wealth, 4),
      ].forEach((text) => { const td = document.createElement("td"); td.textContent = text; tr.appendChild(td); });
      tr.title = "调节前理论请求额 " + signedCurrency(row.requested_amount, 3) + " 元/天；手续费 " + currency(row.fee, 4) + " 元。";
      el("decision-log").appendChild(tr);
    });
    if (!window.Plotly) return;
    const traces = ["BUY", "SELL"].map((action, i) => {
      const rows = records.filter((row) => row.action === action && row.status === "matured");
      return { x: rows.map((r) => r.decision_date), y: rows.map((r) => r.incremental_return), mode: "markers", name: action === "BUY" ? "买入贡献" : "卖出贡献", marker: { color: ["#20d7b5", "#ffca73"][i], size: 6 } };
    });
    window.Plotly.react(el("decision-chart"), traces, {
      paper_bgcolor: "#101b2e", plot_bgcolor: "#101b2e", font: { color: "#b8cce4" },
      margin: { l: 65, r: 20, t: 25, b: 55 }, height: 300, xaxis: { type: "date", title: { text: "历史决策执行日" }, gridcolor: "#24364d" },
      yaxis: { title: { text: "账户增益率（非年化）" }, tickformat: ".2%", gridcolor: "#24364d", zerolinecolor: "#9baec8" }, legend: { orientation: "h", y: -0.3 },
    }, { responsive: true, displaylogo: false });
  }
  async function chooseModel() {
    const id = el("model").value;
    el("prediction").hidden = true;
    if (!id) { details = null; el("evaluation").hidden = true; controls(); return; }
    const value = await api("details?id=" + encodeURIComponent(id));
    if (el("model").value !== id) return;
    renderDetails(value); controls();
  }
  async function refreshModels(preferred) {
    const old = preferred || el("model").value;
    models = (await api("models")).models;
    el("model").textContent = "";
    models.forEach((m) => {
      const option = document.createElement("option");
      option.value = m.id;
      const xirr = percent(m.metrics.policy && m.metrics.policy.xirr);
      const excess = signedPercent(m.comparison && m.comparison.excess_xirr);
      option.textContent = m.as_of + " · 1元/天标准 · XIRR " + xirr + "（超额 " + excess + "） · " + m.references.length + "条参考 · " + m.id;
      el("model").appendChild(option);
    });
    if (!models.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "暂无 1 元/天 标准模型，请先训练";
      el("model").appendChild(option);
    }
    if (models.some((m) => m.id === old)) el("model").value = old;
    await chooseModel(); controls();
  }
  function renderPrediction(value) {
    el("prediction").hidden = false; el("prediction-cards").textContent = "";
    const order = value.order;
    const actionPrefix = order.action === "BUY" ? "买入 +" : order.action === "SELL" ? "卖出 " : "暂停 ";
    const amountText = actionPrefix + currency(order.action === "BUY" ? order.amount : order.amount, 3) + " 元/天";
    const strong = makeKpi(el("prediction-cards"), "今日标准动作（1元/天口径）", amountText, reasonNames[order.reason] || order.reason);
    strong.dataset.action = order.action;
    if (value.reference_weight === null) {
      makeKpi(el("prediction-cards"), "执行方式", "固定定投", "不使用主动参考仓位");
    } else {
      makeKpi(el("prediction-cards"), "策略参考仓位", percent(value.reference_weight), "仓位区间 " + percent(value.execution_limits.min_weight) + " ～ " + percent(value.execution_limits.max_weight));
    }
    makeKpi(el("prediction-cards"), "交易前实际仓位", percent(value.account.current_weight), value.account_source === "standard_simulated" ? "基于 1 元/天 标准模拟账户" : "基于自定义输入账户");
    makeKpi(el("prediction-cards"), "定投倍数（相对 1 元/天）", (order.multiple > 0 ? "+" : "") + order.multiple.toFixed(3) + "x", "调节前请求 " + (order.requested_amount > 0 ? "+" : "") + order.requested_amount.toFixed(3) + "x");
    const fill = (id, lines) => el(id).replaceChildren(...lines.map((text) => {
      const li = document.createElement("li"); li.textContent = text; return li;
    }));
    const why = value.explanation, reasons = [];
    if (why.mode === "fixed_dca") {
      reasons.push(why.policy_status === "insufficient_history"
        ? "历史数据还不够训练和验证主动策略，所以按固定定投执行。"
        : "验证中没有找到既不扩大回撤、又能跑赢固定定投的主动策略，所以按固定定投执行。");
      reasons.push("固定定投：买入自上次执行以来累积的每日 1 元入金，不卖出。");
    } else {
      const gap = value.reference_weight - value.account.current_weight;
      reasons.push("模型认为当前合适的仓位是 " + percent(value.reference_weight) + "，实际仓位是 " + percent(value.account.current_weight) +
        (gap > 0 ? "，偏低，所以今天多买。" : gap < 0 ? "，偏高，所以今天少买或卖出。" : "，正好一致，所以按 1 元正常定投。"));
      const active = why.factors.filter((row) => Math.abs(row.contribution) > 1e-9).slice(0, 5);
      active.forEach((row) => reasons.push(featureLabel(row.feature) + (row.z >= 0 ? "高于" : "低于") + "训练期的平均水平 → " +
        (row.contribution > 0 ? "支持多持有" : "支持少持有") + "（影响 " + (row.contribution > 0 ? "+" : "") + row.contribution.toFixed(2) + "）"));
      if (!active.length) reasons.push("模型没有给任何指标分配权重，参考仓位就是默认的中性仓位。");
      else reasons.push("影响数值越大，该指标对参考仓位的推动越强；它只说明模型怎么算，不代表因果关系。");
    }
    if (order.reason !== "dca_buy" && order.reason !== "dca_sell" && order.reason !== "fixed_dca") {
      reasons.push("执行限制：" + (reasonNames[order.reason] || order.reason) + "。");
    }
    fill("prediction-reasons", reasons);
    fill("prediction-risk", [
      "近 3 个月的价格波动高于历史上 " + percent(value.risk.volatility_percentile) + " 的时间" +
        (value.risk.volatility_percentile >= 0.8 ? "，短期涨跌可能比平时更大。" : "。"),
      "目标价格比近 6 个月的最高点低 " + percent(-value.risk.drawdown_130) + "。",
      "硬性限制：仓位不超过 " + percent(value.execution_limits.max_weight) + "，单日买入不超过可用现金的 " +
        percent(value.execution_limits.max_cash_buy_fraction) + "，不借钱、不做空。",
    ]);
    el("prediction-note").textContent =
      "信号数据日 " + value.signal_date + " · 模型训练截止 " + value.model_trained_as_of +
      " · 账户口径：" + (value.account_source === "standard_simulated" ? "模型延续的 1 元/天 标准模拟账户（已含下一交易日 1.00 元标准入金）" : "用户自定义 1 元/天 口径账户") +
      "（交易前现金 " + currency(value.account.cash_before) + " 元、持仓 " + currency(value.account.equity_before) + " 元；预估手续费 " + currency(order.fee, 4) + " 元）。\n" +
      value.warnings.join("\n");
  }
  function clearTimer() { if (timer !== null) window.clearTimeout(timer); timer = null; }
  const cycleLabels = { fixed: "固定定投", human_default: "默认人为规则", human: "调参人为规则", residual: "AI 微调" };
  function renderCycle(value) {
    const signal = value.latest_signal, cards = el("cycle-signals"), rows = el("cycle-metrics");
    cards.textContent = "";
    rows.textContent = "";
    Object.entries(signal.amount_yuan).forEach(([key, amount]) => {
      const reason = !signal.cycle_data_available ? "周期数据不可用，暂停操作"
        : amount > 0 ? "偏多" : amount < 0 ? "偏空" : "不操作";
      makeKpi(cards, cycleLabels[key], signedCurrency(amount) + " 元", reason);
    });
    value.groups.forEach((group) => {
      Object.entries(group.metrics).forEach(([key, row]) => {
        const tr = rows.insertRow();
        [group.group + " · " + group.start + " 至 " + group.end + (group.complete ? "" : "（未满两年）"),
          cycleLabels[key], currency(row.contributions), signedCurrency(row.profit), percent(row.max_drawdown)]
          .forEach((text) => { tr.insertCell().textContent = text; });
      });
    });
    const comparison = value.group_summary;
    const summary = (row) => row.wins + "/" + value.complete_groups +
      "（超额收益率中位数 " + signedPercent(row.median_excess_return) + "）";
    el("cycle-summary").textContent = value.complete_groups
      ? "仅统计完整周期：调参胜固定定投 " + summary(comparison.human_vs_fixed) +
        "，调参胜默认规则 " + summary(comparison.human_vs_default) +
        (comparison.residual_vs_human ? "，AI 胜调参规则 " + summary(comparison.residual_vs_human) : "") + "。"
      : "暂无完整两年周期，以下结果仅作复盘。";
    el("cycle-status").textContent = "回测完成 · 截止日 " + value.as_of + " · 最新信号日 " + signal.signal_date;
    el("cycle-result").hidden = false;
  }
  async function poll() {
    clearTimer();
    try {
      const value = await api("status"); busy = value.running; updateBusy = value.update_running;
      if (busy) {
        const p = value.progress || {}, stages = { preparing: "准备数据", features: "构建因果特征", fold: "滚动样本外训练", save: "保存模型与回测" };
        const text = value.operation === "predict" ? "正在加载模型并计算 1 元/天 标准建议…" : (stages[p.stage] || "正在训练") + (p.fold ? " · 第" + p.fold + "折" : "");
        if (value.operation === "cycle") {
          el("cycle-status").textContent = text + (p.total ? "（共 " + p.total + " 折）" : "") + "…";
          el("cycle-result").hidden = true;
        } else { status(text, "running"); el("progress").textContent = text; }
      } else if (value.state !== "idle" && (value.result || value.error) !== lastCompletion) {
        lastCompletion = value.result || value.error;
        if (value.operation === "cycle") {
          if (value.state === "failed") el("cycle-status").textContent = value.error;
          else renderCycle(value.result);
        } else {
          if (value.state === "failed") { status(value.error || "操作失败，请重试。", "failed"); el("progress").textContent = ""; }
          else if (value.operation === "train") { await refreshModels(value.result.model_id); status("训练完成（1 元/天 标准）。可查看相对固定定投的样本外表现或生成今日标准建议。", "succeeded"); el("progress").textContent = "完成"; }
          else { renderPrediction(value.result); status("已生成 1 元/天 标准建议。仅供研究参考，不自动下单。", "succeeded"); el("progress").textContent = ""; }
        }
      }
      controls();
      if (busy) timer = window.setTimeout(poll, 1000);
    } catch (error) { busy = false; status(error.message + "；服务恢复后点击刷新列表。", "failed"); controls(); }
  }
  function numeric(id, minimum) {
    const input = el(id), value = Number(input.value);
    const names = { "buy-cap": "单日买入上限", "sell-cap": "单日卖出上限", cash: "自定义现金", equity: "自定义持仓" };
    if (!input.value.trim() || !Number.isFinite(value) || value < minimum || value > 1e12) throw new Error("请检查" + (names[id] || id));
    return value;
  }
  async function submit(operation) {
    if (busy || submitting || updateBusy || !local || forbidden) return;
    try {
      const isCycle = operation === "cycle";
      const body = { as_of: el(isCycle ? "cycle-as-of" : "as-of").value };
      if (isCycle) {
        if (!el("cycle-as-of").reportValidity()) return;
        body.with_residual = el("cycle-residual").checked;
      } else if (operation === "train") {
        body.references = Array.from(selected.values());
        body.max_buy_multiple = numeric("buy-cap", 0.1);
        body.max_sell_multiple = numeric("sell-cap", 0.1);
      } else {
        body.model_id = el("model").value;
        if (el("cash").value.trim() || el("equity").value.trim()) {
          body.cash = numeric("cash", 0);
          body.equity = numeric("equity", 0);
        }
      }
      submitting = true; controls();
      if (!isCycle) el("prediction").hidden = true;
      await api(operation, body);
      if (isCycle) el("cycle-result").hidden = true;
      lastCompletion = null;
      busy = true; submitting = false; controls(); await poll();
    } catch (error) {
      submitting = false;
      if (operation === "cycle") el("cycle-status").textContent = error.message;
      else status(error.message, "failed");
      controls();
    }
  }
  el("filter").addEventListener("input", renderCandidates);
  el("clear").addEventListener("click", () => { selected.clear(); persist(); renderCandidates(); });
  el("chart-kind").addEventListener("change", drawChart);
  el("cash-frequency").addEventListener("change", drawFunding);
  el("export-cash").addEventListener("click", exportCash);
  el("decision-horizon").addEventListener("change", drawDecisions);
  el("period-run").addEventListener("click", () => runPeriod());
  el("model").addEventListener("change", () => chooseModel().catch((e) => status(e.message, "failed")));
  el("train").addEventListener("click", () => submit("train"));
  el("cycle-train").addEventListener("click", () => submit("cycle"));
  el("predict").addEventListener("click", () => submit("predict"));
  window.addEventListener("pork:update-busy", (event) => { updateBusy = event.detail === true; controls(); });
  async function initialize() {
    if (!local) {
      el("selected").textContent = "离线页面无法勾选。请启动本机看板，并打开启动时显示的本机地址。";
      status("离线页面只展示研究说明。请双击“启动看板.cmd”，在本机可视化App中选择数据、训练和预测。", "idle"); controls(); return;
    }
    try {
      const catalog = await api("catalog"); candidates = catalog.series;
      const target = candidates.find((row) => row.key === "livestock");
      targetReady = Boolean(target && !target.reason);
      if (target) {
        el("target").textContent = target.name + "（" + target.key + "." + target.column + "） · " +
          (target.reason || target.first + " → " + target.last + " · " + target.rows + " 条");
      }
      el("filter").disabled = false;
      el("clear").disabled = false;
      selected.clear();
      if (!el("as-of").value) el("as-of").value = catalog.today;
      el("as-of").max = catalog.today;
      el("cycle-as-of").max = catalog.today;
      try {
        const stored = JSON.parse(localStorage.getItem("pork-dca-selection-v1") || "[]");
        if (Array.isArray(stored)) stored.forEach((row) => { if (row && candidates.some((c) => c.key === row.key && c.enabled)) selected.set(row.key, { key: row.key, lag_days: row.lag_days, max_age_days: row.max_age_days }); });
      } catch (_) { /* invalid local draft is ignored */ }
      renderCandidates(); await refreshModels();
      status(targetReady ? "本地模型服务已就绪（1.00 元/交易日）。可不选参考曲线，直接训练目标自身的基线。"
        : "回测目标价格暂不可用，请检查 Y 区的数据状态后刷新。", "idle");
      await poll(); controls();
    } catch (error) { status(error.message + "；如刚升级，请关闭旧服务并重新启动看板。", "failed"); controls(); }
  }
  el("refresh").addEventListener("click", initialize);
  controls(); initialize();
}());