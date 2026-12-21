"""自包含离线 Plotly HTML 报告：4 视图交互式检验 V_buy / V_sell 目标函数。"""

from html import escape
import json

from plotly.offline import get_plotlyjs


def render(payload: dict) -> str:
    title = f"目标函数检验 · {payload['name']}"
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title>
<style>
  :root {{
    --bg: #0b1422; --card: #122033; --border: #233854;
    --text: #e8effb; --muted: #9eb4cf; --accent: #38bdf8;
    --green: #22c55e; --red: #ef4444; --gray: #64748b; --amber: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 20px; background: var(--bg); color: var(--text); font: 14px 'Microsoft YaHei', Arial, sans-serif; line-height: 1.65; }}
  main {{ max-width: 1280px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  h2 {{ margin: 26px 0 8px; font-size: 17px; }}
  p.sub {{ margin: 0 0 14px; color: var(--muted); font-size: 13px; }}
  .controls {{
    position: sticky; top: 0; z-index: 20; display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
    padding: 12px 16px; background: rgba(18, 32, 51, 0.96); border: 1px solid var(--border);
    border-radius: 10px; backdrop-filter: blur(6px); margin-bottom: 14px;
  }}
  .ctrl {{ display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--muted); }}
  .ctrl select, .ctrl input[type="range"] {{ background: #0b1422; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; }}
  .ctrl input[type="checkbox"] {{ transform: scale(1.1); accent-color: var(--accent); }}
  .ctrl b {{ color: var(--text); min-width: 28px; display: inline-block; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin-bottom: 16px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .kpi .label {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 2px; }}
  .kpi .hint {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-bottom: 16px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 980px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .chart {{ width: 100%; height: 460px; }}
  .chart-sm {{ width: 100%; height: 320px; }}
  .note {{ padding: 10px 14px; border-left: 3px solid var(--amber); background: #1e2631; color: #e2c792; font-size: 13px; border-radius: 4px; margin: 8px 0 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; }}
</style>
<script>{get_plotlyjs()}</script>
</head>
<body>
<main>
  <h1>{escape(title)}</h1>
  <p class="sub">样本区间：{escape(payload['start_date'])} → {escape(payload['end_date'])}（共 {payload['rows']} 个交易日） · 执行滞后 {payload['entry_lag']} 日 · 单边费率 {payload['cost']*100:.2f}%（主动减仓扣双边 {payload['cost']*200:.2f}%） · 事后诊断工具，非交易建议。</p>

  <div class="controls">
    <label class="ctrl">前瞻窗口 H <select id="sel-h"></select></label>
    <label class="ctrl">痛感系数 λ <input id="rng-lam" type="range" min="0" max="1.5" step="0.1"> <b id="lbl-lam"></b></label>
    <label class="ctrl"><input id="chk-bw" type="checkbox"> 期末加重（back_weighted）</label>
    <label class="ctrl">校验未来收益窗口 <select id="sel-k"></select></label>
  </div>

  <div class="kpis" id="kpis"></div>

  <div class="card">
    <h2>1. 价格曲线着色 + 分项拆解</h2>
    <p class="sub">绿点 = V_buy &gt; 0（加仓区），灰点 = 两者均 ≤ 0（中性缓冲带），红点 = V_sell &gt; 0（减仓区）。拖动底部滑块可放大局部行情。</p>
    <div id="chart-price" class="chart"></div>
    <div id="chart-parts" class="chart-sm"></div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>2. 十分位单调性（D1 最差 → D10 最好）</h2>
      <p class="sub">按得分将所有成熟交易日等分 10 组，比较未来真实收益率（新版 V_buy vs 旧版 V_long）。</p>
      <div id="chart-decile" class="chart-sm"></div>
    </div>
    <div class="card">
      <h2>4. 假绿点 / 假红点散点</h2>
      <p class="sub">横轴 V_buy，纵轴未来真实收益；高亮“V_buy &gt; 0 但实际亏损”的假绿点与“V_sell &gt; 0 但实际大涨”的假红点。</p>
      <div id="chart-scatter" class="chart-sm"></div>
    </div>
  </div>

  <div class="card">
    <h2>3. 上帝视角上限回测（Oracle Test · 1 元/天标准）</h2>
    <div class="note" id="oracle-note">事后上帝视角仅用于检验“目标函数本身是否与 1 元/天账户目标对齐”，不可用于实盘交易。</div>
    <div class="grid2">
      <div id="chart-oracle-wealth" class="chart-sm"></div>
      <div id="chart-oracle-cash" class="chart-sm"></div>
    </div>
    <table id="oracle-table"></table>
  </div>
</main>
<script>
const DATA = {data_json};
const BASE_LAYOUT = {{
  template: "plotly_dark",
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  margin: {{ l: 55, r: 24, t: 28, b: 42 }},
  font: {{ family: "Microsoft YaHei, Arial, sans-serif", size: 12, color: "#cbd5e1" }},
  legend: {{ orientation: "h", y: 1.08, x: 0 }},
}};
const CFG = {{ responsive: true, displaylogo: false }};

const selH = document.getElementById("sel-h");
const selK = document.getElementById("sel-k");
const rngLam = document.getElementById("rng-lam");
const lblLam = document.getElementById("lbl-lam");
const chkBw = document.getElementById("chk-bw");

DATA.horizons.forEach((h) => {{
  selH.add(new Option(h + " 交易日", h));
  selK.add(new Option(h + " 交易日", h));
}});
selH.value = String(DATA.default_h);
selK.value = String(DATA.default_h);
rngLam.value = String(DATA.default_lam);

function pct(v, digits = 1, signed = false) {{
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  const s = (v * 100).toFixed(digits) + "%";
  return signed && v > 0 ? "+" + s : s;
}}
function num(v, digits = 2) {{
  return (v === null || v === undefined || !Number.isFinite(v)) ? "—" : v.toFixed(digits);
}}

function rankArray(arr) {{
  const indexed = arr.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
  const ranks = new Array(arr.length);
  for (let i = 0; i < indexed.length; ) {{
    let j = i;
    while (j < indexed.length && indexed[j][0] === indexed[i][0]) j++;
    const avg = (i + j - 1) / 2;
    for (let k = i; k < j; k++) ranks[indexed[k][1]] = avg;
    i = j;
  }}
  return ranks;
}}

function spearman(xs, ys) {{
  const n = xs.length;
  if (n < 5) return NaN;
  const rx = rankArray(xs), ry = rankArray(ys);
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) {{ mx += rx[i]; my += ry[i]; }}
  mx /= n; my /= n;
  let numSum = 0, dx2 = 0, dy2 = 0;
  for (let i = 0; i < n; i++) {{
    const dx = rx[i] - mx, dy = ry[i] - my;
    numSum += dx * dy; dx2 += dx * dx; dy2 += dy * dy;
  }}
  return (dx2 > 0 && dy2 > 0) ? numSum / Math.sqrt(dx2 * dy2) : NaN;
}}

function computeDeciles(scores, rets, bins = 10) {{
  const pairs = [];
  for (let i = 0; i < scores.length; i++) {{
    if (scores[i] !== null && rets[i] !== null && Number.isFinite(scores[i]) && Number.isFinite(rets[i])) {{
      pairs.push([scores[i], rets[i]]);
    }}
  }}
  pairs.sort((a, b) => a[0] - b[0]);
  const means = [], wins = [];
  for (let b = 0; b < bins; b++) {{
    const lo = Math.floor((b * pairs.length) / bins);
    const hi = Math.floor(((b + 1) * pairs.length) / bins);
    if (hi <= lo) {{ means.push(null); wins.push(null); continue; }}
    let s = 0, w = 0;
    for (let i = lo; i < hi; i++) {{ s += pairs[i][1]; if (pairs[i][1] > 0) w++; }}
    means.push((s / (hi - lo)) * 100);
    wins.push((w / (hi - lo)) * 100);
  }}
  return {{ means, wins, ic: spearman(pairs.map((p) => p[0]), pairs.map((p) => p[1])) }};
}}

function nearestLambdaKey(lam) {{
  let best = DATA.lambdas[0], dist = Infinity;
  for (const cand of DATA.lambdas) {{
    const d = Math.abs(cand - lam);
    if (d < dist) {{ dist = d; best = cand; }}
  }}
  return best.toFixed(1);
}}

function update() {{
  const h = Number(selH.value);
  const k = Number(selK.value);
  const lam = Number(rngLam.value);
  const bw = chkBw.checked ? 1 : 0;
  lblLam.textContent = lam.toFixed(1);

  const comp = DATA.components[`${{h}}_${{bw}}`];
  const leg = DATA.legacy[String(h)];
  const fwd = DATA.fwd_ret[String(k)];
  const n = DATA.dates.length;

  const vb = new Array(n), vs = new Array(n), negPain = new Array(n);
  const buyX = [], buyY = [], buyT = [];
  const neuX = [], neuY = [], neuT = [];
  const sellX = [], sellY = [], sellT = [];
  let nBuy = 0, nNeu = 0, nSell = 0;

  for (let i = 0; i < n; i++) {{
    const r = comp.r_harm[i], d = comp.ui_down[i], u = comp.ui_up[i];
    if (r === null || d === null || u === null) {{
      vb[i] = null; vs[i] = null; negPain[i] = null;
      continue;
    }}
    const b = r - lam * d;
    const s = -r - 2 * DATA.cost - lam * u;
    vb[i] = b; vs[i] = s; negPain[i] = -lam * d;
    const tip = `${{DATA.dates[i]}}<br>价格: ${{DATA.prices[i]}}<br>r_harm: ${{pct(r,2,true)}}<br>UI_down: ${{pct(d,2)}} | UI_up: ${{pct(u,2)}}<br>V_buy: ${{pct(b,2,true)}} | V_sell: ${{pct(s,2,true)}}`;
    if (b > 0) {{
      nBuy++; buyX.push(DATA.dates[i]); buyY.push(DATA.prices[i]); buyT.push(tip);
    }} else if (s > 0) {{
      nSell++; sellX.push(DATA.dates[i]); sellY.push(DATA.prices[i]); sellT.push(tip);
    }} else {{
      nNeu++; neuX.push(DATA.dates[i]); neuY.push(DATA.prices[i]); neuT.push(tip);
    }}
  }}
  const total = Math.max(1, nBuy + nNeu + nSell);

  // Chart 1: price colored by zone
  Plotly.react("chart-price", [
    {{ x: DATA.dates, y: DATA.prices, mode: "lines", name: "价格", line: {{ color: "rgba(148,163,184,0.45)", width: 1.2 }}, hoverinfo: "skip" }},
    {{ x: buyX, y: buyY, mode: "markers", name: "加仓区 (V_buy>0)", marker: {{ color: "#22c55e", size: 4 }}, text: buyT, hovertemplate: "%{{text}}<extra></extra>" }},
    {{ x: neuX, y: neuY, mode: "markers", name: "中性缓冲带", marker: {{ color: "#64748b", size: 3 }}, text: neuT, hovertemplate: "%{{text}}<extra></extra>" }},
    {{ x: sellX, y: sellY, mode: "markers", name: "减仓区 (V_sell>0)", marker: {{ color: "#ef4444", size: 4 }}, text: sellT, hovertemplate: "%{{text}}<extra></extra>" }},
  ], {{
    ...BASE_LAYOUT,
    xaxis: {{ rangeslider: {{ visible: true, thickness: 0.08 }} }},
    yaxis: {{ title: "价格" }},
  }}, CFG);

  // Chart 1b: components
  Plotly.react("chart-parts", [
    {{ x: DATA.dates, y: comp.r_harm.map((v) => v === null ? null : v * 100), name: "r_harm (%)", line: {{ color: "#38bdf8", width: 1.3 }} }},
    {{ x: DATA.dates, y: negPain.map((v) => v === null ? null : v * 100), name: "-λ·UI_down (%)", line: {{ color: "#f59e0b", width: 1.1, dash: "dot" }} }},
    {{ x: DATA.dates, y: vb.map((v) => v === null ? null : v * 100), name: "V_buy (%)", line: {{ color: "#22c55e", width: 1.5 }} }},
    {{ x: DATA.dates, y: vs.map((v) => v === null ? null : v * 100), name: "V_sell (%)", line: {{ color: "#ef4444", width: 1.2 }} }},
  ], {{
    ...BASE_LAYOUT,
    shapes: [{{ type: "line", x0: DATA.dates[0], x1: DATA.dates[n - 1], y0: 0, y1: 0, line: {{ color: "#475569", width: 1, dash: "dash" }} }}],
    yaxis: {{ title: "百分比 (%)" }},
  }}, CFG);

  // Chart 2: deciles
  const labels = Array.from({{ length: 10 }}, (_, i) => "D" + (i + 1));
  const decNew = computeDeciles(vb, fwd, 10);
  const decLeg = computeDeciles(leg.v_long, fwd, 10);
  Plotly.react("chart-decile", [
    {{
      x: labels, y: decNew.means, type: "bar", name: `新版 V_buy (RankIC=${{num(decNew.ic, 3)}})`,
      marker: {{ color: "#22c55e" }}, customdata: decNew.wins,
      hovertemplate: "新版 %{{x}}<br>均收益: %{{y:.1f}}%<br>胜率: %{{customdata:.1f}}%<extra></extra>",
    }},
    {{
      x: labels, y: decLeg.means, type: "bar", name: `旧版 V_long (RankIC=${{num(decLeg.ic, 3)}})`,
      marker: {{ color: "#64748b" }}, customdata: decLeg.wins,
      hovertemplate: "旧版 %{{x}}<br>均收益: %{{y:.1f}}%<br>胜率: %{{customdata:.1f}}%<extra></extra>",
    }},
  ], {{ ...BASE_LAYOUT, barmode: "group", yaxis: {{ title: `未来 ${{k}} 日平均收益 (%)` }} }}, CFG);

  // Chart 4: scatter with false greens & false reds
  const okX = [], okY = [], okT = [];
  const fgX = [], fgY = [], fgT = [];
  const frX = [], frY = [], frT = [];
  for (let i = 0; i < n; i++) {{
    if (vb[i] === null || fwd[i] === null) continue;
    const x = vb[i] * 100, y = fwd[i] * 100;
    const tip = `${{DATA.dates[i]}}<br>价格: ${{DATA.prices[i]}}<br>V_buy: ${{x.toFixed(1)}}%<br>未来${{k}}日收益: ${{y.toFixed(1)}}%`;
    if (vb[i] > 0 && fwd[i] < 0) {{ fgX.push(x); fgY.push(y); fgT.push(tip); }}
    else if (vs[i] > 0 && fwd[i] > 0) {{ frX.push(x); frY.push(y); frT.push(tip); }}
    else {{ okX.push(x); okY.push(y); okT.push(tip); }}
  }}
  Plotly.react("chart-scatter", [
    {{ x: okX, y: okY, mode: "markers", name: "正常点", marker: {{ color: "rgba(56,189,248,0.35)", size: 4 }}, text: okT, hovertemplate: "%{{text}}<extra></extra>" }},
    {{ x: fgX, y: fgY, mode: "markers", name: `假绿点 (${{fgX.length}})`, marker: {{ color: "#f59e0b", size: 5 }}, text: fgT, hovertemplate: "%{{text}}<extra></extra>" }},
    {{ x: frX, y: frY, mode: "markers", name: `假红点 (${{frX.length}})`, marker: {{ color: "#ec4899", size: 5 }}, text: frT, hovertemplate: "%{{text}}<extra></extra>" }},
  ], {{
    ...BASE_LAYOUT,
    xaxis: {{ title: "V_buy (%)" }},
    yaxis: {{ title: `未来 ${{k}} 日收益 (%)` }},
    shapes: [
      {{ type: "line", x0: 0, x1: 0, y0: -100, y1: 300, line: {{ color: "#475569", dash: "dash" }} }},
      {{ type: "line", x0: -200, x1: 200, y0: 0, y1: 0, line: {{ color: "#475569", dash: "dash" }} }},
    ],
  }}, CFG);

  // KPIs
  const spread = (decNew.means[9] !== null && decNew.means[0] !== null) ? (decNew.means[9] - decNew.means[0]) : NaN;
  const fgRate = nBuy > 0 ? fgX.length / nBuy : 0;
  document.getElementById("kpis").innerHTML = [
    ["加仓区占比 (V_buy>0)", pct(nBuy / total), `${{nBuy}} / ${{total}} 日`],
    ["中性缓冲带占比", pct(nNeu / total), `${{nNeu}} / ${{total}} 日`],
    ["减仓区占比 (V_sell>0)", pct(nSell / total), `${{nSell}} / ${{total}} 日`],
    [`RankIC (vs 未来${{k}}日)`, num(decNew.ic, 3), `旧版 V_long: ${{num(decLeg.ic, 3)}}`],
    [`D10 − D1 收益差`, Number.isFinite(spread) ? `${{spread >= 0 ? "+" : ""}}${{spread.toFixed(1)}}%` : "—", `假绿点占比: ${{pct(fgRate)}}`],
  ].map(([l, v, h]) => `<div class="kpi"><div class="label">${{l}}</div><div class="val">${{v}}</div><div class="hint">${{h}}</div></div>`).join("");

  // Chart 3: Oracle
  const oGroup = DATA.oracles[String(h)];
  if (!oGroup) return;
  const lamKey = nearestLambdaKey(lam);
  const oNew = oGroup.new[lamKey];
  const oFix = oGroup.fixed;
  const oLeg = oGroup.legacy;
  document.getElementById("oracle-note").textContent =
    `事后上帝视角仅用于检验“目标函数是否与 1 元/天账户目标对齐”，不可用于实盘交易。` +
    (lamKey !== lam.toFixed(1) || bw ? `（当前回测曲线取预计算的 H=${{h}}, 等权, λ=${{lamKey}}）` : "");

  Plotly.react("chart-oracle-wealth", [
    {{ x: oFix.dates, y: oFix.wealth, name: "1元/天 固定定投", line: {{ color: "#94a3b8", width: 1.5, dash: "dash" }} }},
    {{ x: oNew.dates, y: oNew.wealth, name: `新版 Oracle (λ=${{lamKey}})`, line: {{ color: "#22c55e", width: 2 }} }},
    {{ x: oLeg.dates, y: oLeg.wealth, name: "旧版 Oracle", line: {{ color: "#38bdf8", width: 1.5 }} }},
    {{ x: oFix.dates, y: oFix.contributions, name: "累计本金", line: {{ color: "#475569", width: 1, dash: "dot" }} }},
  ], {{ ...BASE_LAYOUT, yaxis: {{ title: "账户总资产 (元)" }} }}, CFG);

  Plotly.react("chart-oracle-cash", [
    {{ x: oNew.dates, y: oNew.cash_ratio.map((v) => v * 100), name: `新版现金占比 (λ=${{lamKey}})`, line: {{ color: "#f59e0b", width: 1.5 }} }},
    {{ x: oLeg.dates, y: oLeg.cash_ratio.map((v) => v * 100), name: "旧版现金占比", line: {{ color: "#38bdf8", width: 1.2 }} }},
  ], {{ ...BASE_LAYOUT, yaxis: {{ title: "现金占比 (%)", range: [0, 100] }} }}, CFG);

  const rows = [
    ["1元/天 固定定投（基准）", oFix.metrics],
    [`新版 V_buy/V_sell Oracle (λ=${{lamKey}})`, oNew.metrics],
    ["旧版 V_long/V_short Oracle", oLeg.metrics],
  ];
  document.getElementById("oracle-table").innerHTML =
    `<thead><tr><th>策略</th><th>累计投入</th><th>期末资产</th><th>净收益</th><th>XIRR 年化</th><th>净值最大回撤</th><th>买/卖天数</th><th>手续费</th></tr></thead><tbody>` +
    rows.map(([label, m]) =>
      `<tr><td>${{label}}</td><td>${{num(m.contributions)}}</td><td>${{num(m.final_wealth)}}</td><td>${{num(m.profit)}}</td><td>${{pct(m.xirr, 2, true)}}</td><td>${{pct(m.max_drawdown, 2)}}</td><td>${{m.buy_days}} / ${{m.sell_days}}</td><td>${{num(m.fees)}}</td></tr>`
    ).join("") + `</tbody>`;
}}

[selH, selK, rngLam, chkBw].forEach((el) => el.addEventListener("input", update));
update();
</script>
</body>
</html>
"""
