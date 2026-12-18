"""自包含 HTML 报告：扇形走势图、截止日后的真实走势对照、与基准的滚动比较。"""

from html import escape
import json

from plotly.offline import get_plotlyjs

NAMES = {"recursive": "逐步递推", "direct": "直接预测", "naive": "基准：明天等于今天"}


def _percent(value, signed=False):
    return "—" if value is None else f"{value * 100:{'+' if signed else ''}.1f}%"


def verdict(evaluation):
    lines = []
    for h in sorted({row["horizon"] for row in evaluation}):
        parts = []
        for method in ("recursive", "direct"):
            row = next(r for r in evaluation if r["horizon"] == h and r["method"] == method)
            ratio = row["signal_to_noise"] or 0.0
            outcome = "明显好于基准" if ratio >= 2 else "明显差于基准" if ratio <= -2 else "与基准的差异在偶然范围内"
            parts.append(f"{NAMES[method]}{outcome}（范围误差 {_percent(row['skill_vs_naive'], True)}）")
        windows = next(r for r in evaluation if r["horizon"] == h)["independent_windows"]
        lines.append(f"{h} 个交易日后：{'；'.join(parts)}。约 {windows} 个互不重叠的检验窗口。")
    return lines


def render(result):
    rows = "".join(
        f"<tr><td>{row['horizon']}</td><td>{NAMES[row['method']]}</td><td>{row['origins']}</td>"
        f"<td>{_percent(row['median_abs_error'])}</td><td>{_percent(row['skill_vs_naive'], True)}</td>"
        f"<td>{_percent(row['win_rate_vs_naive'])}</td><td>{_percent(row['coverage_80'])}</td></tr>"
        for row in result["evaluation"])
    review = result["review"]
    if review:
        review_text = (
            f"截止日之后已有 {review['days']} 个交易日的真实行情。其中 {_percent(review['inside_80'])} 的日子落在预测的 80% 范围内"
            f"（范围估计准确时应接近 80%）。到最后一天，真实涨跌 {_percent(review['actual_change'], True)}，"
            f"预测中线为 {_percent(review['median_change'], True)}。这只是一次个例，不能据此判断模型好坏。")
    else:
        review_text = "截止日之后还没有真实行情，暂时无法对照。"
    verdict_items = "".join(f"<li>{escape(line)}</li>" for line in verdict(result["evaluation"]))
    payload = json.dumps(result, ensure_ascii=False).replace("<", "\\u003c")
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>走势范围预测 · {escape(result['end_date'])}</title>
<style>body{{margin:0;padding:24px;background:#0b1422;color:#e8effb;font:14px 'Microsoft YaHei',Arial,sans-serif;line-height:1.8}}
main{{max-width:1100px;margin:auto}}h1{{font-size:24px}}h2{{font-size:17px;margin-top:28px}}p,li{{color:#b8cce4}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:9px;border-bottom:1px solid #253b54;text-align:left}}
.note{{padding:12px 14px;border-left:3px solid #d5aa62;background:#222933;color:#cfbf9f}}#chart{{height:480px}}</style>
<script>{get_plotlyjs()}</script></head><body><main>
<h1>走势范围预测（截止日 {escape(result['end_date'])}）</h1>
<p>模型只使用截止日及之前的价格。它每次预测下一天的涨跌，把结果接到序列末尾再预测下一天，重复 1000 次得到一片可能的走势范围。
深色带表示一半的模拟路径落在其中，浅色带表示 80% 落在其中。越往后范围越宽，是误差逐步累积的结果。</p>
<div id="chart"></div>
<h2>截止日之后的真实走势对照</h2><p>{escape(review_text)}</p>
<h2>它比“明天等于今天”强吗</h2>
<p>下表是截止日之前的滚动检验：每隔 20 个交易日，只用当时之前的数据做一次预测，再与之后真实发生的涨跌比较。</p>
<ul>{verdict_items}</ul>
<table><thead><tr><th>预测天数</th><th>方法</th><th>检验次数</th><th>中线平均偏差</th><th>范围误差相对基准</th><th>胜过基准的次数占比</th><th>真实值落在 80% 范围内</th></tr></thead>
<tbody>{rows}</tbody></table>
<p>“范围误差相对基准”为正表示比基准好。“真实值落在 80% 范围内”越接近 80% 说明范围估计越可信。相邻检验的预测期互相重叠，独立的检验窗口远少于检验次数，小幅差异可能只是偶然。这项检验只能发现很强的规律，较弱的规律即使存在也检验不出来。</p>
<p class="note">研究用途，不构成投资建议。本版本只使用目标价格自身，没有加入成交量或行业指标；价格为指数代理，不含分红和交易成本。</p>
</main><script>
const d = {payload};
const f = d.forecast, traces = [
  {{x: d.history.dates, y: d.history.price, name: "截止日前的价格", mode: "lines", line: {{color: "#77a8ff", width: 2}}}},
  {{x: f.dates, y: f.q90, mode: "lines", line: {{width: 0}}, showlegend: false, hoverinfo: "skip"}},
  {{x: f.dates, y: f.q10, name: "80% 范围", mode: "lines", line: {{width: 0}}, fill: "tonexty", fillcolor: "rgba(32,215,181,0.15)"}},
  {{x: f.dates, y: f.q75, mode: "lines", line: {{width: 0}}, showlegend: false, hoverinfo: "skip"}},
  {{x: f.dates, y: f.q25, name: "50% 范围", mode: "lines", line: {{width: 0}}, fill: "tonexty", fillcolor: "rgba(32,215,181,0.3)"}},
  {{x: f.dates, y: f.q50, name: "预测中线", mode: "lines", line: {{color: "#20d7b5", width: 2, dash: "dash"}}}},
  {{x: d.direct.map(r => r.date), y: d.direct.map(r => r.median), name: "直接预测（80% 范围）", mode: "markers",
    marker: {{color: "#ffca73", size: 9}},
    error_y: {{type: "data", symmetric: false, array: d.direct.map(r => r.high - r.median), arrayminus: d.direct.map(r => r.median - r.low), color: "#ffca73"}}}},
];
if (d.actual.dates.length) traces.push({{x: d.actual.dates, y: d.actual.price, name: "截止日后的真实价格", mode: "lines", line: {{color: "#ff8f8f", width: 2.5}}}});
Plotly.newPlot("chart", traces, {{paper_bgcolor: "#101b2e", plot_bgcolor: "#101b2e", font: {{color: "#b8cce4"}},
  margin: {{l: 60, r: 20, t: 20, b: 50}}, hovermode: "x unified", legend: {{orientation: "h"}},
  xaxis: {{type: "date", gridcolor: "#24364d"}}, yaxis: {{title: {{text: "价格"}}, gridcolor: "#24364d"}},
  shapes: [{{type: "line", x0: d.end_date, x1: d.end_date, yref: "paper", y0: 0, y1: 1, line: {{color: "#9baec8", dash: "dot"}}}}]}},
  {{responsive: true, displaylogo: false}});
</script></body></html>"""
