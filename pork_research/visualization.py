"""离线交互式 HTML 报告：分单位展示，公开失败和历史覆盖。"""

from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from .catalog import GROUPS, SPECS
from .datasets import ResearchDataset
from .exports import atomic_text
from .interactive import model_panel, plot_catalog, update_panel, workbench


COLORS = ["#20d7b5", "#77a8ff", "#ffca73", "#e695ed"]


def line_figure(title: str, ylabel: str, series: list[tuple[str, pd.Series]]) -> go.Figure:
    fig = go.Figure()
    for index, (name, values) in enumerate(series):
        fig.add_trace(go.Scatter(x=values.index, y=values.values, name=name,
                                 mode="lines", connectgaps=False,
                                 line={"width": 2, "color": COLORS[index % len(COLORS)]},
                                 hovertemplate="%{x}<br>%{y:.3f}<extra>%{fullData.name}</extra>"))
    if not series:
        fig.add_annotation(text="暂无有效数据 · 查看下方采集状态", x=0.5, y=0.5,
                           xref="paper", yref="paper", showarrow=False)
    fig.update_layout(
        title={"text": title, "font": {"size": 18}}, template="plotly_dark",
        paper_bgcolor="#101b2e", plot_bgcolor="#101b2e", height=390,
        margin={"l": 65, "r": 25, "t": 65, "b": 60},
        font={"family": "Microsoft YaHei, Arial, sans-serif", "color": "#c5d3e8"},
        legend={"orientation": "h", "y": -0.22}, hovermode="x unified",
        yaxis_title=ylabel, xaxis={"type": "date"})
    return fig


def _series(frames: dict[str, pd.DataFrame], keys: list[str]) -> list:
    return [(SPECS[key].name, frames[key].set_index("date")["value"])
            for key in keys if key in frames and not frames[key].empty]


def multi_axis_figure(title: str, series: list[tuple[str, str, pd.Series]]) -> go.Figure:
    """每条原值序列使用独立线性纵轴；轴标题和曲线同色。"""
    fig = line_figure(title, "", [(name, values) for name, _, values in series])
    count = len(series)
    if not count:
        return fig
    # 三轴时收窄绘图区，为两个右轴的刻度与标题留出独立空间。
    right = 0.78 if count > 2 else 1.0
    fig.update_layout(xaxis={"domain": [0, right]}, height=450,
                      margin={"l": 90, "r": 90, "t": 65, "b": 90})
    for index, (_, axis_title, _) in enumerate(series):
        color = COLORS[index % len(COLORS)]
        axis_name = "yaxis" if index == 0 else f"yaxis{index + 1}"
        trace_axis = "y" if index == 0 else f"y{index + 1}"
        axis = {"title": {"text": axis_title, "font": {"color": color}},
                "tickfont": {"color": color}, "linecolor": color,
                "showline": True, "showgrid": index == 0,
                "zeroline": False, "type": "linear", "autorange": True,
                "automargin": True}
        if index:
            position = right + (1 - right) * (index - 1) / max(count - 2, 1)
            axis.update(overlaying="y", side="right", anchor="free", position=position)
        fig.update_layout(**{axis_name: axis})
        fig.data[index].update(yaxis=trace_axis)
    return fig


def render(frames: dict[str, pd.DataFrame] | ResearchDataset, rows: list[dict], manifest: dict,
           output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    catalog = plot_catalog(frames)
    sections = []
    for category, (title, description) in GROUPS.items():
        panels = []
        for item in catalog:
            if item["category"] != category:
                continue
            series = pd.Series(item["values"], index=item["dates"], dtype=float)
            fig = line_figure(item["name"], item["unit"],
                              [(item["name"], series)] if not series.empty else [])
            meta = escape(f'{item["source"]} · {item["frequency"]} · {len(series)}条观测')
            panels.append(f'<section class="panel single-series" data-series="{item["key"]}">'
                          f'<p class="series-meta">{meta}</p>' + fig.to_html(
                              full_html=False, include_plotlyjs=False,
                              config={"responsive": True, "displaylogo": False}) + '</section>')
        sections.append(f'<section class="data-group" id="category-{category}" data-category="{category}">'
                        f'<h2 class="group-heading">{escape(title)}</h2><p>{escape(description)}</p>'
                        f'<div class="grid">{"".join(panels)}</div></section>')
    charts = "".join(sections)
    experiment = workbench(catalog)
    updater = update_panel(manifest.get("last_update"))
    labels = {"fetched": "采集成功", "cached_after_failure": "采集失败 · 使用旧缓存",
              "failed": "失败 · 无数据", "offline": "离线缓存（未检查更新）"}
    table_rows = []
    for row in rows:
        details = list(row["warnings"])
        if row["stale"]:
            details.append("最新观测距截止日超出宽松阈值")
        if row["late_start"]:
            details.append("未覆盖请求起点")
        if row["error"]:
            details.append(row["error"])
        category = GROUPS[SPECS[row["key"]].category][0]
        cells = [escape(category), f'<a href="{escape(row["url"], quote=True)}">{escape(row["name"])}</a>',
                 escape(labels[row["status"]]), str(row["rows"]),
                 escape(f'{row["first"] or "—"} → {row["last"] or "—"}'),
                 escape(row["unit"]), str(row["median_gap_days"] or "—"),
                 str(row["max_gap_days"] or "—"),
                 escape(row.get("requested_start") or "未联网检查"),
                 f'新增{row.get("new_rows", 0)} / 修订{row.get("revised_rows", 0)} / 撤回{row.get("retracted_rows", 0)}',
                 escape("；".join(details) or "—")]
        table_rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    total = sum(row["rows"] for row in rows)
    available = sum(row["rows"] > 0 for row in rows)
    issues = sum(row["status"] in {"failed", "cached_after_failure"} for row in rows)
    html = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>猪周期研究 · 历史数据</title>
<!--LOCAL_UPDATE_BOOTSTRAP-->
<style>
*{box-sizing:border-box}body{margin:0;background:#091220;color:#e8effb;font:14px 'Microsoft YaHei',Arial,sans-serif}
main{max-width:1550px;margin:auto;padding:36px 26px}header{border-bottom:1px solid #25334b;padding-bottom:24px}
.eyebrow{color:#20d7b5;letter-spacing:3px;font-size:12px}h1{font-size:36px;margin:12px 0}p{line-height:1.9;color:#9eb0ca}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:24px 0}.card,.panel{background:#101b2e;border:1px solid #22314b;border-radius:14px}
.card{padding:20px}.card strong{display:block;color:#20d7b5;font-size:28px;margin-top:8px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.panel{overflow:hidden;padding:5px}.notice{border-left:3px solid #ffca73;padding:12px 18px;background:#1f2330;line-height:1.9;margin:20px 0;color:#d9caa9}
.panel.wide{grid-column:1/-1}
.report-nav{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}.report-nav a{padding:10px 16px;border:1px solid #38516f;border-radius:8px;text-decoration:none}
.table{overflow:auto}table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:left;padding:13px;border-bottom:1px solid #25334b;min-width:85px}td:last-child{min-width:240px}a{color:#77a8ff}
@media(max-width:950px){.grid{grid-template-columns:1fr}.cards{grid-template-columns:1fr 1fr}main{padding:20px 10px}h1{font-size:27px}}
</style></head><body><main>
"""
    html = html.replace("</head>", f"<script>{get_plotlyjs()}</script></head>")
    html += f"""<header><div class="eyebrow">PORK CYCLE / RESEARCH DATA</div>
<h1>猪周期 · 历史数据观察台</h1><p>{escape(manifest['start'])} — {escape(manifest['end'])} ·
生成时间 {escape(manifest['generated_at'])} · {'离线模式' if manifest['offline'] else '每日更新' if manifest.get('update') else '在线采集模式'}</p></header>
{updater}
<div class="cards"><div class="card">有效序列<strong>{available} / {len(rows)}</strong></div>
<div class="card">有效观测<strong>{total:,}</strong></div><div class="card">采集异常<strong>{issues}</strong></div>
<div class="card">数据原则<strong style="font-size:20px">不拼接 · 不填造</strong></div></div>
<div class="notice">仅供研究，不构成交易建议。历史数据可能包含事后修订及指数发布前回溯值，不能直接用于无前视偏差回测。
发布日期未知时数据库保留为空；采集时间不等于发布时间。股债利差不是无风险套利收益。<br>
主股债利差 = 1 / 沪深300 PE(TTM) − 10年期国债收益率；两项先统一为小数，图表和CSV以百分点展示。股息率利差仅为单独的辅助指标。<br>
猪粮比（计算值）= 全国外三元猪价（元/公斤）÷（玉米现货价格（元/吨）/1000），单位为倍，仅用同日正值观测，不插值；原始玉米现货报价不变。
该曲线采用行业现货价格口径，不等同于官方发布的猪粮比价，也不能直接作为养殖盈亏或政策预警判断。<br>
生猪/玉米期货主力连续比值（研究）= 行情宝周频生猪成交均价（元/公斤）÷（大商所玉米主力连续收盘价（元/吨）/1000），仅取真实同日交集。
玉米和豆粕历史曲线采用大商所期货主力连续序列；主力连续是不同交割月合约滚动接续的研究序列，切换可能影响连续性，不是单一可交易合约。该生猪/玉米比值跨来源，非官方猪粮比，不与现货日频版混用。<br>
图表保留源频率，不插值；连线只连接已有观测，不代表间隔内存在每日数据。覆盖表展示实际间隔，非交易日历缺失率。
默认每图仅一条曲线，按宏观经济和特定领域分类，保留原始点位及各自日期范围，不做归一化。
自选对比区每条曲线有独立横纵轴；各轴独立缩放，曲线交点和视觉斜率不代表数值相等或收益率相同。
偏移分析仅为历史探索，不证明因果。缺失序列见下表。股息率历史仅近期可用，不外推补齐。<br>
初版使用申万养殖业（包括禽养殖），不是纯生猪指数。三级行业发现接口本次未验证通过。
能繁母猪、出栏量、养殖利润和沪深300全收益尚未接入，不以零代替。
沪深300旧缓存的请求边界占位仍待源站恢复后全量复核，不应用于严格回测。</div>
<nav class="report-nav" aria-label="报告导航"><a href="#dca-panel">定投模型</a><a href="#category-macro">宏观经济数据</a><a href="#category-domain">特定领域数据</a><a href="#comparison-workbench">自选叠图与偏移分析</a><a href="#coverage">数据覆盖</a></nav>
{model_panel()}{charts}{experiment}<h2 id="coverage">数据覆盖与采集状态</h2><p>采集成功不代表完整或及时；陈旧阈值为自然日宽松提示，并非正式交易日历校验。
玉米单位已核对源站为元/吨；其他标注待核验的单位以及行业价格的地区、权重仍须审查。</p><div class="table"><table><thead><tr>
<th>分类</th><th>序列 / 来源链接</th><th>本次状态</th><th>观测数</th><th>实际覆盖</th><th>单位</th><th>中位间隔/天</th><th>最大间隔/天</th><th>复查起点</th><th>本次变化</th><th>注意事项</th>
</tr></thead><tbody>{''.join(table_rows)}</tbody></table></div>
<p>CSV、覆盖清单与派生指标已导出在本报告所在目录；采集解析表快照与SQLite修订历史保存在数据目录。所有图表脚本内嵌，可离线打开。</p>
</main></body></html>"""
    atomic_text(output, html)
    return output