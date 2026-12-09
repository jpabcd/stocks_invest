(function () {
    "use strict";
    const catalog = JSON.parse(document.getElementById("research-series").textContent);
    const byKey = new Map(catalog.map(s => [s.key, s]));
    const $ = id => document.getElementById(id);
    const colors = ["#20d7b5", "#77a8ff", "#ffca73", "#e695ed"];
    const state = new Map();
    let selected = [], result = null, worker = null, generation = 0;
    function el(tag, text, parent) {
        const node = document.createElement(tag);
        if (text !== undefined) node.textContent = text;
        if (parent) parent.appendChild(node);
        return node;
    }
    function settings(key) {
        if (!state.has(key)) state.set(key, {offset: 0, xmin: "", xmax: "", ymin: "", ymax: ""});
        return state.get(key);
    }
    function stopWorker() { if (worker) { worker.terminate(); worker = null; } }
    function invalidate() {
        generation++;
        stopWorker(); result = null;
        $("apply-lag").disabled = true; $("download-lags").disabled = true;
        $("search-lag").disabled = selected.length < 2;
        $("lag-summary").textContent = "设置已改变，请重新搜索。";
        Plotly.react("lag-profile", [], {...baseLayout(), height: 320,
            annotations: [{text: "搜索后显示 r(offset)", x: .5, y: .5, xref: "paper", yref: "paper", showarrow: false}]}, {responsive: true, displaylogo: false});
    }
    function baseLayout() {
        return {paper_bgcolor: "#101b2e", plot_bgcolor: "#101b2e",
            font: {color: "#c5d3e8", family: "Microsoft YaHei, Arial"},
            margin: {l: 65, r: 65, t: 70, b: 90}, hovermode: "closest",
            legend: {orientation: "h", y: -.3}, showlegend: true};
    }
    function integer(value, label) {
        if (String(value).trim() === "" || !Number.isInteger(Number(value))) throw Error(label + "必须为整数");
        return Number(value);
    }
    function drawComparison() {
        const message = $("comparison-message");
        message.textContent = "";
        try {
            const layout = {...baseLayout(), height: 650};
            const traces = [];
            const moved = selected.map(key => {
                const s = byKey.get(key), opt = settings(key);
                const offset = integer(opt.offset, "offset");
                if (Math.abs(offset) > 3650) throw Error("手动offset限定±3650天");
                return s.dates.map(date => LagMath.iso(LagMath.day(date) + offset));
            });
            const allDates = moved.flat().sort();
            const range = allDates.length ? [allDates[0], allDates[allDates.length - 1]] : null;
            if (range && range[0] === range[1]) range[1] = LagMath.iso(LagMath.day(range[0]) + 1);
            const n = selected.length, xdomain = n > 2 ? [.15, .85] : [0, 1];
            const ydomain = n > 2 ? [.18, .83] : n > 1 ? [.08, .9] : [0, 1];
            selected.forEach((key, index) => {
                const s = byKey.get(key), opt = settings(key), color = colors[index];
                const suffix = index ? String(index + 1) : "";
                let xr = range;
                if (opt.xmin || opt.xmax) {
                    xr = [opt.xmin || range[0], opt.xmax || range[1]];
                    if (LagMath.day(xr[0]) >= LagMath.day(xr[1])) throw Error(s.name + "：X轴起点须小于终点");
                }
                const x = {type: "date", domain: xdomain, range: xr, anchor: "free",
                    side: index % 2 ? "top" : "bottom",
                    position: [ydomain[0], ydomain[1], .02, .99][index],
                    title: {text: `X${index + 1} · offset ${opt.offset}天`, font: {color}},
                    tickfont: {color}, showline: true, linecolor: color, showgrid: index === 0, zeroline: false};
                const y = {type: "linear", domain: ydomain, anchor: "free",
                    side: index % 2 ? "right" : "left", position: [xdomain[0], xdomain[1], 0, 1][index],
                    title: {text: `Y${index + 1} · ${s.unit}`, font: {color}},
                    tickfont: {color}, showline: true, linecolor: color, showgrid: index === 0,
                    zeroline: false, automargin: true};
                if (opt.ymin !== "" || opt.ymax !== "") {
                    const lo = opt.ymin === "" ? Math.min(...s.values) : Number(opt.ymin);
                    const hi = opt.ymax === "" ? Math.max(...s.values) : Number(opt.ymax);
                    if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo >= hi) throw Error(s.name + "：Y轴下限须小于上限");
                    y.range = [lo, hi];
                } else y.autorange = true;
                if (index) { x.overlaying = "x"; y.overlaying = "y"; }
                layout["xaxis" + suffix] = x; layout["yaxis" + suffix] = y;
                traces.push({x: moved[index], y: [...s.values], xaxis: "x" + suffix, yaxis: "y" + suffix,
                    customdata: s.dates, type: "scatter", mode: "lines", connectgaps: false,
                    name: `${s.name} [X${index + 1}/Y${index + 1}, ${opt.offset}天]`, line: {color, width: 2},
                    hovertemplate: "显示日期 %{x}<br>原始日期 %{customdata}<br>原值 %{y:.5f}<extra>%{fullData.name}</extra>"});
            });
            if (!n) layout.annotations = [{text: "勾选曲线后在此叠加；默认不混合", x: .5, y: .5, xref: "paper", yref: "paper", showarrow: false}];
            Plotly.react("comparison-chart", traces, layout, {responsive: true, displaylogo: false});
        } catch (error) { message.textContent = error.message; }
    }
    function axisControls() {
        const host = $("axis-controls"); host.replaceChildren();
        if (!selected.length) return;
        const table = el("table", undefined, host), head = el("tr", undefined, el("thead", undefined, table));
        ["曲线 / 独立坐标轴", "offset（天）", "X轴起点", "X轴终点", "Y轴下限", "Y轴上限"].forEach(t => el("th", t, head));
        const body = el("tbody", undefined, table);
        selected.forEach((key, index) => {
            const tr = el("tr", undefined, body), s = byKey.get(key), opt = settings(key);
            el("td", `${s.name} · X${index + 1}/Y${index + 1}`, tr).style.color = colors[index];
            for (const field of ["offset", "xmin", "xmax", "ymin", "ymax"]) {
                const input = el("input", undefined, el("td", undefined, tr));
                input.type = field.startsWith("x") ? "date" : "number";
                input.step = field === "offset" ? "1" : "any";
                input.value = opt[field]; input.dataset.key = key; input.dataset.field = field;
                input.setAttribute("aria-label", `${s.name} ${field}`);
                input.addEventListener("change", () => {
                    opt[field] = input.value;
                    drawComparison();
                });
            }
        });
    }
    function updatePairSelectors() {
        ["reference-series", "target-series"].forEach((id, index) => {
            const select = $(id), previous = select.value;
            select.replaceChildren();
            selected.forEach(key => { const option = el("option", byKey.get(key).name, select); option.value = key; });
            select.value = selected.includes(previous) ? previous : selected[Math.min(index, selected.length - 1)] || "";
        });
        if ($("reference-series").value === $("target-series").value && selected.length > 1) {
            $("target-series").value = selected.find(key => key !== $("reference-series").value);
        }
    }
    const groups = [["macro", "宏观经济数据（含宽基与利率）"], ["domain", "特定领域数据 · 生猪与养殖"]];
    for (const [category, title] of groups) {
        const group = el("div", undefined, $("curve-picker")); group.className = "picker-group";
        el("strong", title, group);
        catalog.filter(s => s.category === category).forEach(s => {
            const label = el("label", undefined, group); label.className = "curve-option";
            const checkbox = el("input", undefined, label); checkbox.type = "checkbox"; checkbox.value = s.key;
            checkbox.disabled = !s.dates.length;
            const coverage = s.dates.length ? `${s.dates[0]}～${s.dates[s.dates.length - 1]}` : "无可用数据";
            el("span", `${s.name} · ${s.unit} · ${s.dates.length}条 · ${coverage}`, label);
            checkbox.addEventListener("change", () => {
                if (checkbox.checked && selected.length >= 4) {
                    checkbox.checked = false; $("comparison-message").textContent = "为保证独立轴可读性，一次最多叠加4条曲线。"; return;
                }
                selected = [...$("curve-picker").querySelectorAll("input:checked")].map(input => input.value);
                axisControls(); updatePairSelectors(); invalidate(); drawComparison();
            });
        });
    }
    function options() {
        return {minLag: integer($("lag-min").value, "最小offset"), maxLag: integer($("lag-max").value, "最大offset"),
            step: integer($("lag-step").value, "搜索步长"), minPairs: integer($("min-pairs").value, "最少样本"),
            transform: $("analysis-transform").value, start: $("analysis-start").value, end: $("analysis-end").value};
    }
    function rowText(row) {
        return row && row.r !== null ? `offset=${row.offset}天，r=${row.r.toFixed(6)}，n=${row.n}，${row.first}～${row.last}` : "无有效结果（样本不足或常数序列）";
    }
    function showResults() {
        if (!result) return;
        const {data, reference, target, options: opts} = result;
        const choice = data.best[$("lag-objective").value];
        const transformName = {level: "原值", difference: "相邻观测差分", pct_change: "相邻观测变化率%"}[opts.transform];
        $("lag-summary").textContent = `A：${byKey.get(reference).name}\nB：${byKey.get(target).name}\n统计口径：${transformName}；窗口：${opts.start || "不限"}～${opts.end || "不限"}；最少样本=${opts.minPairs}\n零偏移：${rowText(data.baseline)}\n最大r：${rowText(data.best.maximum)}\n最小r：${rowText(data.best.minimum)}\n最大|r|：${rowText(data.best.absolute)}\n当前待应用：${rowText(choice)}`;
        $("apply-lag").disabled = !choice; $("download-lags").disabled = false;
        const layout = {...baseLayout(), height: 360, title: {text: "偏移相关性曲线 · 无效候选留空"},
            xaxis: {title: {text: "B相对A的offset（自然日，正值向右）"}, zeroline: true, gridcolor: "#25334b"},
            yaxis: {title: {text: "Pearson r"}, range: [-1.05, 1.05], gridcolor: "#25334b"}, showlegend: false};
        if (choice) {
            layout.shapes = [{type: "line", x0: choice.offset, x1: choice.offset, y0: -1, y1: 1, line: {color: "#ffca73", dash: "dot"}}];
        }
        Plotly.react("lag-profile", [{x: data.rows.map(r => r.offset), y: data.rows.map(r => r.r),
            customdata: data.rows.map(r => [r.n, r.first || "—", r.last || "—"]), type: "scatter", mode: "lines+markers",
            connectgaps: false, line: {color: "#20d7b5"}, marker: {size: 3},
            hovertemplate: "offset=%{x}天<br>r=%{y:.6f}<br>n=%{customdata[0]}<br>%{customdata[1]}～%{customdata[2]}<extra></extra>"}], layout, {responsive: true, displaylogo: false});
    }
    $("search-lag").addEventListener("click", () => {
        invalidate();
        const version = generation;
        try {
            const reference = $("reference-series").value, target = $("target-series").value;
            if (!reference || !target || reference === target) throw Error("请选择两条不同曲线");
            const opts = options(), a = byKey.get(reference), b = byKey.get(target);
            $("search-lag").disabled = true; $("lag-summary").textContent = "正在搜索偏移，曲线与原始数据不会被修改…";
            const finish = data => {
                if (version !== generation) return;
                stopWorker(); $("search-lag").disabled = false;
                result = {data, reference, target, options: opts}; showResults();
            };
            const fail = message => {
                if (version !== generation) return;
                stopWorker(); $("search-lag").disabled = false;
                $("lag-summary").textContent = message;
            };
            const source = $("lag-math").textContent + "\nself.onmessage = function(e) { try { self.postMessage({data: LagMath.search(e.data.a,e.data.b,e.data.options)}); } catch(error) { self.postMessage({error:error.message}); } };";
            if (typeof Worker !== "undefined") {
                try {
                    const url = URL.createObjectURL(new Blob([source], {type: "text/javascript"}));
                    try { worker = new Worker(url); } finally { URL.revokeObjectURL(url); }
                    worker.onmessage = event => event.data.error ? fail(event.data.error) : finish(event.data.data);
                    worker.onerror = event => { event.preventDefault(); fail("后台计算失败：" + event.message); };
                    worker.postMessage({a, b, options: opts});
                } catch (error) { fail("浏览器不支持离线后台计算：" + error.message); }
            } else {
                setTimeout(() => { try { finish(LagMath.search(a, b, opts)); } catch (error) { fail(error.message); } }, 0);
            }
        } catch (error) { $("search-lag").disabled = selected.length < 2; $("lag-summary").textContent = error.message; }
    });
    ["reference-series", "target-series", "analysis-transform", "lag-min", "lag-max", "lag-step", "min-pairs", "analysis-start", "analysis-end"].forEach(id => $(id).addEventListener("change", invalidate));
    $("lag-objective").addEventListener("change", showResults);
    $("apply-lag").addEventListener("click", () => {
        if (!result) return;
        const choice = result.data.best[$("lag-objective").value];
        if (!choice) return;
        let offset;
        try { offset = integer(settings(result.reference).offset, "参考曲线offset") + choice.offset; }
        catch (error) { $("comparison-message").textContent = error.message; return; }
        if (Math.abs(offset) > 3650) { $("comparison-message").textContent = "应用后偏移超过±3650天，请先重置参考偏移。"; return; }
        settings(result.target).offset = offset;
        selected.forEach(key => { settings(key).xmin = ""; settings(key).xmax = ""; });
        axisControls(); drawComparison();
        $("comparison-message").textContent = `已将B设为${offset}天（相对A为${choice.offset}天），原始数据未修改。`;
    });
    $("reset-axes").addEventListener("click", () => { state.clear(); axisControls(); drawComparison(); });
    function download(name, rows) {
        const cell = value => '"' + String(value ?? "").replaceAll('"', '""') + '"';
        const blob = new Blob(["\ufeff" + rows.map(row => row.map(cell).join(",")).join("\r\n")], {type: "text/csv;charset=utf-8"});
        const url = URL.createObjectURL(blob), link = document.createElement("a");
        link.href = url; link.download = name; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
    $("download-lags").addEventListener("click", () => {
        if (!result) return;
        const opts = result.options;
        download("lag_search.csv", [["reference", "target", "transform", "analysis_start", "analysis_end", "min_pairs", "offset_days", "pearson_r", "pairs", "first_aligned", "last_aligned"],
            ...result.data.rows.map(r => [result.reference, result.target, opts.transform, opts.start, opts.end, opts.minPairs, r.offset, r.r, r.n, r.first, r.last])]);
    });
    $("download-shifted").addEventListener("click", () => {
        try {
            const rows = [["series", "original_date", "display_date", "original_value", "offset_days"]];
            selected.forEach(key => {
                const s = byKey.get(key), offset = integer(settings(key).offset, "offset");
                if (Math.abs(offset) > 3650) throw Error("手动offset限定±3650天");
                s.dates.forEach((date, index) => rows.push([key, date, LagMath.iso(LagMath.day(date) + offset), s.values[index], offset]));
            });
            download("shifted_curves.csv", rows);
        } catch (error) { $("comparison-message").textContent = error.message; }
    });
    invalidate(); drawComparison();
})();