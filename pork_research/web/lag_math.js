/* Pure lag statistics. Shared verbatim by the page and its background worker. */
(function (root) {
    "use strict";
    const DAY = 86400000;
    function day(date) {
        if (typeof date !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(date)) throw Error("日期须为YYYY-MM-DD");
        const time = Date.parse(date + "T00:00:00Z");
        if (!Number.isFinite(time) || new Date(time).toISOString().slice(0, 10) !== date) throw Error("日期无效");
        return time / DAY;
    }
    function iso(value) { return new Date(value * DAY).toISOString().slice(0, 10); }
    function prepare(series, transform) {
        if (!["level", "difference", "pct_change"].includes(transform)) throw Error("未知变换方式");
        if (series.dates.length !== series.values.length) throw Error("日期与数值长度不一致");
        const points = series.dates.map((date, index) => {
            const value = series.values[index];
            if (typeof value !== "number" || !Number.isFinite(value)) throw Error("存在非法数值");
            return [day(date), value];
        }).sort((a, b) => a[0] - b[0]);
        for (let i = 1; i < points.length; i++) {
            if (points[i][0] === points[i - 1][0]) throw Error("同日重复观测不允许参与搜索");
        }
        if (transform === "level") return points;
        const result = [];
        for (let i = 1; i < points.length; i++) {
            const previous = points[i - 1][1];
            if (transform === "pct_change" && previous === 0) continue;
            const value = transform === "difference" ? points[i][1] - previous : (points[i][1] / previous - 1) * 100;
            if (Number.isFinite(value)) result.push([points[i][0], value]);
        }
        return result;
    }
    function correlation(reference, target, offset, minPairs, start, end) {
        // Pair A(t) with B(t-offset); B's display date is its original date+offset.
        let n = 0, mx = 0, my = 0, xx = 0, yy = 0, xy = 0, first = null, last = null;
        for (const [date, x] of reference) {
            if (date < start || date > end || !target.has(date - offset)) continue;
            const y = target.get(date - offset);
            n++;
            const dx = x - mx, dy = y - my;
            mx += dx / n; my += dy / n;
            xx += dx * (x - mx); yy += dy * (y - my); xy += dx * (y - my);
            if (first === null) first = date;
            last = date;
        }
        const value = n >= minPairs && xx > 0 && yy > 0 ? xy / Math.sqrt(xx * yy) : null;
        const r = value !== null && Number.isFinite(value) ? Math.max(-1, Math.min(1, value)) : null;
        return {offset, r, n, first: first === null ? null : iso(first), last: last === null ? null : iso(last)};
    }
    function prefer(a, b, mode) {
        if (!b) return true;
        const score = row => mode === "minimum" ? -row.r : mode === "absolute" ? Math.abs(row.r) : row.r;
        const delta = score(a) - score(b);
        return delta > 1e-12 || (Math.abs(delta) <= 1e-12 &&
            (Math.abs(a.offset) < Math.abs(b.offset) || (Math.abs(a.offset) === Math.abs(b.offset) && a.offset < b.offset)));
    }
    function search(a, b, options) {
        const {minLag, maxLag, step, minPairs, transform} = options;
        if (![minLag, maxLag, step, minPairs].every(Number.isInteger) || minLag > maxLag ||
            step < 1 || minPairs < 3 || Math.max(Math.abs(minLag), Math.abs(maxLag)) > 3650 ||
            Math.floor((maxLag - minLag) / step) + 1 > 2001) {
            throw Error("偏移范围须在±3650天内、候选不超过2001个、步长为正整数、最少样本≥3");
        }
        const start = options.start ? day(options.start) : -Infinity;
        const end = options.end ? day(options.end) : Infinity;
        if (start > end) throw Error("分析起点不得晚于终点");
        const reference = prepare(a, transform), target = new Map(prepare(b, transform));
        const rows = [];
        const best = {maximum: null, minimum: null, absolute: null};
        for (let lag = minLag; lag <= maxLag; lag += step) {
            const row = correlation(reference, target, lag, minPairs, start, end);
            rows.push(row);
            if (row.r === null) continue;
            for (const mode of Object.keys(best)) if (prefer(row, best[mode], mode)) best[mode] = row;
        }
        return {rows, best, baseline: correlation(reference, target, 0, minPairs, start, end)};
    }
    root.LagMath = {day, iso, prepare, search};
})(globalThis);