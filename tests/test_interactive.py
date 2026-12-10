"""分类/离线资源测试，以及可用Edge上的真实JS与独立轴集成测试。"""

import json
import random

import pandas as pd
import pytest

from pork_research.catalog import DERIVED_SPECS, GROUPS, SPECS
from pork_research.interactive import WEB, plot_catalog, workbench
from pork_research.pipeline import run
from pork_research.visualization import render


def sample(dates, values):
    return pd.DataFrame({"date": dates, "value": values})


def test_categories_cover_original_and_derived_series():
    assert set(GROUPS) == {"macro", "domain"}
    assert SPECS["livestock"].category == "domain"
    assert SPECS["csi300"].category == SPECS["treasury_yield"].category == "macro"
    assert all(spec.category in GROUPS for spec in {**SPECS, **DERIVED_SPECS}.values())
    assert len(plot_catalog({})) == 26


def test_plot_catalog_preserves_native_dates_values_and_derives_only_real_pairs():
    frames = {"csi300": sample(["2026-12-07", "2026-12-08"], [4000, 4100]),
              "livestock": sample(["2026-12-08"], [2500]),
              "csi_pe": sample(["2026-12-07"], [10]),
              "treasury_yield": sample(["2026-12-07", "2026-12-08"], [2, 3])}
    result = {item["key"]: item for item in plot_catalog(frames)}
    assert result["csi300"]["values"] == [4000, 4100]
    assert result["relative_price"]["dates"] == ["2026-12-08"]
    assert result["relative_price"]["values"] == [2500 / 4100]
    assert result["earnings_spread_pp"]["dates"] == ["2026-12-07"]
    assert result["earnings_spread_pp"]["values"] == [8]
    assert result["hog_daily"]["values"] == []


def test_embedded_payload_cannot_close_script_tag():
    payload = [{"name": "</script><img src=x onerror=alert(1)>", "values": []}]
    html = workbench(payload)
    assert "</script><img" not in html
    text = html.split('<script id="research-series" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(text) == payload
    assert '<script src="http' not in html


@pytest.fixture(scope="module")
def browser():
    playwright = pytest.importorskip("playwright.sync_api", reason="可选浏览器集成测试需要Playwright和Edge")
    with playwright.sync_playwright() as p:
        try:
            instance = p.chromium.launch(channel="msedge", headless=True)
        except playwright.Error as exc:
            pytest.skip(f"本机Edge不可用: {exc}")
        yield instance
        instance.close()


@pytest.fixture
def engine(browser):
    page = browser.new_page()
    page.add_script_tag(content=(WEB / "lag_math.js").read_text(encoding="utf-8"))
    yield page
    page.close()


def js_series(values, shift=0, spacing=1):
    dates = pd.date_range("2020-01-01", periods=len(values), freq=f"{spacing}D") + pd.Timedelta(days=shift)
    return {"dates": dates.strftime("%Y-%m-%d").tolist(), "values": values}


def search(page, a, b, **kwargs):
    options = {"minLag": -10, "maxLag": 10, "step": 1, "minPairs": 10,
               "transform": "level", **kwargs}
    return page.evaluate("args => LagMath.search(...args)", [a, b, options])


@pytest.mark.parametrize("shift", [-5, 5])
def test_known_positive_lag_and_sign_convention(engine, shift):
    rng = random.Random(37)
    values = [rng.random() for _ in range(60)]
    result = search(engine, js_series(values), js_series([2 * x + 7 for x in values], -shift))
    assert result["best"]["maximum"]["offset"] == shift
    assert result["best"]["maximum"]["r"] == pytest.approx(1)
    assert result["best"]["maximum"]["n"] == 60
    assert result["baseline"]["offset"] == 0


def test_minimum_is_most_negative_not_minimum_absolute(engine):
    rng = random.Random(38)
    values = [rng.random() for _ in range(50)]
    result = search(engine, js_series(values), js_series([-3 * x + 10 for x in values], -4))
    assert result["best"]["minimum"]["offset"] == 4
    assert result["best"]["minimum"]["r"] == pytest.approx(-1)
    assert result["best"]["absolute"]["offset"] == 4


def test_dates_shift_before_intersection_no_row_shift_or_fill(engine):
    a = {"dates": ["2020-01-03", "2020-01-10", "2020-01-17"], "values": [1, 4, 2]}
    b = {"dates": ["2020-01-01", "2020-01-08", "2020-01-15"], "values": [2, 8, 4]}
    result = search(engine, a, b, minLag=0, maxLag=2, minPairs=3)
    assert [row["n"] for row in result["rows"]] == [0, 0, 3]
    assert result["best"]["maximum"]["offset"] == 2
    assert result["rows"][0]["r"] is None


@pytest.mark.parametrize("values,min_pairs", [([3] * 40, 3), ([1, 2], 3)])
def test_constant_or_insufficient_data_has_no_optimum(engine, values, min_pairs):
    result = search(engine, js_series(values), js_series(values), minPairs=min_pairs)
    assert all(row["r"] is None for row in result["rows"])
    assert all(value is None for value in result["best"].values())


def test_ties_prefer_smallest_absolute_offset(engine):
    values = list(range(30))
    result = search(engine, js_series(values), js_series(values))
    assert result["best"]["maximum"]["offset"] == 0


def test_transforms_zero_division_and_no_input_mutation(engine):
    data = js_series([0, 2, 6, 3])
    original = json.dumps(data)
    result = engine.evaluate("s => ({diff:LagMath.prepare(s,'difference'),pct:LagMath.prepare(s,'pct_change')})", data)
    assert [row[1] for row in result["diff"]] == [2, 4, -3]
    assert [row[1] for row in result["pct"]] == [200, -50]
    assert json.dumps(data) == original


def test_window_counts_and_numerical_agreement_with_pandas(engine):
    a, b = [1, 6, 4, 10, 3, 5], [4, 2, 8, 1, 7, 3]
    result = search(engine, js_series(a), js_series(b), minLag=0, maxLag=0, minPairs=3,
                    start="2020-01-02", end="2020-01-05")
    assert result["baseline"]["r"] == pytest.approx(pd.Series(a[1:5]).corr(pd.Series(b[1:5])))
    assert result["baseline"]["n"] == 4
    assert result["baseline"]["first"] == "2020-01-02"
    assert result["baseline"]["last"] == "2020-01-05"


def test_steps_and_no_overlap(engine):
    result = search(engine, js_series(list(range(20))), js_series(list(range(20)), shift=500),
                    minLag=-4, maxLag=4, step=3)
    assert [row["offset"] for row in result["rows"]] == [-4, -1, 2]
    assert all(row["n"] == 0 and row["first"] is None and row["r"] is None for row in result["rows"])


@pytest.mark.parametrize("data", [
    {"dates": ["2020-01-01", "2020-01-01"], "values": [1, 2]},
    {"dates": ["2020-02-30"], "values": [1]},
    {"dates": ["2020-01-01"], "values": [None]},
])
def test_bad_dates_duplicates_or_null_values_are_rejected(engine, data):
    with pytest.raises(Exception):
        search(engine, data, js_series([1, 2, 3]))


@pytest.mark.parametrize("options", [
    {"step": 0}, {"minLag": 10, "maxLag": -10}, {"minPairs": 2},
    {"minLag": -2000, "maxLag": 2000}, {"minLag": -4000},
    {"start": "2020-03-01", "end": "2020-01-01"},
])
def test_invalid_search_parameters_are_rejected(engine, options):
    with pytest.raises(Exception):
        search(engine, js_series([1, 2, 3]), js_series([1, 2, 3]), **options)


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    path = tmp_path_factory.mktemp("interactive-report")
    cfg = {"data_dir": path / "data", "report_dir": path / "reports", "jobs": ["csi300", "hog_daily"],
           "request_timeout": 1, "job_timeout": 1, "workers": 1, "retries": 0, "overlap_days": 30}
    _, rows, manifest = run(cfg, "2010-01-01", "2026-12-09", offline=True)
    rng = random.Random(41)
    values = [rng.uniform(1, 10) for _ in range(80)]
    a, b = js_series(values), js_series([2 * x + 5 for x in values], -5)
    frames = {"csi300": sample(a["dates"], a["values"]), "hog_daily": sample(b["dates"], b["values"]),
              "hog_in_daily": sample(b["dates"], [1.05 * v for v in b["values"]]),
              "hog_local_daily": sample(b["dates"], [0.98 * v for v in b["values"]]),
              "livestock": sample(a["dates"], [3 * x for x in values]),
              "corn": sample(a["dates"], [100 * x for x in values])}
    mondays = pd.date_range("2015-01-05", periods=80, freq="W-MON").strftime("%Y-%m-%d").tolist()
    frames["hog_weekly"] = sample(mondays, [2 * x + 5 for x in values])
    frames["corn_futures"] = sample(mondays, [100 * x for x in values])
    frames["soymeal_futures"] = sample(mondays, [200 * x for x in values])
    return render(frames, rows, manifest, cfg["report_dir"] / "dashboard.html")


@pytest.fixture
def page(browser, report):
    tab = browser.new_page(viewport={"width": 1440, "height": 1100}, accept_downloads=True)
    tab.goto(report.as_uri(), wait_until="load")
    tab.wait_for_function("document.getElementById('comparison-chart')._fullLayout !== undefined")
    yield tab
    tab.close()


def select_pair(page):
    for key in ["csi300", "hog_daily"]:
        page.locator(f'#curve-picker input[value="{key}"]').check()
    page.select_option("#reference-series", "csi300")
    page.select_option("#target-series", "hog_daily")


def test_default_gallery_is_separate_and_classified(page):
    assert page.locator(".single-series").count() == 26
    assert page.locator('.data-group[data-category="macro"] .single-series').count() == 8
    assert page.locator('.data-group[data-category="domain"] [data-series="livestock"]').count() == 1
    assert page.locator('.data-group[data-category="domain"] [data-series="hog_futures"]').count() == 1
    assert page.locator('.data-group[data-category="domain"] [data-series="hog_grain_ratio"]').count() == 1
    assert page.locator('.data-group[data-category="domain"] [data-series="hog_in_grain_ratio"]').count() == 1
    assert page.locator('.data-group[data-category="domain"] [data-series="hog_local_grain_ratio"]').count() == 1
    assert page.locator('.data-group[data-category="domain"] [data-series="hog_corn_futures_ratio"]').count() == 1
    assert page.locator('.data-group[data-category="domain"] [data-series="hog_futures_corn_ratio"]').count() == 1
    assert page.locator('.data-group[data-category="domain"] [data-series="corn_futures"]').count() == 1
    assert page.locator('.data-group[data-category="domain"] [data-series="soymeal_futures"]').count() == 1
    assert page.locator(".single-series .js-plotly-plot").evaluate_all("plots=>plots.every(p=>p.data.length<=1)")
    assert page.locator("#comparison-chart").evaluate("p=>p.data.length") == 0


@pytest.mark.parametrize("ratio_key,hog_key,corn_key", [
    ("hog_grain_ratio", "hog_daily", "corn"),
    ("hog_in_grain_ratio", "hog_in_daily", "corn"),
    ("hog_local_grain_ratio", "hog_local_daily", "corn"),
    ("hog_corn_futures_ratio", "hog_weekly", "corn_futures"),
])
def test_hog_grain_ratio_is_selectable_and_usable_by_worker(page, ratio_key, hog_key, corn_key):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    catalog = page.locator("#research-series").evaluate("p=>JSON.parse(p.textContent)")
    items = {item["key"]: item for item in catalog}
    hog = dict(zip(items[hog_key]["dates"], items[hog_key]["values"]))
    corn = dict(zip(items[corn_key]["dates"], items[corn_key]["values"]))
    ratio = items[ratio_key]
    assert ratio["dates"] == sorted(hog.keys() & corn.keys())
    assert ratio["values"] == pytest.approx([hog[d] / (corn[d] / 1000) for d in ratio["dates"]])
    for key in [ratio_key, hog_key]:
        page.locator(f'#curve-picker input[value="{key}"]').check()
    page.select_option("#reference-series", ratio_key)
    page.select_option("#target-series", hog_key)
    axes = page.locator("#comparison-chart").evaluate("p=>({x:p.data.map(t=>t.xaxis),y:p.data.map(t=>t.yaxis)})")
    assert axes == {"x": ["x", "x2"], "y": ["y", "y2"]}
    page.fill("#lag-min", "0"); page.fill("#lag-max", "0")
    page.click("#search-lag")
    page.wait_for_function("!document.getElementById('search-lag').disabled")
    assert "无有效结果" not in page.locator("#lag-summary").inner_text()
    assert not page.locator("#apply-lag").is_disabled()
    assert not errors


def test_hog_futures_corn_ratio_is_pure_and_selectable_by_worker(page):
    catalog = page.locator("#research-series").evaluate("p=>JSON.parse(p.textContent)")
    items = {item["key"]: item for item in catalog}
    hog = dict(zip(items["hog_futures"]["dates"], items["hog_futures"]["values"]))
    corn = dict(zip(items["corn_futures"]["dates"], items["corn_futures"]["values"]))
    ratio = items["hog_futures_corn_ratio"]
    assert ratio["dates"] == sorted(hog.keys() & corn.keys())
    assert ratio["values"] == pytest.approx([hog[d] / corn[d] for d in ratio["dates"]])
    assert DERIVED_SPECS["hog_futures_corn_ratio"].name.startswith("生猪/玉米期货比价")
    assert "无越品折算" in DERIVED_SPECS["hog_futures_corn_ratio"].source


def test_selected_curves_have_independent_xy_and_manual_shift(page):
    select_pair(page)
    page.locator('input[data-key="hog_daily"][data-field="offset"]').fill("7")
    page.locator('input[data-key="hog_daily"][data-field="offset"]').dispatch_event("change")
    axes = page.locator("#comparison-chart").evaluate("p=>({x:p.data.map(t=>t.xaxis),y:p.data.map(t=>t.yaxis),original:p.data[1].customdata[0],display:p.data[1].x[0],value:p.data[1].y[0],matches:p.layout.xaxis2.matches})")
    assert axes["x"] == ["x", "x2"] and axes["y"] == ["y", "y2"]
    assert (pd.Timestamp(axes["display"]) - pd.Timestamp(axes["original"])).days == 7
    assert axes.get("matches") is None
    start = page.locator('input[data-key="hog_daily"][data-field="xmin"]')
    start.fill("2020-01-10"); start.dispatch_event("change")
    assert page.locator("#comparison-chart").evaluate("p=>p.layout.xaxis2.range[0]") == "2020-01-10"
    assert page.locator("#comparison-chart").evaluate("p=>p.layout.xaxis.range[0]") != "2020-01-10"
    page.click("#reset-axes")
    assert page.locator('input[data-key="hog_daily"][data-field="offset"]').input_value() == "0"


def test_worker_search_apply_download_and_invalidate(page, tmp_path):
    select_pair(page)
    page.fill("#lag-min", "-10"); page.fill("#lag-max", "10")
    page.click("#search-lag")
    page.wait_for_function("!document.getElementById('apply-lag').disabled")
    assert "offset=5天，r=1.000000" in page.locator("#lag-summary").inner_text()
    page.click("#apply-lag")
    assert page.locator('input[data-key="hog_daily"][data-field="offset"]').input_value() == "5"
    with page.expect_download() as downloading:
        page.click("#download-lags")
    output = tmp_path / "lags.csv"
    downloading.value.save_as(output)
    csv = pd.read_csv(output)
    assert len(csv) == 21 and csv.loc[csv["offset_days"] == 5, "pearson_r"].iloc[0] == pytest.approx(1)
    assert set(csv["transform"]) == {"difference"}
    with page.expect_download() as downloading:
        page.click("#download-shifted")
    output = tmp_path / "shifted.csv"
    downloading.value.save_as(output)
    csv = pd.read_csv(output)
    target = csv.loc[csv["series"] == "hog_daily"]
    assert set(target["offset_days"]) == {5}
    assert ((pd.to_datetime(target["display_date"]) - pd.to_datetime(target["original_date"])).dt.days == 5).all()
    page.fill("#min-pairs", "100")
    page.locator("#min-pairs").dispatch_event("change")
    assert page.locator("#apply-lag").is_disabled()
    page.click("#search-lag")
    page.wait_for_function("!document.getElementById('search-lag').disabled")
    assert "无有效结果" in page.locator("#lag-summary").inner_text()
    assert page.locator("#apply-lag").is_disabled()


def test_four_curves_retain_four_distinct_axes(page):
    for key in ["csi300", "hog_daily", "livestock", "corn"]:
        page.locator(f'#curve-picker input[value="{key}"]').check()
    axes = page.locator("#comparison-chart").evaluate("p=>({x:p.data.map(t=>t.xaxis),y:p.data.map(t=>t.yaxis)})")
    assert axes == {"x": ["x", "x2", "x3", "x4"], "y": ["y", "y2", "y3", "y4"]}


def test_apply_minimum_with_nonzero_reference_offset_and_reset_x_window(page):
    select_pair(page)
    page.fill("#lag-min", "-10"); page.fill("#lag-max", "10")
    page.click("#search-lag")
    page.wait_for_function("!document.getElementById('apply-lag').disabled")
    page.select_option("#lag-objective", "minimum")
    profile = page.locator("#lag-profile").evaluate("p=>p.layout.shapes[0].x0")
    reference = page.locator('input[data-key="csi300"][data-field="offset"]')
    reference.fill("20"); reference.dispatch_event("change")
    xmin = page.locator('input[data-key="hog_daily"][data-field="xmin"]')
    xmin.fill("2020-01-10"); xmin.dispatch_event("change")
    page.click("#apply-lag")
    assert page.locator('input[data-key="hog_daily"][data-field="offset"]').input_value() == str(20 + profile)
    assert page.locator('input[data-key="hog_daily"][data-field="xmin"]').input_value() == ""
    assert page.locator("#comparison-chart").evaluate("p=>p.layout.xaxis.range.join()==p.layout.xaxis2.range.join()")


def test_narrow_layout_and_empty_reference_offset_are_safe(page):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    select_pair(page)
    page.fill("#lag-min", "-10"); page.fill("#lag-max", "10")
    page.click("#search-lag")
    page.wait_for_function("!document.getElementById('apply-lag').disabled")
    reference = page.locator('input[data-key="csi300"][data-field="offset"]')
    reference.fill(""); reference.dispatch_event("change")
    page.click("#apply-lag")
    assert "整数" in page.locator("#comparison-message").inner_text()
    page.set_viewport_size({"width": 650, "height": 1000})
    page.wait_for_function("document.getElementById('lag-profile')._fullLayout.width < 700")
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    assert not errors