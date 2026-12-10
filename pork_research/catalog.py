"""显式数据口径；不同来源/期限/回报类型不拼接。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SeriesSpec:
    key: str
    name: str
    unit: str
    source: str
    url: str
    frequency: str
    stale_days: int
    kind: str = "level"
    category: str = "domain"


SPECS = {
    s.key: s for s in [
        SeriesSpec("hog_futures", "生猪期货主力连续（DCE·新浪）", "元/吨", "新浪财经 futures_main_sina；大商所生猪主力连续，合约滚动拼接序列", "https://vip.stock.finance.sina.com.cn/quotes_service/view/qihuohangqing.html#titlePos_0", "交易日", 7),
        SeriesSpec("hog_weekly", "行情宝生猪成交均价（周频）", "元/公斤", "行情宝", "https://hqb.nxin.com/pigindex/index.shtml", "周频", 14),
        SeriesSpec("hog_daily", "全国外三元生猪价格", "元/公斤", "玄田数据/中国养猪网", "https://zhujia.zhuwang.com.cn", "日频候选", 5),
        SeriesSpec("hog_in_daily", "全国内三元生猪价格", "元/公斤", "玄田数据/中国养猪网", "https://zhujia.zhuwang.com.cn", "日频候选", 5),
        SeriesSpec("hog_local_daily", "全国土杂猪生猪价格", "元/公斤", "玄田数据/中国养猪网", "https://zhujia.zhuwang.com.cn", "日频候选", 5),
        SeriesSpec("pork_wholesale", "猪肉批发价（已废弃·上游停止更新）", "源站原值（已废弃）", "玄田数据/中国养猪网", "https://zhujia.zhuwang.com.cn", "已废弃", 999),
        SeriesSpec("corn", "玉米现货（玄田·日频）", "元/吨", "玄田数据/中国养猪网", "https://zhujia.zhuwang.com.cn/maizeprice.shtml", "日频候选", 7),
        SeriesSpec("corn_futures", "玉米期货主力连续（DCE·新浪）", "元/吨", "新浪财经 futures_main_sina；大商所玉米主力连续，合约滚动拼接序列", "https://vip.stock.finance.sina.com.cn/quotes_service/view/qihuohangqing.html#titlePos_0", "交易日", 7),
        SeriesSpec("soymeal_futures", "豆粕期货主力连续（DCE·新浪）", "元/吨", "新浪财经 futures_main_sina；大商所豆粕主力连续，合约滚动拼接序列", "https://vip.stock.finance.sina.com.cn/quotes_service/view/qihuohangqing.html#titlePos_0", "交易日", 7),
        SeriesSpec("livestock", "申万养殖业 801017（价格指数）", "点", "申万宏源研究", "https://www.swsresearch.com/institute_sw/allIndex/releasedIndex", "交易日", 7, "price"),
        SeriesSpec("csi300", "沪深300 000300（价格指数）", "点", "中证指数", "https://www.csindex.com.cn/zh-CN/indices/index-detail/000300", "交易日", 7, "price", "macro"),
        SeriesSpec("csi_pe", "沪深300滚动市盈率（中证口径）", "倍", "中证指数", "https://www.csindex.com.cn/zh-CN/indices/index-detail/000300", "交易日", 7, category="macro"),
        SeriesSpec("csi_dividend", "沪深300股息率2（计算用股本）", "%", "中证指数", "https://www.csindex.com.cn/zh-CN/indices/index-detail/000300", "近期交易日", 7, category="macro"),
        SeriesSpec("treasury_yield", "中债国债收益率曲线 · 10年", "%", "中国债券信息网", "https://yield.chinabond.com.cn/cbweb-pbc-web/pbc/historyQuery", "工作日", 7, category="macro"),
        SeriesSpec("treasury_price", "中债7—10年国债净价指数", "点", "中国债券信息网", "https://yield.chinabond.com.cn/cbweb-mn/indices/single_index_query", "工作日", 7, "price", "macro"),
        SeriesSpec("treasury_wealth", "中债7—10年国债财富指数（含息）", "点", "中国债券信息网", "https://yield.chinabond.com.cn/cbweb-mn/indices/single_index_query", "工作日", 7, "wealth", "macro"),
    ]
}

JOB_SERIES = {key: (key,) for key in SPECS if key != "csi_pe"}
JOB_SERIES["csi300"] = ("csi300", "csi_pe")

GROUPS = {
    "macro": ("宏观经济数据", "当前含宽基市场、估值、利率及股债利差；尚未接入GDP、CPI等宏观统计。"),
    "domain": ("特定领域数据 · 生猪与养殖", "猪价、饲料原料、养殖业指数及行业相对比值；各曲线独立展示，不拼接。"),
}

DERIVED_SPECS = {
    "earnings_spread_pp": SeriesSpec("earnings_spread_pp", "股债利差（1/PE(TTM) − 10年国债收益率）", "百分点", "沪深300 PE(TTM)与10年国债收益率的同日观测计算", "", "同日交集", 7, category="macro"),
    "dividend_spread_pp": SeriesSpec("dividend_spread_pp", "股息率利差（股息率2 − 国债收益率%）", "百分点", "同日原始观测计算", "", "同日交集", 7, category="macro"),
    "relative_price": SeriesSpec("relative_price", "养殖业 / 沪深300（原始比值）", "比值", "同日原始观测计算", "", "同日交集", 7),
    "hog_grain_ratio": SeriesSpec("hog_grain_ratio", "猪粮比（计算值·外三元）", "比值（倍）", "全国外三元猪价（元/公斤）÷（玉米价格（元/吨）/1000）；行业口径，非官方猪粮比价", "https://zhujia.zhuwang.com.cn/", "同日交集", 7),
    "hog_in_grain_ratio": SeriesSpec("hog_in_grain_ratio", "猪粮比（计算值·内三元）", "比值（倍）", "全国内三元猪价（元/公斤）÷（玉米价格（元/吨）/1000）；行业口径，非官方猪粮比价", "https://zhujia.zhuwang.com.cn/", "同日交集", 7),
    "hog_local_grain_ratio": SeriesSpec("hog_local_grain_ratio", "猪粮比（计算值·土杂猪）", "比值（倍）", "全国土杂猪价格（元/公斤）÷（玉米价格（元/吨）/1000）；行业口径，非官方猪粮比价", "https://zhujia.zhuwang.com.cn/", "同日交集", 7),
    "hog_corn_futures_ratio": SeriesSpec("hog_corn_futures_ratio", "生猪/玉米期货主力连续比值（研究）", "比值（倍）", "行情宝生猪成交均价（元/公斤）÷（大商所玉米主力连续收盘价（元/吨）/1000）；跨来源期货研究比值，非官方猪粮比价", "https://vip.stock.finance.sina.com.cn/quotes_service/view/qihuohangqing.html#titlePos_0", "周频猪价与期货交易日的同日交集", 14),
    "hog_futures_corn_ratio": SeriesSpec("hog_futures_corn_ratio", "生猪/玉米期货比价（DCE主力连续·日频）", "比值（倍）", "大商所生猪期货主力连续（元/吨）÷ 大商所玉米期货主力连续（元/吨）；同市场同日频期货比价，无越品折算", "https://vip.stock.finance.sina.com.cn/quotes_service/view/qihuohangqing.html#titlePos_0", "交易日", 7),
    "hog_weekly_daily": SeriesSpec("hog_weekly_daily", "行情宝生猪成交均价（周频线性插值·日频）", "元/公斤", "行情宝周频原始均价按自然日线性插值补全，方便后期跨序列统一对齐", "https://hqb.nxin.com/pigindex/index.shtml", "日频插值", 7),
    "hog_weekly_corn_futures_ratio_daily": SeriesSpec("hog_weekly_corn_futures_ratio_daily", "生猪(周频插值)/玉米期货主力比值（日频研究）", "比值（倍）", "行情宝生猪成交均价日频插值（元/公斤）÷（大商所玉米主力连续收盘价（元/吨）/1000）；日频统一对齐研究比值", "https://vip.stock.finance.sina.com.cn/quotes_service/view/qihuohangqing.html#titlePos_0", "日频对齐", 7),
}


def date_windows(start: str, end: str, days: int = 300):
    """默认300天；国债HTML接口使用更小的90天窗口。"""
    import pandas as pd

    if days < 1:
        raise ValueError("窗口必须为正整数")
    cursor, stop = pd.Timestamp(start), pd.Timestamp(end)
    while cursor <= stop:
        right = min(cursor + pd.Timedelta(days=days - 1), stop)
        yield cursor.strftime("%Y%m%d"), right.strftime("%Y%m%d")
        cursor = right + pd.Timedelta(days=1)