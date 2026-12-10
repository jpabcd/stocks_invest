"""Frozen 2026-12 proxy study. --refresh stores vendor month ends, not ETF backfill."""
import csv
import json
import math
import re
import statistics as st
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from .alpha import monthly_alpha

SNAP = Path(__file__).resolve().parents[1] / 'data/alpha_snapshots/proxy_months_202611.csv'
END = '2026-11-30'


def monthends(rows):
    out = {}
    for day, value in sorted(rows):
        if day > END:
            continue
        v = float(value)
        if not math.isfinite(v) or v <= 0:
            raise ValueError(f'Bad observation {day}')
        out[day[:7]] = (day, v)
    return out


def download():
    s = requests.Session()

    def get(url, **params):
        r = s.get(url, params=params, timeout=30)
        r.raise_for_status()
        return r

    series = {}
    for code, start in [('930707', '20150713'), ('H20707', '20210301')]:
        rows = get('https://www.csindex.com.cn/csindex-home/perf/index-perf',
                   indexCode=code, startDate=start, endDate='20261130').json()['data']
        assert rows and all(r['indexCode'] == code for r in rows)
        series[code] = monthends((datetime.strptime(r['tradeDate'], '%Y%m%d').date().isoformat(), r['close'])
                                  for r in rows if r['tradeDate'] >= start)
    text = get('https://fund.eastmoney.com/pingzhongdata/516670.js').text
    assert re.search(r'fS_code\s*=\s*"516670"', text)
    nav = json.loads(re.search(r'var Data_netWorthTrend\s*=\s*(\[.*?\]);', text)[1])
    tz = timezone(timedelta(hours=8))
    navrows = [(datetime.fromtimestamp(r['x']/1000, tz).date().isoformat(), r) for r in nav]
    if any(r.get('unitMoney') for d, r in navrows if d <= END):
        raise ValueError('Corporate action: verify reinvested NAV before scoring')
    # NAV can also be published on a non-trading accounting year/half-year end.
    # Select the actual NAV observation on the index month-end; never forward-fill.
    index_dates = {d for d, _ in series['H20707'].values()}
    series['NAV'] = monthends((d, r['y']) for d, r in navrows if d in index_dates)
    bars = get('https://web.ifzq.gtimg.cn/appstock/app/fqkline/get',
               param='sh516670,month,2021-01-01,2026-11-30,120,').json()['data']['sh516670']['month']
    series['ETF'] = monthends((b[0], b[2]) for b in bars)
    if not all('2026-11' in v for v in series.values()):
        raise ValueError('Incomplete endpoint')
    with SNAP.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f); w.writerow(['series', 'date', 'value'])
        for code, data in series.items():
            w.writerows((code, d, v) for d, v in data.values())


def study():
    series = {}
    with SNAP.open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            d = datetime.fromisoformat(r['date']); k = d.year*12+d.month-1
            series.setdefault(r['series'], {})[k] = (d.date(), float(r['value']))
    def ym(k):
        y, m = divmod(k, 12); return y, m+1

    def compare(left, right):
        a, b = series[left], series[right]
        same = {k for k in a.keys() & b.keys() if a[k][0] == b[k][0]}
        keys = sorted(k for k in same if k-1 in same)
        ar = [a[k][1]/a[k-1][1]-1 for k in keys]; br = [b[k][1]/b[k-1][1]-1 for k in keys]
        if len(keys) < 24:
            return dict(n=len(keys), passed=False)
        roll = [st.correlation(ar[i:i+24], br[i:i+24]) for i in range(len(keys)-23) if keys[i+23]-keys[i]==23]
        rho = st.correlation(ar,br); te = st.stdev(x-y for x,y in zip(ar,br))*math.sqrt(12)
        run60 = any(keys[i+59]-keys[i]==59 for i in range(len(keys)-59))
        share = sum(x >= .90 for x in roll)/len(roll) if roll else 0
        return dict(n=len(keys), first=ym(keys[0]), last=ym(keys[-1]), rho=rho, tracking_error=te,
                    rolling_min=min(roll, default=None), rolling_share=share,
                    passed=bool(roll and run60 and rho>=.95 and te<=.04 and min(roll)>=.85 and share>=.90))

    price = {c:{ym(k):v for k,(_,v) in series[c].items()} for c in ('930707','ETF')}
    signals = {c:str(monthly_alpha(2026,12,p)[0]) for c,p in price.items()}
    groups = {'positive': [], 'negative': [], 'neutral': []}
    index = series['930707']
    for k in sorted(index):
        if k >= 2021*12+2 or k-1 not in index:  # stop before fund inception month
            continue
        a,status = monthly_alpha(*ym(k), price['930707'])
        if status == 'ok':
            groups['positive' if a>0 else 'negative' if a<0 else 'neutral'].append(index[k][1]/index[k-1][1]-1)
    return dict(total_return_vs_nav=compare('H20707','NAV'), price_vs_etf=compare('930707','ETF'),
                december_alpha=signals, pre_etf_next_index_return={g:{'months':len(v),'mean':st.mean(v) if v else None} for g,v in groups.items()})


if __name__ == '__main__':
    if '--refresh' in sys.argv:
        download()
    print(json.dumps(study(), indent=2, allow_nan=False))