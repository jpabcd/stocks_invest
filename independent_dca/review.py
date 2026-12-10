"""Frozen anonymous cash-order replay. Index observations are indicative only."""
import csv
import json
from datetime import date
from itertools import groupby
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = '2016-01', '2025-12'
UNIT, FEE = 10000, .001  # arbitrary unit scale in yuan, not a personal budget


def load():
    with (ROOT / 'reports' / 'csi300.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = [(date.fromisoformat(r['date']), float(r['value'])) for r in csv.DictReader(f)]
    if not rows or any(not isfinite(p) or p <= 0 for _, p in rows):
        raise ValueError('Missing or invalid index price')
    if any(a[0] >= b[0] for a, b in zip(rows, rows[1:])):
        raise ValueError('Duplicate or unordered dates')
    return rows


def replay(rows, months, order):
    cash, qty, units, nav, peak, dd = 0., 0., 0., 1., 1., 0.
    prices = [p for _, p in rows]
    for _, indices in months:
        for j, i in enumerate(indices):
            price = prices[i]
            if j == 0:
                cash += UNIT
                units += UNIT / nav
                gross = float(order(UNIT, cash, prices[max(0, i-60):i]))
                if not isfinite(gross) or not 0 <= gross <= cash:
                    raise ValueError('Invalid order')
                cash -= gross
                qty += gross / ((1 + FEE) * price)
            value = cash + qty * price * (1 - FEE)
            nav = value / units
            peak = max(peak, nav)
            dd = max(dd, 1 - nav / peak)
    return value, dd


def review(rows, candidate):
    def key(i):
        return rows[i][0].isoformat()[:7]

    months = [(m, list(g)) for m, g in groupby(range(len(rows)), key) if START <= m <= END]
    if len(months) != 120:
        raise ValueError('Insufficient monthly observations; do not shorten evaluation')

    def compare(sample):
        v, dd = replay(rows, sample, candidate)
        b, bd = replay(rows, sample, lambda _, cash, __: cash)
        fixed, _ = replay(rows, sample, lambda budget, cash, _: .75 * min(budget, cash))
        return dict(gain=v / b - 1, candidate_dd=dd, baseline_dd=bd,
                    gain_vs_fixed_75=v / fixed - 1, candidate_value=v, baseline_value=b)

    return {'status': 'INSUFFICIENT_VERIFIED_ETF_DATA', 'type': 'retrospective_index_proxy',
            'months': len(months), 'full': compare(months), 'first_half': compare(months[:60]),
            'second_half': compare(months[60:])}


if __name__ == '__main__':
    from .candidate import amount
    print(json.dumps(review(load(), amount), indent=2, allow_nan=False))