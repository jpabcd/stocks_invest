"""Candidate for 516670: same-week hog/corn spot ratio, not ETF price rank."""
import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

CN = timezone(timedelta(hours=8))
REPORTS = Path(__file__).resolve().parents[1] / 'reports'


def known_prices(path, asof):
    """Use retrieval as a conservative availability bound for this exact version."""
    if asof.tzinfo is None:
        raise ValueError('asof requires timezone')
    seen = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            day = date.fromisoformat(r['date'])
            retrieved = datetime.fromisoformat(r['retrieved_at'])
            if retrieved.tzinfo is None or retrieved > asof or day > asof.astimezone(CN).date():
                continue
            v = Decimal(r['value'])
            if v.is_finite() and v > 0 and (day not in seen or seen[day][0] < retrieved):
                seen[day] = (retrieved, v)
    return {d: v for d, (_, v) in seen.items()}


def score(ratios, decision_day):
    past = {k:v for k,v in ratios.items() if k <= decision_day}
    if not past:
        return {'alpha': 0, 'status': 'unavailable'}
    t = max(past); r = past[t]
    prior = [v for k,v in past.items() if t-timedelta(weeks=156) <= k < t]
    previous = past.get(t-timedelta(weeks=4))
    if (decision_day-t).days > 14 or previous is None or len(prior)<104:
        return {'alpha': 0, 'status': 'incomplete_or_stale'}
    p = sum((v < r) + .5*(v == r) for v in prior)/len(prior)
    direction = 1 if p <= .25 else -1 if p >= .75 else 0
    trend = (r > previous) - (r < previous)
    return dict(alpha=direction*(.5+direction*trend/4), status='ok', week=t.isoformat(),
                ratio=float(r), four_weeks_ago=float(previous), percentile=p, n=len(prior))


def observed(asof):
    hog = known_prices(REPORTS/'hog_weekly.csv', asof)
    corn = known_prices(REPORTS/'corn_spot_weekly.csv', asof)
    return score({d:hog[d]*1000/corn[d] for d in hog.keys() & corn.keys()}, asof.astimezone(CN).date())