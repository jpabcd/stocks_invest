from datetime import date, timedelta

from tools.independent_dca.cycle_alpha import score


def test_three_cycle_states_and_future_exclusion():
    t = date(2026, 12, 7)
    series = {t-timedelta(weeks=i): 6 for i in range(157)}
    assert score(series, t)['alpha'] == 0
    series[t] = 4
    series[t+timedelta(weeks=1)] = 100
    assert score(series, t)['alpha'] == .25
    series[t-timedelta(weeks=4)] = 3
    assert score(series, t)['alpha'] == .75
    series[t] = 10
    assert score(series, t)['alpha'] == -.25
    del series[t-timedelta(weeks=4)]
    assert score(series, t)['status'] != 'ok'