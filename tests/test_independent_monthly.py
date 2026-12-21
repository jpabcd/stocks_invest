from datetime import date
from decimal import Decimal

from tools.independent_dca.candidate import amount
from tools.independent_dca.review import FEE, UNIT, replay
import pytest


def test_limits_and_missing_observations():
    assert amount(100, 40, [10] * 60) == 30
    assert amount(100, 100, [10] * 59 + [1]) == 100
    assert amount(100, 100, [10] * 59 + [20]) == 50
    assert amount(10, 10, [None, 5]) == Decimal('7.50')
    assert amount(10, 10, [2, None]) == 0
    assert amount(None, 10, [2]) == 0


def test_replay_hides_fill_and_charges_both_sides():
    seen = []

    def buy(budget, cash, history):
        seen.append(history)
        return cash

    rows = [(date(2020, m, 2), p) for m, p in enumerate([8, 10, 10], 1)]
    value, dd = replay(rows, [('02', [1]), ('03', [2])], buy)
    assert seen == [[8], [8, 10]]
    assert value == pytest.approx(2 * UNIT * (1 - FEE) / (1 + FEE))
    first_nav = (1 - FEE) / (1 + FEE)
    assert dd == pytest.approx(1 - value / (UNIT + UNIT / first_nav))