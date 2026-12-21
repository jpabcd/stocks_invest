"""Frozen monthly cash envelope, inclusive of fees. No evaluation dependencies."""
from decimal import Decimal, ROUND_DOWN
from statistics import median


def amount(budget, cash, closes):
    """Cash includes this month's deposit; closes are ordered, through prior close."""
    def positive(value):
        try:
            x = Decimal(str(value))
            return x if x.is_finite() and x > 0 else None
        except ArithmeticError:
            return None

    b, c = positive(budget), positive(cash)
    window = [positive(x) for x in closes[-60:]]
    if not b or not c or not window or window[-1] is None:
        return Decimal('0.00')
    fraction = Decimal('.75')
    if len(window) == 60 and all(x is not None for x in window):
        m = median(window)
        fraction = min(1, max(Decimal('.5'), fraction + (m - window[-1]) / m))
    return (min(b, c) * fraction).quantize(Decimal('.01'), rounding=ROUND_DOWN)