"""Unit-free monthly signal for 516670. Month keys are (year, month)."""
from decimal import Decimal, InvalidOperation


def monthly_alpha(year, month, closes):
    """Return (alpha, status); read only the 13 preceding calendar months."""
    if not 1 <= month <= 12:
        raise ValueError('invalid decision month')
    prices = []
    for lag in range(1, 14):
        y, m = divmod(12 * year + month - 1 - lag, 12)
        try:
            p = Decimal(str(closes[y, m + 1]))
        except (KeyError, InvalidOperation):
            return Decimal(0), 'missing_data'
        if not p.is_finite() or p <= 0:
            return Decimal(0), 'invalid_data'
        prices.append(p)
    low, high = min(prices[1:]), max(prices[1:])
    if high == low:
        return Decimal(0), 'flat_reference'
    raw = (high + low - 2 * prices[0]) / (high - low)
    return min(Decimal(1), max(Decimal(-1), raw)), 'ok'