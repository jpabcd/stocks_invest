"""Monthly livestock-equity cash envelopes, in yuan; not a price forecast."""
from decimal import Decimal, ROUND_DOWN


def envelopes(monthly_remaining, free_cash, industry_limit, existing_exposure):
    """Return (hard ceiling, experimental half-size order), or None if unknown."""
    try:
        b, c, limit, held = map(lambda x: Decimal(str(x)),
                                (monthly_remaining, free_cash, industry_limit, existing_exposure))
    except ArithmeticError:
        return None
    if not all(x.is_finite() and x >= 0 for x in (b, c, limit, held)):
        return None
    ceiling = max(Decimal(0), min(b, c, limit - held))
    return (ceiling.quantize(Decimal('.01'), rounding=ROUND_DOWN),
            (ceiling / 2).to_integral_value(rounding=ROUND_DOWN))