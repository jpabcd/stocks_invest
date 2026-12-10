"""516670 planning only: signed yuan envelope, not a fill or a return forecast."""
from decimal import Decimal, InvalidOperation, ROUND_DOWN


def signed_order(target_yuan, available_cash, sellable_etf_value, *, buy_room=None):
    """Buy cap includes fees; sell cap is gross value. None means unavailable."""
    try:
        target, cash, held = (Decimal(str(v)) for v in
                              (target_yuan, available_cash, sellable_etf_value))
        room = cash if buy_room is None else Decimal(str(buy_room))
        if not all(v.is_finite() for v in (target, cash, held, room)) or min(cash, held) < 0:
            return None
        return min(cash, max(Decimal(0), room), max(-held, target)).quantize(
            Decimal('.01'), rounding=ROUND_DOWN)
    except InvalidOperation:
        return None