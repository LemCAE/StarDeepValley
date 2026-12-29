"""One purchase, one planting, deterministic daily care until season end."""
from stardeep.knowledge.crops import SeedOffer


def execute_batch(offer: SeedOffer, day: int, cash: int, plots: int):
    """Return the realized cash delta and harvest dates for a feasible batch."""
    qty = offer.quantity(cash, plots)
    if qty < 1 or not 1 <= day <= 28:
        raise ValueError("Expected a feasible purchase on a valid day")
    balance = cash - qty * offer.price
    remaining = offer.growth
    dates = []
    for morning in range(day + 1, 29):
        remaining -= 1
        if remaining:
            continue
        dates.append(morning)
        balance += qty * offer.minimum * offer.sell
        if offer.regrow <= 0:
            break
        remaining = offer.regrow
    return balance - cash, dates
