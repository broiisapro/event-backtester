"""What a large order costs by moving the price against itself.

The square-root rule: an order for a share ``q`` of a day's volume moves the price by about
``y * daily volatility * sqrt(q)``. Four times the size costs twice as much per unit.

Volume and volatility are those of the days before the order: ``past_market`` looks them up.
"""

import math
from itertools import pairwise
from typing import NamedTuple, Protocol

from evbt.protocols import DataHandler
from evbt.risk.vol_target import realized_vol

_SHORTEST_DAY = 23 * 3600 * 1_000_000
"""Microseconds between two daily closes when the clocks go forward."""


class PastVolume(Protocol):
    """What was traded before a time. ``evbt.data.volume.DollarVolume`` is one."""

    def average(self, symbol: str, days: int, asof: int) -> float:
        """USD a day over the last ``days`` days that had ended by ``asof``."""
        ...


class PastMarket(NamedTuple):
    """An asset's market as it was known at one time, for ``impact_cost``."""

    daily_volume_usd: float
    daily_volatility: float


def impact_cost(
    order_usd: float, *, daily_volume_usd: float, daily_volatility: float, y: float
) -> float:
    """The price moved against an order, as a share of the price. 0.001 is 10 bps.

    Multiply by ``order_usd`` for the cost in USD. ``daily_volatility`` is the standard
    deviation of one day's return, not a yearly one. Volume and volatility have to be known
    before the order is sent; this function can't tell, so take them from ``past_market``.

    ``ValueError`` for a volume that is zero or not known, and for any other number that
    can't be. Nobody can say what an order costs without a volume, and free would be the
    worst guess.
    """
    if not (math.isfinite(daily_volume_usd) and daily_volume_usd > 0):
        raise ValueError(f"daily_volume_usd must be above zero, got {daily_volume_usd}")
    others = {"order_usd": order_usd, "daily_volatility": daily_volatility, "y": y}
    for name, value in others.items():
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be zero or more, got {value}")
    return y * daily_volatility * math.sqrt(order_usd / daily_volume_usd)


def past_market(
    symbol: str, asof: int, days: int, *, prices: DataHandler, volumes: PastVolume
) -> PastMarket:
    """Average daily volume and one-day volatility over the ``days`` days up to ``asof``.

    ``asof`` is when the order was sent. The bar that closed at that moment counts, because
    the order was decided with it. Nothing later does: ``LookaheadError`` if ``asof`` is
    later than what ``prices`` has handed out.

    ``ValueError`` if there aren't ``days`` daily returns yet, or the bars are shorter than a
    day. A day without a bar is skipped, so the return over it counts as one day's. Errors
    of ``volumes`` come through as they are.
    """
    if days < 2:
        raise ValueError(f"a volatility needs at least 2 days, got {days}")
    bars = prices.history(symbol, ["ts_close", "close"], days + 1, asof)
    if bars.height <= days:
        raise ValueError(
            f"{symbol}: {days} daily returns need {days + 1} bars, and {bars.height} "
            f"had closed by {asof}"
        )
    closes_at = bars["ts_close"].to_list()
    if any(later - earlier < _SHORTEST_DAY for earlier, later in pairwise(closes_at)):
        raise ValueError(f"{symbol}: impact needs daily bars, and these are shorter than a day")
    return PastMarket(
        daily_volume_usd=volumes.average(symbol, days, asof),
        daily_volatility=realized_vol(bars["close"].to_list(), bars_per_year=1),
    )
