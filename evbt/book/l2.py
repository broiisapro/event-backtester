"""One order book with every price level, kept up to date from an exchange's messages.

``cpp/book.hpp`` has the same rules in C++. Change both together: a test compares them.
"""

from bisect import bisect_left
from itertools import islice

from evbt.events import BookChange, BookSide, BookSnapshot, Level


class _Side:
    """The levels of one side.

    ``keys`` are the prices sorted so that the best comes last: as they are for bids,
    with a minus for asks. Most changes are near the best price, and the end of a list is
    where adding and removing is cheap.
    """

    __slots__ = ("keys", "sign", "sizes")

    def __init__(self, sign: int, levels: tuple[Level, ...] = ()) -> None:
        self.sign = sign
        self.sizes = dict(levels)
        self.keys = sorted(sign * price for price in self.sizes)

    def set(self, price: int, size: int) -> None:
        if size:
            if price not in self.sizes:
                key = self.sign * price
                self.keys.insert(bisect_left(self.keys, key), key)
            self.sizes[price] = size
        elif self.sizes.pop(price, 0):
            del self.keys[bisect_left(self.keys, self.sign * price)]

    def drop_through(self, price: int) -> int:
        """Remove every level at ``price`` or better, and return how many there were."""
        dropped = 0
        while self.keys and self.keys[-1] >= self.sign * price:
            del self.sizes[self.sign * self.keys.pop()]
            dropped += 1
        return dropped


class L2Book:
    """The bids and asks of one asset, in whole ticks and lots.

    It starts empty, and changes before the first snapshot are left out.

    A bid at or above an ask can't last: the two would have traded. If a change leads to
    that, a message about the other side is late or was lost, and the newer level is the
    one to believe. So **the change stands, and the levels it crosses on the other side
    are dropped.** ``dropped_levels`` counts them. A message that lifts the bid before it
    removes the ask therefore ends up right as well. A snapshot that is crossed in itself
    has no newer side, so it raises ``ValueError``.
    """

    def __init__(self) -> None:
        self._symbol: str | None = None
        self._sides: dict[BookSide, _Side] = {"bid": _Side(1), "ask": _Side(-1)}
        self.dropped_levels = 0

    def apply(self, event: BookSnapshot | BookChange) -> None:
        """Take in one event. ``ValueError`` if it's about another asset."""
        if self._symbol is None:
            if isinstance(event, BookChange):
                return
        elif event.symbol != self._symbol:
            raise ValueError(f"this is the book of {self._symbol!r}, not of {event.symbol!r}")
        if isinstance(event, BookSnapshot):
            if event.bids and event.asks and event.bids[0][0] >= event.asks[0][0]:
                raise ValueError(
                    f"{event.symbol}: the snapshot at {event.ts} is crossed, with a bid at "
                    f"{event.bids[0][0]} and an ask at {event.asks[0][0]}"
                )
            self._symbol = event.symbol
            self._sides = {"bid": _Side(1, event.bids), "ask": _Side(-1, event.asks)}
            return
        self._sides[event.side].set(event.price_ticks, event.size_lots)
        if event.size_lots:
            other = self._sides["ask" if event.side == "bid" else "bid"]
            self.dropped_levels += other.drop_through(event.price_ticks)

    def best(self, side: BookSide) -> Level | None:
        """The best price and what waits there, or None if the side is empty."""
        one = self._sides[side]
        if not one.keys:
            return None
        price = one.sign * one.keys[-1]
        return price, one.sizes[price]

    def levels(self, side: BookSide, n: int) -> list[Level]:
        """Up to ``n`` levels, from the best price outwards."""
        one = self._sides[side]
        prices = (one.sign * key for key in islice(reversed(one.keys), n))
        return [(price, one.sizes[price]) for price in prices]

    def size_at(self, side: BookSide, price_ticks: int) -> int:
        """The lots waiting at one price. Zero if there are none."""
        return self._sides[side].sizes.get(price_ticks, 0)
