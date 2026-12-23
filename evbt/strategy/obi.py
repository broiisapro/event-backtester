"""Order-book imbalance: lean towards the side with more waiting, for some seconds."""

from typing import NamedTuple

from evbt.config import ObiConfig
from evbt.events import BookSide, FillEvent, Instrument, Side
from evbt.protocols import BookView, L2Context


def imbalance(book: BookView, levels: int) -> float | None:
    """``(bids - asks) / (bids + asks)`` of the lots in the best ``levels`` of each side.

    From -1, only asks, to 1, only bids. None if either side is empty, because there is
    no price to trade at then.
    """
    bids = sum(size for _, size in book.levels("bid", levels))
    asks = sum(size for _, size in book.levels("ask", levels))
    if not bids or not asks:
        return None
    return (bids - asks) / (bids + asks)


class _Quote(NamedTuple):
    order_id: int
    side: Side
    price_ticks: int
    lots: int


class OrderBookImbalance:
    """Holds ``size`` long while the bids outweigh the asks, and short the other way round.

    At each step, for each asset:

    1. If the imbalance is at least ``threshold``, the target is long. At ``-threshold``
       or below it is short. In between, the last target stands until ``horizon_s`` seconds
       after the imbalance last called for it. Then the target is to hold nothing.
    2. If the position isn't the target, one limit order for the difference waits at the
       best price of its own side. It never crosses the spread.
    3. An order that still fits stays where it is, and keeps its place in the queue. It is
       replaced if the best price has moved or the difference is another one.

    An order can fill while its cancellation is on the way, and so can the one replacing
    it. The position can then be past the target by one order, which the next step corrects.
    """

    def __init__(self, config: ObiConfig) -> None:
        self._config = config
        self._targets: dict[str, tuple[int, int]] = {}
        """Direction (1 or -1) and when the imbalance last called for it."""
        self._quotes: dict[str, _Quote] = {}

    def on_fill(self, ctx: L2Context, fill: FillEvent) -> None:
        """Keep count of what's left of the waiting order."""
        quote = self._quotes.get(fill.symbol)
        if quote is not None and quote.order_id == fill.order_id:
            left = quote.lots - ctx.instrument(fill.symbol).lots(fill.qty)
            if left:
                self._quotes[fill.symbol] = quote._replace(lots=left)
            else:
                del self._quotes[fill.symbol]

    def on_bar(self, ctx: L2Context) -> None:
        """Work out the target of each asset, and have the right order waiting."""
        for symbol in ctx.universe():
            book, instrument = ctx.book(symbol), ctx.instrument(symbol)
            target = self._direction(symbol, book, ctx.now) * instrument.lots(self._config.size)
            self._work_towards(ctx, symbol, target - _lots_held(ctx, symbol, instrument))

    def _direction(self, symbol: str, book: BookView, now: int) -> int:
        value = imbalance(book, self._config.levels)
        if value is not None and abs(value) >= self._config.threshold:
            self._targets[symbol] = (1 if value > 0 else -1, now)
        direction, since = self._targets.get(symbol, (0, now))
        return direction if now - since < self._config.horizon_s * 1_000_000 else 0

    def _work_towards(self, ctx: L2Context, symbol: str, missing: int) -> None:
        side: Side = "buy" if missing > 0 else "sell"
        own_side: BookSide = "bid" if missing > 0 else "ask"
        best = ctx.book(symbol).best(own_side) if missing else None
        quote = self._quotes.get(symbol)
        if quote is not None:
            if best is not None and quote[1:] == (side, best[0], abs(missing)):
                return
            ctx.cancel_order(quote.order_id)
            del self._quotes[symbol]
        if best is not None:
            instrument = ctx.instrument(symbol)
            order_id = ctx.submit_order(
                symbol, side, instrument.qty(abs(missing)), "limit", instrument.price(best[0])
            )
            self._quotes[symbol] = _Quote(order_id, side, best[0], abs(missing))


def _lots_held(ctx: L2Context, symbol: str, instrument: Instrument) -> int:
    units = ctx.positions.get(symbol, 0.0)
    return instrument.lots(units) if units >= 0 else -instrument.lots(-units)
