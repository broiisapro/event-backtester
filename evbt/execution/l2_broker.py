"""Fills orders from an order book, with a delay and a place in the queue.

``cpp/broker.cpp`` has the same rules in C++. Change both together: a test compares them.
"""

from bisect import insort
from collections import defaultdict
from collections.abc import Iterator, Sequence
from operator import attrgetter

from evbt.config import L2ExecutionConfig, QueueFills
from evbt.events import (
    BookChange,
    BookSide,
    BookSnapshot,
    FillEvent,
    Instrument,
    L2Event,
    OrderEvent,
    TradePrint,
)
from evbt.protocols import BookView

_BPS = 10_000


class _Order:
    """An order from the moment it's sent. Prices are in ticks and sizes in lots."""

    __slots__ = ("ahead", "cancel_sent", "event", "left", "limit", "outwards", "side")

    def __init__(self, event: OrderEvent, left: int, limit: int | None) -> None:
        self.event = event
        self.left = left
        self.limit = limit
        self.side: BookSide = "bid" if event.side == "buy" else "ask"
        self.outwards = -1 if event.side == "buy" else 1
        self.ahead = 0
        """Lots of others that trade before this order does, once it waits in the book."""
        self.cancel_sent = False

    def reached_by(self, price: int) -> bool:
        """Whether a price on the other side is as good as the limit, or better."""
        return self.limit is None or (price - self.limit) * self.outwards >= 0

    def passed_by(self, price: int) -> bool:
        """Whether a trade at this price means that everything at the limit is gone."""
        return self.limit is not None and (price - self.limit) * self.outwards > 0


class _Message:
    """An order or a cancellation on its way. They arrive by time, then as they were sent."""

    __slots__ = ("arrives", "cancels", "order")

    def __init__(self, arrives: int, order: _Order, *, cancels: bool) -> None:
        self.arrives = arrives
        self.order = order
        self.cancels = cancels


class _Traded:
    """Lots of a trade that no change of the book has shown yet."""

    __slots__ = ("lots", "shown_at")

    def __init__(self, lots: int) -> None:
        self.lots = lots
        self.shown_at: int | None = None
        """When a change arrived that was set against this trade."""


class _Market:
    """What the broker keeps for one asset."""

    def __init__(self, instrument: Instrument) -> None:
        self.instrument = instrument
        self.last_ts: int | None = None
        self.on_the_way: list[_Message] = []
        self.unfilled: list[_Order] = []
        """Market orders that have arrived and found too little in the book."""
        self.waiting: list[_Order] = []
        """Limit orders in the book, in the order in which they arrived."""
        self.traded: defaultdict[tuple[BookSide, int], list[_Traded]] = defaultdict(list)
        """Trades at a level that changes of the book may still show, the oldest first."""
        self.taken: defaultdict[tuple[BookSide, int], int] = defaultdict(int)
        """Lots our own orders took from a level since the exchange last reported it."""


class BookBroker:
    """Fills orders from the events of an order book.

    What is sent at ``ts`` arrives at ``ts`` plus the delay, after everything the market
    did up to and including that time. An order that crosses the book on arrival trades
    level by level at the prices waiting there and pays the taker fee. What's left of a
    limit order joins the book and pays the maker fee when it fills. What's left of a
    market order takes from the book again after the next event.

    A waiting order only fills when a trade is printed at its limit or beyond. With
    ``naive`` fills, that fills all of it. With ``queue`` fills:

    - It starts behind everything the book shows at its price.
    - Trades at its price first use up what's ahead. Only the rest of a trade reaches it.
    - A level that gets smaller by more than was traded there had cancellations.
      ``cancels_ahead`` says how much of them was ahead. New lots go behind.
    - A trade beyond its price means that nothing is left ahead.
    - A trade fills no more than its own size, all of our orders together.

    A trade and the change of the book it caused are counted once: the change is set
    against the trades already seen at that level. If the change
    shows less than was traded, new orders made up for the rest.
    """

    def __init__(self, config: L2ExecutionConfig, instruments: Sequence[Instrument]) -> None:
        self._config = config
        self._markets = {one.symbol: _Market(one) for one in instruments}
        self._orders: dict[int, _Order] = {}
        self._fills = 0

    def submit(self, order: OrderEvent) -> None:
        """Send an order. ``ValueError`` if its id was used before.

        ``ValueError`` too for a limit price between two ticks, or less than one lot.
        """
        if order.order_id in self._orders:
            raise ValueError(f"order id {order.order_id} was used before")
        market = self._markets[order.symbol]
        lots, limit = order_size(market.instrument, order)
        one = _Order(order, lots, limit)
        self._orders[order.order_id] = one
        self._send(market, _Message(order.ts + self._config.delay_us, one, cancels=False))

    def cancel(self, order_id: int, ts: int) -> bool:
        """Ask for what's left of an order to be dropped.

        True if something was still waiting at ``ts``, or on its way. It can still fill
        until the request arrives. Asking a second time gives False.
        """
        one = self._orders.get(order_id)
        if one is None or not one.left or one.cancel_sent:
            return False
        one.cancel_sent = True
        market = self._markets[one.event.symbol]
        self._send(market, _Message(ts + self._config.delay_us, one, cancels=True))
        return True

    def on_event(self, event: L2Event, book: BookView) -> list[FillEvent]:
        """The fills to learn of now, by ``fill_id``. ``book`` is as it was before the event."""
        market = self._markets[event.symbol]
        fills: list[FillEvent] = []
        if market.on_the_way or market.unfilled:
            fills += self._arrivals(market, event, book)
        if isinstance(event, TradePrint):
            if market.waiting:
                fills += self._trade(market, event, book)
        elif isinstance(event, BookChange):
            self._change(market, event, book)
        else:
            self._snapshot(market, event)
        market.last_ts = event.ts
        return fills

    # Sending and arriving

    @staticmethod
    def _send(market: _Market, message: _Message) -> None:
        insort(market.on_the_way, message, key=attrgetter("arrives"))

    def _arrivals(self, market: _Market, event: L2Event, book: BookView) -> Iterator[FillEvent]:
        # Without a book there's nothing to trade with and no queue to see, so orders wait.
        has_book = book.best("bid") is not None or book.best("ask") is not None
        since = event.ts if market.last_ts is None else market.last_ts
        if has_book:
            for one in market.unfilled:
                yield from self._take(market, one, since, event, book)
        held = []
        while market.on_the_way and market.on_the_way[0].arrives < event.ts:
            message = market.on_the_way.pop(0)
            one = message.order
            if message.cancels:
                one.left = 0
            elif not has_book:
                held.append(message)
            elif one.left:
                # One that was held back can only trade from the first snapshot on.
                yield from self._take(market, one, max(message.arrives, since), event, book)
                if one.limit is None:
                    market.unfilled.append(one)
                else:
                    one.ahead = book.size_at(one.side, one.limit)
                    market.waiting.append(one)
        market.on_the_way[:0] = held
        market.unfilled = [one for one in market.unfilled if one.left]
        market.waiting = [one for one in market.waiting if one.left]

    def _take(
        self, market: _Market, one: _Order, at: int, event: L2Event, book: BookView
    ) -> Iterator[FillEvent]:
        """Trade with what waits on the other side, from the best price as far as the limit."""
        other: BookSide = "ask" if one.side == "bid" else "bid"
        seen = 0
        while one.left:
            levels = book.levels(other, seen + 8)
            for price, size in levels[seen:]:
                if not one.left or not one.reached_by(price):
                    return
                lots = min(one.left, size - market.taken[other, price])
                if lots > 0:
                    market.taken[other, price] += lots
                    yield self._fill(market, one, lots, price, at, event, book, maker=False)
            if len(levels) < seen + 8:
                return
            seen = len(levels)

    # Waiting in the book

    def _trade(self, market: _Market, trade: TradePrint, book: BookView) -> Iterator[FillEvent]:
        # A purchase takes from the asks. Without a side, the trade counts for whichever
        # of our orders it reaches.
        reached = [
            one
            for one in market.waiting
            if one.event.side != trade.taker_side and one.reached_by(trade.price_ticks)
        ]
        if not reached:
            return
        # The exchange serves the best price first, and at one price the first to arrive.
        reached.sort(key=lambda one: one.outwards * (one.limit or 0))
        queue = isinstance(self._config.fills, QueueFills)
        ours = 0
        for one in reached:
            assert one.limit is not None
            lots = one.left
            if queue:
                if one.passed_by(trade.price_ticks):
                    one.ahead = 0
                rest = trade.size_lots - ours
                lots = min(one.left, max(0, rest - one.ahead))
                one.ahead = max(0, one.ahead - rest)
                ours += lots
            if lots:
                yield self._fill(market, one, lots, one.limit, trade.ts, trade, book, maker=True)
        market.waiting = [one for one in market.waiting if one.left]
        if queue:
            for side in {one.side for one in reached}:
                market.traded[side, trade.price_ticks].append(_Traded(trade.size_lots))

    def _change(self, market: _Market, change: BookChange, book: BookView) -> None:
        level = change.side, change.price_ticks
        market.taken.pop(level, None)
        before = book.size_at(*level)
        smaller = max(0, before - change.size_lots)
        by_trades = self._shown_trades(market, change, smaller)
        for one in market.waiting:
            if one.side != change.side:
                # The other side has come to our price, so nobody can be left ahead.
                if change.size_lots and one.reached_by(change.price_ticks):
                    one.ahead = 0
            elif one.limit == change.price_ticks:
                cancelled = smaller - by_trades
                if cancelled:
                    one.ahead -= min(
                        one.ahead, self._cancelled_ahead(one.ahead, cancelled, before - by_trades)
                    )
                one.ahead = min(one.ahead, change.size_lots)

    @staticmethod
    def _shown_trades(market: _Market, change: BookChange, smaller: int) -> int:
        """How many of the lots that a level lost were traded, from the trades seen there.

        A change is set against the oldest trade first, and against the next one only if it
        has lots left. If it shows less than was traded, new orders came in the same change
        and made up for the rest. So a trade is settled as soon as a later message changes
        the level again. This goes by arrival, because the exchange's clock can be off.
        """
        level = change.side, change.price_ticks
        if level not in market.traded:
            return 0
        found = 0
        still_open: list[_Traded] = []
        for trade in market.traded.pop(level):
            if trade.shown_at is not None and trade.shown_at < change.ts:
                continue
            lots = min(trade.lots, smaller - found)
            if lots or (not still_open and not found):
                trade.shown_at = change.ts
            found += lots
            trade.lots -= lots
            if trade.lots:
                still_open.append(trade)
        if still_open and change.size_lots:
            market.traded[level] = still_open
        return found

    def _cancelled_ahead(self, ahead: int, cancelled: int, size: int) -> int:
        """How many of the cancelled lots were ahead of us, rounded down."""
        fills = self._config.fills
        if not isinstance(fills, QueueFills):
            return 0
        if fills.cancels_ahead == "proportional":
            return cancelled * ahead // size
        return int(cancelled * fills.cancels_ahead)

    @staticmethod
    def _snapshot(market: _Market, snapshot: BookSnapshot) -> None:
        """A snapshot doesn't say what happened, only that no more than this can be ahead."""
        market.traded.clear()
        market.taken.clear()
        if market.waiting:
            sizes = {"bid": dict(snapshot.bids), "ask": dict(snapshot.asks)}
            for one in market.waiting:
                assert one.limit is not None
                one.ahead = min(one.ahead, sizes[one.side].get(one.limit, 0))

    def _fill(
        self,
        market: _Market,
        one: _Order,
        lots: int,
        price_ticks: int,
        at: int,
        event: L2Event,
        book: BookView,
        *,
        maker: bool,
    ) -> FillEvent:
        one.left -= lots
        self._fills += 1
        return fill_event(
            self._config,
            market.instrument,
            one.event,
            book,
            fill_id=self._fills,
            lots=lots,
            price_ticks=price_ticks,
            ts=event.ts,
            exec_ts=at,
            maker=maker,
        )


# The same for both cores


def order_size(instrument: Instrument, order: OrderEvent) -> tuple[int, int | None]:
    """An order's lots and its limit in ticks. ``ValueError`` if the exchange wouldn't take it."""
    limit = None if order.limit_price is None else instrument.ticks(order.limit_price)
    lots = instrument.lots(order.qty)
    if not lots:
        raise ValueError(f"{order.qty} is less than one lot of {order.symbol}")
    return lots, limit


def fill_event(
    config: L2ExecutionConfig,
    instrument: Instrument,
    order: OrderEvent,
    book: BookView,
    *,
    fill_id: int,
    lots: int,
    price_ticks: int,
    ts: int,
    exec_ts: int,
    maker: bool,
) -> FillEvent:
    """A fill in prices and units, with its fee."""
    price, qty = instrument.price(price_ticks), instrument.qty(lots)
    bid, ask = book.best("bid"), book.best("ask")
    middle = price
    if bid is not None and ask is not None:
        middle = (instrument.price(bid[0]) + instrument.price(ask[0])) / 2
    bps = config.maker_fee_bps if maker else config.taker_fee_bps
    return FillEvent(
        ts=ts,
        fill_id=fill_id,
        order_id=order.order_id,
        symbol=order.symbol,
        side=order.side,
        qty=qty,
        price=price,
        fee=price * qty * bps / _BPS,
        ref_price=middle,
        order_ts=order.ts,
        exec_ts=exec_ts,
    )
