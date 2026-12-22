"""Small stand-ins for the order-book parts, simple enough to check by reading.

The broker fills like ``fills: {kind: naive}``: a waiting limit order is filled whole by
the first trade at its price or beyond.
"""

from collections.abc import Sequence

from evbt.events import (
    BookChange,
    BookSide,
    BookSnapshot,
    FillEvent,
    Instrument,
    L2Event,
    Level,
    OrderEvent,
    TradePrint,
)
from evbt.protocols import BookView


class FakeBook:
    def __init__(self) -> None:
        self._sides: dict[BookSide, dict[int, int]] | None = None

    def apply(self, event: BookSnapshot | BookChange) -> None:
        if isinstance(event, BookSnapshot):
            self._sides = {"bid": dict(event.bids), "ask": dict(event.asks)}
        elif self._sides is not None:
            self._sides[event.side].pop(event.price_ticks, None)
            if event.size_lots:
                self._sides[event.side][event.price_ticks] = event.size_lots

    def levels(self, side: BookSide, n: int) -> list[Level]:
        if self._sides is None:
            return []
        return sorted(self._sides[side].items(), reverse=side == "bid")[:n]

    def best(self, side: BookSide) -> Level | None:
        return next(iter(self.levels(side, 1)), None)

    def size_at(self, side: BookSide, price_ticks: int) -> int:
        return dict(self.levels(side, 10**9)).get(price_ticks, 0)


class FakeL2Handler:
    """Hands out a list of events that is in order already."""

    def __init__(self, events: Sequence[L2Event], instruments: Sequence[Instrument]) -> None:
        times = [event.ts for event in events]
        assert times == sorted(times), "events must be in order"
        self._events = list(events)
        self._instruments = {one.symbol: one for one in instruments}
        self._next = 0

    @property
    def now(self) -> int | None:
        return self._events[self._next - 1].ts if self._next else None

    def symbols(self) -> tuple[str, ...]:
        return tuple(sorted({event.symbol for event in self._events}))

    def instrument(self, symbol: str) -> Instrument:
        return self._instruments[symbol]

    def peek_ts(self) -> int | None:
        return self._events[self._next].ts if self._next < len(self._events) else None

    def next_event(self) -> L2Event | None:
        if self._next == len(self._events):
            return None
        self._next += 1
        return self._events[self._next - 1]


class FakeL2Broker:
    """No fees. ``delay_us`` holds for orders and for cancellations."""

    def __init__(self, instruments: Sequence[Instrument], delay_us: int = 0) -> None:
        self._instruments = {one.symbol: one for one in instruments}
        self._delay = delay_us
        self._used: set[int] = set()
        self._left: dict[int, tuple[OrderEvent, int]] = {}
        self._arrived: set[int] = set()
        self._cancels: dict[int, int] = {}
        self._fills = 0

    def submit(self, order: OrderEvent) -> None:
        if order.order_id in self._used:
            raise ValueError(f"order id {order.order_id} was used before")
        instrument = self._instruments[order.symbol]
        if order.limit_price is not None:
            instrument.ticks(order.limit_price)
        lots = instrument.lots(order.qty)
        if not lots:
            raise ValueError(f"{order.qty} is less than one lot of {order.symbol}")
        self._used.add(order.order_id)
        self._left[order.order_id] = (order, lots)

    def cancel(self, order_id: int, ts: int) -> bool:
        if order_id not in self._left or order_id in self._cancels:
            return False
        self._cancels[order_id] = ts + self._delay
        return True

    def on_event(self, event: L2Event, book: BookView) -> list[FillEvent]:
        fills = []
        for order_id, (order, _) in sorted(self._left.items()):
            if order.symbol != event.symbol:
                continue
            arrival = order.ts + self._delay
            if arrival < event.ts and order_id not in self._arrived:
                self._arrived.add(order_id)
                fills += self._trade_on_arrival(order, arrival, event, book)
            if self._cancels.get(order_id, event.ts) < event.ts:
                self._left.pop(order_id, None)
            if (
                order_id in self._left
                and order_id in self._arrived
                and isinstance(event, TradePrint)
                and self._reaches(order, event)
            ):
                assert order.limit_price is not None
                price = self._instruments[order.symbol].ticks(order.limit_price)
                fills.append(
                    self._fill(order, self._left[order_id][1], price, event.ts, event, book)
                )
        return fills

    def _limit(self, order: OrderEvent) -> int | None:
        if order.limit_price is None:
            return None
        return self._instruments[order.symbol].ticks(order.limit_price)

    def _reaches(self, order: OrderEvent, trade: TradePrint) -> bool:
        limit = self._limit(order)
        if limit is None or trade.taker_side == order.side:
            return False
        if order.side == "buy":
            return trade.price_ticks <= limit
        return trade.price_ticks >= limit

    def _trade_on_arrival(
        self, order: OrderEvent, arrival: int, event: L2Event, book: BookView
    ) -> list[FillEvent]:
        fills, limit = [], self._limit(order)
        for price, size in book.levels("ask" if order.side == "buy" else "bid", 10**9):
            too_far = limit is not None and (
                price > limit if order.side == "buy" else price < limit
            )
            if too_far or order.order_id not in self._left:
                break
            lots = min(size, self._left[order.order_id][1])
            fills.append(self._fill(order, lots, price, arrival, event, book))
        return fills

    def _fill(
        self, order: OrderEvent, lots: int, price: int, at: int, event: L2Event, book: BookView
    ) -> FillEvent:
        left = self._left.pop(order.order_id)[1] - lots
        if left:
            self._left[order.order_id] = (order, left)
        instrument = self._instruments[order.symbol]
        bid, ask = book.best("bid"), book.best("ask")
        middle = instrument.price(price)
        if bid is not None and ask is not None:
            middle = (instrument.price(bid[0]) + instrument.price(ask[0])) / 2
        self._fills += 1
        return FillEvent(
            ts=event.ts,
            fill_id=self._fills,
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            qty=instrument.qty(lots),
            price=instrument.price(price),
            fee=0.0,
            ref_price=middle,
            order_ts=order.ts,
            exec_ts=at,
        )
