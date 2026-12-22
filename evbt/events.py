"""Everything that can happen in a run.

Every timestamp is a whole number of microseconds since 1970, UTC. Prices are in
USD and sizes in units of the asset. Events can't be changed once made.
"""

import itertools
import math
from decimal import ROUND_DOWN, Decimal
from typing import Literal

import msgspec

Side = Literal["buy", "sell"]
OrderKind = Literal["market", "limit"]
BookSide = Literal["bid", "ask"]

QTY_STEP = Decimal("1e-8")


def round_qty(qty: float) -> float:
    """Round a size above zero down to 8 decimal places.

    Every size in a run goes through this, so the 12 places of the output tables
    hold it exactly. The result can be 0.0, which is too small to order or fill.
    ``ValueError`` for nan and infinity.
    """
    if not math.isfinite(qty):
        raise ValueError(f"qty must be a finite number, got {qty}")
    # float() first: the repr of a numpy number is "np.float64(1.5)".
    return float(Decimal(repr(float(qty))).quantize(QTY_STEP, rounding=ROUND_DOWN))


def _check_qty(qty: float) -> None:
    if not (math.isfinite(qty) and qty > 0):
        raise ValueError(f"qty must be a finite number above zero, got {qty}")


class Bar(msgspec.Struct, frozen=True, kw_only=True):
    """Prices of one asset from ``ts_open`` up to ``ts_close``.

    ``volume`` is in units of the asset, not in USD.
    """

    symbol: str
    ts_open: int
    ts_close: int
    open: float
    high: float
    low: float
    close: float
    volume: float

    def __post_init__(self) -> None:
        if self.ts_open >= self.ts_close:
            raise ValueError(
                f"{self.symbol}: ts_open {self.ts_open} is not before ts_close {self.ts_close}"
            )


class Event(msgspec.Struct, frozen=True, kw_only=True):
    """Something that happens at ``ts``."""

    ts: int


class MarketEvent(Event, frozen=True, kw_only=True):
    """A finished bar. It happens when the bar closes, so ``ts == bar.ts_close``."""

    bar: Bar

    def __post_init__(self) -> None:
        if self.ts != self.bar.ts_close:
            raise ValueError(f"ts {self.ts} is not the bar's ts_close {self.bar.ts_close}")


class TimerEvent(Event, frozen=True, kw_only=True):
    """A moment something asked to be woken at. ``name`` says what for."""

    name: str


class SignalEvent(Event, frozen=True, kw_only=True):
    """What a strategy would like to hold.

    ``target_weight`` is the position's value as a share of equity: 0.5 is half of
    equity held long, -0.5 is the same amount held short. It moves nothing, only orders
    do, and it leaves no trace: the engine takes it off the queue and drops it.
    """

    symbol: str
    target_weight: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.target_weight):
            raise ValueError(f"target_weight must be finite, got {self.target_weight}")


class OrderEvent(Event, frozen=True, kw_only=True):
    """A request to trade, sent at ``ts``.

    ``order_id`` counts from 1 in each run. ``qty`` is always above zero, and
    ``side`` gives the direction. ``limit_price`` is set for a limit order and only
    then: the most a buy pays, the least a sell accepts.
    """

    order_id: int
    symbol: str
    side: Side
    qty: float
    kind: OrderKind
    limit_price: float | None = None

    def __post_init__(self) -> None:
        _check_qty(self.qty)
        if self.kind == "limit":
            if self.limit_price is None or not math.isfinite(self.limit_price):
                raise ValueError(
                    f"a limit order needs a finite limit_price, got {self.limit_price}"
                )
        elif self.limit_price is not None:
            raise ValueError("a market order has no limit_price")


class FillEvent(Event, frozen=True, kw_only=True):
    """All or part of an order that traded.

    ``order_ts`` is when the order was sent, ``exec_ts`` when it traded and ``ts`` when
    the engine learned of it, never in another order. With bars, a market order trades
    at a bar's open and is learned of at that bar's close.

    ``price`` is what was paid or received per unit, with spread and slippage in it;
    ``ref_price`` is the price before both. ``fee`` is in USD for the whole fill and
    isn't in ``price``. ``fill_id`` counts from 1 in each run.
    """

    fill_id: int
    order_id: int
    symbol: str
    side: Side
    qty: float
    price: float
    fee: float
    ref_price: float
    order_ts: int
    exec_ts: int

    def __post_init__(self) -> None:
        _check_qty(self.qty)
        if self.order_ts > self.exec_ts:
            raise ValueError(f"order_ts {self.order_ts} is later than exec_ts {self.exec_ts}")
        if self.exec_ts > self.ts:
            raise ValueError(f"exec_ts {self.exec_ts} is later than ts {self.ts}")


class Instrument(msgspec.Struct, frozen=True, kw_only=True):
    """The steps in which an asset's prices and sizes move on an exchange.

    An order book is kept in whole ticks and lots: they compare exactly, which floats
    don't. A price is ``ticks * tick_size`` USD, a size ``lots * lot_size`` units.
    """

    symbol: str
    tick_size: Decimal
    lot_size: Decimal

    def __post_init__(self) -> None:
        if not (self.tick_size.is_finite() and self.tick_size > 0):
            raise ValueError(f"{self.symbol}: tick_size must be above zero, got {self.tick_size}")
        if not (self.lot_size.is_finite() and self.lot_size > 0 and self.lot_size % QTY_STEP == 0):
            raise ValueError(
                f"{self.symbol}: lot_size must be a multiple of {QTY_STEP}, got {self.lot_size}"
            )

    def ticks(self, price: float) -> int:
        """A price in ticks. ``ValueError`` if it lies between two."""
        ticks = Decimal(repr(float(price))) / self.tick_size
        if ticks != ticks.to_integral_value():
            raise ValueError(f"{self.symbol}: {price} is not a multiple of {self.tick_size}")
        return int(ticks)

    def lots(self, qty: float) -> int:
        """A size in whole lots, rounded down."""
        return int(Decimal(repr(float(qty))) // self.lot_size)

    def price(self, ticks: int) -> float:
        return float(ticks * self.tick_size)

    def qty(self, lots: int) -> float:
        return float(lots * self.lot_size)


class BookEvent(Event, frozen=True, kw_only=True):
    """Something an exchange said about one order book.

    ``ts`` is when the message arrived here, and the run goes by that. ``exchange_ts`` is
    the exchange's own clock, which can be off, so nothing may rely on their order.

    One message can hold several events with the same ``ts``. In between them the book
    can look impossible, with a bid above an ask. It means something once all are in.
    """

    exchange_ts: int
    symbol: str


Level = tuple[int, int]
"""A price in ticks and the lots waiting there."""


class BookSnapshot(BookEvent, frozen=True, kw_only=True):
    """The whole book. It replaces everything known before.

    Both sides start at the best price: bids go down from there, asks go up.
    """

    bids: tuple[Level, ...]
    asks: tuple[Level, ...]

    def __post_init__(self) -> None:
        for name, levels, step in (("bids", self.bids, -1), ("asks", self.asks, 1)):
            if any(size <= 0 for _, size in levels):
                raise ValueError(f"{self.symbol}: {name} has a level without lots")
            if any((b[0] - a[0]) * step <= 0 for a, b in itertools.pairwise(levels)):
                raise ValueError(f"{self.symbol}: {name} doesn't go from the best price outwards")


class BookChange(BookEvent, frozen=True, kw_only=True):
    """One price level has a new size.

    ``size_lots`` is the new total at that price, not the difference. Zero removes it.
    """

    side: BookSide
    price_ticks: int
    size_lots: int

    def __post_init__(self) -> None:
        if self.size_lots < 0:
            raise ValueError(f"{self.symbol}: size_lots can't be below zero, got {self.size_lots}")


class TradePrint(BookEvent, frozen=True, kw_only=True):
    """A trade between others.

    ``taker_side`` is the side of the order that came in and hit a waiting one: "buy" took
    from the asks, "sell" from the bids. None if the exchange doesn't say.

    A trade doesn't change the book by itself. The ``BookChange`` that takes its lots out
    of the level comes as well, normally with the same ``ts`` and after it.
    """

    taker_side: Side | None
    price_ticks: int
    size_lots: int

    def __post_init__(self) -> None:
        if self.size_lots <= 0:
            raise ValueError(f"{self.symbol}: size_lots must be above zero, got {self.size_lots}")


L2Event = BookSnapshot | BookChange | TradePrint
