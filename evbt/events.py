"""Everything that can happen in a run.

Every timestamp is a whole number of microseconds since 1970, UTC. Prices are in
USD and sizes in units of the asset. Events can't be changed once made.
"""

import math
from decimal import ROUND_DOWN, Decimal
from typing import Literal

import msgspec

Side = Literal["buy", "sell"]
OrderKind = Literal["market", "limit"]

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
