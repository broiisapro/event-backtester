"""Fills orders from bars, with the costs a real order would have had."""

import math
from decimal import ROUND_DOWN, Context, Decimal

from evbt.config import CostConfig, FixedSlippage
from evbt.events import QTY_STEP, Bar, FillEvent, MarketEvent, OrderEvent, round_qty

_BPS = 10_000
# Two floats of 17 digits multiply exactly in this, and cutting to a step never rounds up.
_SIZES = Context(prec=60, rounding=ROUND_DOWN)
# A float gives back any decimal of up to 15 digits unchanged.
_SAFE_DIGITS = Context(prec=15, rounding=ROUND_DOWN)


class _Waiting:
    """An order that isn't filled yet. ``remaining`` is exact, so parts add up to the whole."""

    def __init__(self, order: OrderEvent, delay_bars: int) -> None:
        self.order = order
        self.remaining = _decimal(round_qty(float(order.qty)))
        self.bars_to_skip = delay_bars


class BarBroker:
    """Fills orders at the open of a later bar, or at their limit.

    A bar can only fill an order that was sent at or before the bar's open. That rules out
    the bar whose close led to the order, and also a longer bar of another asset that
    was already under way.

    Market orders pay the half-spread and the slippage in the price. Limit orders trade at
    their limit or better and pay neither. The fee is charged once per fill, on top.

    With ``max_participation``, a symbol's orders share that part of a bar's volume, the
    lowest order id first, and what's left of an order waits for the next bar. A bar
    in which nothing traded fills nothing. A volume of nan means that it isn't known: such
    a bar fills orders like any other, but with ``max_participation`` it's an error.

    Fills carry their size as a float, which can't tell apart all sizes of more than 15
    digits. Such a part is cut to 15 digits, so an order of, say, 1234567890.1234567 units
    that is split up can need one more bar for the last few millionths.
    """

    def __init__(self, costs: CostConfig) -> None:
        self._costs = costs
        self._waiting: dict[str, list[_Waiting]] = {}
        self._symbol_of: dict[int, str] = {}
        self._fills = 0

    def submit(self, order: OrderEvent) -> None:
        """Accept an order. It can fill from the symbol's next bar, plus the delay.

        Raises ``ValueError`` if the order id has been used before, or the size is less
        than the smallest that can trade.
        """
        if order.order_id in self._symbol_of:
            raise ValueError(f"order id {order.order_id} has been used before")
        waiting = _Waiting(order, self._costs.delay_bars)
        if not waiting.remaining:
            raise ValueError(f"order {order.order_id}: qty {order.qty} is too small to trade")
        self._symbol_of[order.order_id] = order.symbol
        orders = self._waiting.setdefault(order.symbol, [])
        orders.append(waiting)
        orders.sort(key=lambda other: other.order.order_id)

    def cancel(self, order_id: int) -> bool:
        """Drop what's left of an order. True if something was still waiting to fill."""
        orders = self._waiting.get(self._symbol_of.get(order_id, ""), [])
        for i, waiting in enumerate(orders):
            if waiting.order.order_id == order_id:
                del orders[i]
                return True
        return False

    def on_market_event(self, event: MarketEvent) -> list[FillEvent]:
        """The fills this bar gives to orders sent before it, by ``fill_id``."""
        bar = event.bar
        orders = self._waiting.get(bar.symbol)
        if not orders:
            return []
        volume_left = self._volume_limit(bar)
        fills = []
        for waiting in orders:
            if waiting.order.ts > bar.ts_open:
                continue
            if waiting.bars_to_skip:
                waiting.bars_to_skip -= 1
                continue
            size = waiting.remaining if volume_left is None else min(waiting.remaining, volume_left)
            size = _fits_a_float(size)
            traded = self._trade(waiting.order, bar) if size else None
            if traded is None:
                continue
            price, ref_price, exec_ts = traded
            waiting.remaining -= size
            if volume_left is not None:
                volume_left -= size
            fills.append(self._fill(event, waiting.order, float(size), price, ref_price, exec_ts))
        self._waiting[bar.symbol] = [waiting for waiting in orders if waiting.remaining]
        return fills

    def _volume_limit(self, bar: Bar) -> Decimal | None:
        """Most that may trade in this bar, or None for no limit."""
        share = self._costs.max_participation
        if math.isnan(bar.volume) and share is not None:
            raise ValueError(
                f"max_participation is set, but the volume of {bar.symbol} in the bar that "
                f"closes at {bar.ts_close} is not known"
            )
        if bar.volume <= 0:
            return Decimal(0)
        if share is None:
            return None
        limit = _SIZES.multiply(_decimal(share), _decimal(bar.volume))
        return _fits_a_float(limit.quantize(QTY_STEP, context=_SIZES))

    def _trade(self, order: OrderEvent, bar: Bar) -> tuple[float, float, int] | None:
        """Price, price before costs, and time, or None if the bar doesn't reach the limit."""
        if order.limit_price is None:
            return self._market_price(order, bar), bar.open, bar.ts_open
        limit = order.limit_price
        if order.side == "buy":
            reached, at_open = bar.low <= limit, bar.open <= limit
        else:
            reached, at_open = bar.high >= limit, bar.open >= limit
        if at_open:
            return bar.open, bar.open, bar.ts_open
        # Bars don't say when inside them the limit was reached. The close is the latest.
        return (limit, limit, bar.ts_close) if reached else None

    def _market_price(self, order: OrderEvent, bar: Bar) -> float:
        slippage = self._costs.slippage
        if isinstance(slippage, FixedSlippage):
            cost = (self._costs.half_spread_bps + slippage.bps) / _BPS
        else:
            cost = self._costs.half_spread_bps / _BPS + slippage.k * (bar.high - bar.low) / bar.open
        if order.side == "buy":
            return bar.open * (1 + cost)
        if cost >= 1:
            raise ValueError(
                f"order {order.order_id}: spread and slippage are {cost:.0%} of the price "
                f"in the bar of {bar.symbol} that closes at {bar.ts_close}, "
                "so a sale would get nothing"
            )
        return bar.open * (1 - cost)

    def _fill(
        self,
        event: MarketEvent,
        order: OrderEvent,
        qty: float,
        price: float,
        ref_price: float,
        exec_ts: int,
    ) -> FillEvent:
        self._fills += 1
        return FillEvent(
            ts=event.ts,
            fill_id=self._fills,
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            qty=qty,
            price=price,
            fee=price * qty * self._costs.fee_bps / _BPS + self._costs.fee_fixed,
            ref_price=ref_price,
            order_ts=order.ts,
            exec_ts=exec_ts,
        )


def _decimal(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def _fits_a_float(size: Decimal) -> Decimal:
    """The size itself if a float holds it exactly, or else cut to 15 digits."""
    return size if _decimal(float(size)) == size else _SAFE_DIGITS.plus(size)
