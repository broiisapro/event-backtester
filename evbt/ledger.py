"""Exact accounts for one run.

Everything is a ``Decimal`` with 12 places, which is also what the output tables hold.
Amounts are rounded once, when they are booked, and only added up after that. So the
saved tables add up exactly, and not just to within a rounding error for each row.
"""

import math
from collections.abc import Iterable, Mapping
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from types import MappingProxyType
from typing import NamedTuple

import polars as pl

from evbt import schemas
from evbt.events import QTY_STEP, FillEvent
from evbt.protocols import LedgerError, LedgerSnapshot

_STEP = Decimal("1e-12")
_TOLERANCE = Decimal("1e-9")
_ZERO = Decimal(0)
# The default of 28 digits would round size times price for large accounts.
_CONTEXT = Context(prec=60, rounding=ROUND_HALF_EVEN)


class _EquityRow(NamedTuple):
    ts: int
    cash: Decimal
    positions_value: Decimal
    equity: Decimal
    gross_exposure: float | None
    net_exposure: float | None
    traded_notional: Decimal
    fees: Decimal


class _TradeRow(NamedTuple):
    fill_id: int
    order_id: int
    symbol: str
    side: str
    qty: Decimal
    price: Decimal
    ref_price: Decimal
    fee: Decimal
    order_ts: int
    exec_ts: int
    ts: int


class _LedgerRow(NamedTuple):
    row_id: int
    ts: int
    kind: str
    symbol: str
    qty_delta: Decimal
    price: Decimal
    cash_delta: Decimal
    fee: Decimal
    position: Decimal
    avg_cost: Decimal
    realized_pnl: Decimal
    unrealized_pnl: Decimal
    cash: Decimal
    equity: Decimal


class _Holding(NamedTuple):
    """Units held and what they cost in total. Both are negative for a short position."""

    qty: Decimal
    cost: Decimal

    def value(self, price: Decimal) -> Decimal:
        return _round(self.qty * price)

    def avg_cost(self) -> Decimal:
        return _round(self.cost / self.qty) if self.qty else _ZERO


_FLAT = _Holding(_ZERO, _ZERO)


class ExactLedger:
    """Cash, positions at average cost, and gains, for long and short positions.

    A holding keeps its total cost, not its average, because an average has to be
    rounded and the error would grow with the size of the position.
    """

    def __init__(self, initial_cash: float) -> None:
        with localcontext(_CONTEXT):
            self._initial_cash = _amount("initial_cash", initial_cash)
        self._cash = self._initial_cash
        self._realized = _ZERO
        self._fees = _ZERO
        self._holdings: dict[str, _Holding] = {}
        self._fill_prices: dict[str, Decimal] = {}
        self._marks: dict[str, Decimal] = {}
        self._last_mark_ts: int | None = None
        self._last_fill_ts: int | None = None
        self._traded_since_mark = _ZERO
        self._fees_since_mark = _ZERO
        self._equity_rows: list[_EquityRow] = []
        self._trade_rows: list[_TradeRow] = []
        self._ledger_rows: list[_LedgerRow] = []

    def apply_fill(self, fill: FillEvent) -> None:
        """Book one fill, once. Its fee is taken from cash and isn't in the price.

        Raises ``LedgerError``, and books nothing, if the fill can't be right: an id that
        isn't above the last one, a time that is already closed, or an unusable number.
        """
        with localcontext(_CONTEXT):
            self._check_order(fill)
            qty = _qty(fill)
            price = _price(fill.symbol, fill.price)
            ref_price = _price(fill.symbol, fill.ref_price)
            fee = _amount("fee", fill.fee)
            if fee < 0:
                raise LedgerError(f"fill {fill.fill_id}: fee {fill.fee} is below zero")

            qty_delta = qty if fill.side == "buy" else -qty
            notional = _round(qty_delta * price)
            before = self._holdings.get(fill.symbol, _FLAT)
            after, realized = _trade(before, qty_delta, price, notional)
            cash_delta = -notional - fee

            self._cash += cash_delta
            self._realized += realized
            self._fees += fee
            self._traded_since_mark += abs(notional)
            self._fees_since_mark += fee
            self._last_fill_ts = fill.ts
            self._fill_prices[fill.symbol] = price
            if after.qty:
                self._holdings[fill.symbol] = after
            else:
                self._holdings.pop(fill.symbol, None)

            value = after.value(price)
            others = sum(
                (
                    holding.value(self._last_price(symbol))
                    for symbol, holding in self._holdings.items()
                    if symbol != fill.symbol
                ),
                _ZERO,
            )
            self._trade_rows.append(
                _TradeRow(
                    fill_id=fill.fill_id,
                    order_id=fill.order_id,
                    symbol=fill.symbol,
                    side=fill.side,
                    qty=qty,
                    price=price,
                    ref_price=ref_price,
                    fee=fee,
                    order_ts=fill.order_ts,
                    exec_ts=fill.exec_ts,
                    ts=fill.ts,
                )
            )
            self._ledger_rows.append(
                _LedgerRow(
                    row_id=len(self._ledger_rows) + 1,
                    ts=fill.ts,
                    kind="fill",
                    symbol=fill.symbol,
                    qty_delta=qty_delta,
                    price=price,
                    cash_delta=cash_delta,
                    fee=fee,
                    position=after.qty,
                    avg_cost=after.avg_cost(),
                    realized_pnl=realized,
                    unrealized_pnl=value - after.cost,
                    cash=self._cash,
                    equity=self._cash + value + others,
                )
            )

    def mark(self, ts: int, prices: Mapping[str, float]) -> None:
        """Value every position and add one row to the equity table.

        Equity is worked out twice: as cash plus the value of the positions, and as
        starting cash plus gains minus fees. Raises ``LedgerError``, and writes nothing,
        if the two differ by more than 1e-9, if an asset is held but has no price, if a
        price isn't a finite number above zero, or if ``ts`` isn't later than the last
        mark or is before the last fill.
        """
        if self._last_mark_ts is not None and ts <= self._last_mark_ts:
            raise LedgerError(f"mark at {ts} isn't later than the last one, {self._last_mark_ts}")
        if self._last_fill_ts is not None and ts < self._last_fill_ts:
            raise LedgerError(f"mark at {ts} is before the last fill, {self._last_fill_ts}")
        if missing := sorted(self._holdings.keys() - prices.keys()):
            raise LedgerError(f"held at {ts} but without a price: {', '.join(missing)}")

        with localcontext(_CONTEXT):
            marks = {symbol: _price(symbol, price) for symbol, price in prices.items()}
            held = sorted(self._holdings.items())
            values = {symbol: holding.value(marks[symbol]) for symbol, holding in held}
            positions_value = sum(values.values(), _ZERO)
            equity = self._cash + positions_value
            unrealized = positions_value - sum((holding.cost for _, holding in held), _ZERO)
            expected = self._initial_cash + self._realized - self._fees + unrealized
            if abs(equity - expected) > _TOLERANCE:
                raise LedgerError(
                    f"accounts don't add up at {ts}: cash and positions are {equity}, "
                    f"starting cash, gains and fees give {expected}"
                )

            gross = sum((abs(value) for value in values.values()), _ZERO)
            self._equity_rows.append(
                _EquityRow(
                    ts=ts,
                    cash=self._cash,
                    positions_value=positions_value,
                    equity=equity,
                    gross_exposure=float(gross / equity) if equity > 0 else None,
                    net_exposure=float(positions_value / equity) if equity > 0 else None,
                    traded_notional=self._traded_since_mark,
                    fees=self._fees_since_mark,
                )
            )
            for symbol, holding in held:
                self._ledger_rows.append(
                    _LedgerRow(
                        row_id=len(self._ledger_rows) + 1,
                        ts=ts,
                        kind="mark",
                        symbol=symbol,
                        qty_delta=_ZERO,
                        price=marks[symbol],
                        cash_delta=_ZERO,
                        fee=_ZERO,
                        position=holding.qty,
                        avg_cost=holding.avg_cost(),
                        realized_pnl=_ZERO,
                        unrealized_pnl=values[symbol] - holding.cost,
                        cash=self._cash,
                        equity=equity,
                    )
                )
        self._marks.update(marks)
        self._last_mark_ts = ts
        self._traded_since_mark = _ZERO
        self._fees_since_mark = _ZERO

    def snapshot(self) -> LedgerSnapshot:
        """The account as it is now. Later fills don't change a snapshot."""
        with localcontext(_CONTEXT):
            held = sorted(self._holdings.items())
            values = (holding.value(self._last_price(symbol)) for symbol, holding in held)
            return LedgerSnapshot(
                ts=self._last_mark_ts,
                cash=self._cash,
                equity=self._cash + sum(values, _ZERO),
                positions=MappingProxyType({symbol: holding.qty for symbol, holding in held}),
            )

    def tables(self) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        """The equity, trades and ledger tables, as in ``schemas``. New ones on each call."""
        return (
            _table(self._equity_rows, schemas.EQUITY),
            _table(self._trade_rows, schemas.TRADES),
            _table(self._ledger_rows, schemas.LEDGER),
        )

    def _last_price(self, symbol: str) -> Decimal:
        return self._marks.get(symbol, self._fill_prices[symbol])

    def _check_order(self, fill: FillEvent) -> None:
        if self._trade_rows and fill.fill_id <= self._trade_rows[-1].fill_id:
            raise LedgerError(
                f"fill {fill.fill_id} comes after fill {self._trade_rows[-1].fill_id}: "
                "booked twice, or out of order"
            )
        if self._last_mark_ts is not None and fill.ts <= self._last_mark_ts:
            raise LedgerError(
                f"fill {fill.fill_id} at {fill.ts} belongs to a moment that was already "
                f"valued, at {self._last_mark_ts}"
            )
        if self._last_fill_ts is not None and fill.ts < self._last_fill_ts:
            raise LedgerError(
                f"fill {fill.fill_id} at {fill.ts} is before the last one, {self._last_fill_ts}"
            )


def _trade(
    before: _Holding, qty_delta: Decimal, price: Decimal, notional: Decimal
) -> tuple[_Holding, Decimal]:
    """The holding after a trade, and the gain it booked, before fees.

    ``notional`` is ``qty_delta * price``, rounded. What closing takes out of the cost is
    rounded once and the rest stays, so no part of the cost is lost or counted twice.
    """
    qty = before.qty + qty_delta
    if before.qty * qty_delta >= 0:
        return _Holding(qty, before.cost + notional), _ZERO
    if before.qty * qty > 0:
        released = _round(before.cost * -qty_delta / before.qty)
        return _Holding(qty, before.cost - released), -notional - released
    # All of the old position closes. If the trade crosses zero, the rest opens at its price.
    closing = _round(-before.qty * price)
    return _Holding(qty, notional - closing), -closing - before.cost


def _round(value: Decimal) -> Decimal:
    return value.quantize(_STEP)


def _amount(name: str, value: float) -> Decimal:
    """A float as a decimal, by its shortest text: 0.1 becomes 0.1."""
    if not math.isfinite(value):
        raise LedgerError(f"{name} must be a finite number, got {value}")
    return _round(Decimal(repr(float(value))))


def _price(symbol: str, value: float) -> Decimal:
    price = _amount(f"price of {symbol}", value)
    if price <= 0:
        raise LedgerError(f"price of {symbol} must be above zero, got {value}")
    return price


def _qty(fill: FillEvent) -> Decimal:
    qty = _amount("qty", fill.qty)
    if qty != qty.quantize(QTY_STEP) or qty != Decimal(repr(float(fill.qty))):
        raise LedgerError(f"fill {fill.fill_id}: qty {fill.qty} has more than 8 decimal places")
    return qty


def _table(rows: Iterable[tuple[object, ...]], schema: pl.Schema) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=schema, orient="row")
