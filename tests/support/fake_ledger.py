"""A short ledger that books by average cost and keeps every row."""

from collections.abc import Mapping
from decimal import Context, Decimal, localcontext
from typing import Any

import polars as pl

from evbt import schemas
from evbt.events import FillEvent
from evbt.protocols import LedgerError, LedgerSnapshot

ZERO = Decimal(0)
PLACES = Decimal("1e-12")
EXACT = Context(prec=60)


def exact(value: float) -> Decimal:
    return Decimal(repr(float(value))).quantize(PLACES, context=EXACT)


class FakeLedger:
    def __init__(self, initial_cash: float) -> None:
        self._cash = exact(initial_cash)
        self._held: dict[str, Decimal] = {}
        self._cost: dict[str, Decimal] = {}
        self._price: dict[str, Decimal] = {}
        self._marked: int | None = None
        self._traded = ZERO
        self._fees = ZERO
        self._equity_rows: list[tuple[Any, ...]] = []
        self._trade_rows: list[tuple[Any, ...]] = []
        self._ledger_rows: list[tuple[Any, ...]] = []

    def apply_fill(self, fill: FillEvent) -> None:
        with localcontext(EXACT):
            symbol, price, fee = fill.symbol, exact(fill.price), exact(fill.fee)
            delta = exact(fill.qty) if fill.side == "buy" else -exact(fill.qty)
            old = self._held.get(symbol, ZERO)
            cost = self._cost.get(symbol, ZERO)
            new = old + delta
            realized = ZERO
            if old * delta < 0:
                closed = min(abs(old), abs(delta))
                realized = closed * (price - cost) * (1 if old > 0 else -1)
                if old * new < 0:
                    cost = price
            else:
                cost = (old * cost + delta * price) / new
            cash_delta = -delta * price - fee
            self._cash += cash_delta
            self._traded += abs(delta) * price
            self._fees += fee
            self._price[symbol] = price
            if new:
                self._held[symbol], self._cost[symbol] = new, cost
            else:
                self._held.pop(symbol)
                self._cost.pop(symbol)
        self._trade_rows.append(
            (
                fill.fill_id,
                fill.order_id,
                symbol,
                fill.side,
                abs(delta),
                price,
                exact(fill.ref_price),
                fee,
                fill.order_ts,
                fill.exec_ts,
                fill.ts,
            )
        )
        self._add_row(fill.ts, "fill", symbol, delta, cash_delta, fee, realized)

    def mark(self, ts: int, prices: Mapping[str, float]) -> None:
        if self._marked is not None and ts <= self._marked:
            raise LedgerError(f"mark at {ts} isn't later than the last one, {self._marked}")
        if missing := sorted(self._held.keys() - prices.keys()):
            raise LedgerError(f"no price for {', '.join(missing)}")
        self._marked = ts
        for symbol in self._held:
            self._price[symbol] = exact(prices[symbol])
        with localcontext(EXACT):
            values = [units * self._price[symbol] for symbol, units in self._held.items()]
            net, gross = sum(values, ZERO), sum(map(abs, values), ZERO)
            equity = self._cash + net
            shares = (float(gross / equity), float(net / equity)) if equity > 0 else (None, None)
        self._equity_rows.append(
            (ts, self._cash, net, equity, *shares, self._traded, self._fees),
        )
        self._traded = self._fees = ZERO
        for symbol in sorted(self._held):
            self._add_row(ts, "mark", symbol, ZERO, ZERO, ZERO, ZERO)

    def snapshot(self) -> LedgerSnapshot:
        return LedgerSnapshot(
            ts=self._marked,
            cash=self._cash,
            equity=self._equity(),
            positions={symbol: self._held[symbol] for symbol in sorted(self._held)},
        )

    def tables(self) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        return (
            _table(self._equity_rows, schemas.EQUITY),
            _table(self._trade_rows, schemas.TRADES),
            _table(self._ledger_rows, schemas.LEDGER),
        )

    def _equity(self) -> Decimal:
        with localcontext(EXACT):
            return self._cash + sum(
                (units * self._price[symbol] for symbol, units in self._held.items()), ZERO
            )

    def _add_row(
        self,
        ts: int,
        kind: str,
        symbol: str,
        delta: Decimal,
        cash_delta: Decimal,
        fee: Decimal,
        realized: Decimal,
    ) -> None:
        units, cost = self._held.get(symbol, ZERO), self._cost.get(symbol, ZERO)
        price = self._price[symbol]
        with localcontext(EXACT):
            unrealized = units * (price - cost)
        self._ledger_rows.append(
            (
                len(self._ledger_rows) + 1,
                ts,
                kind,
                symbol,
                delta,
                price,
                cash_delta,
                fee,
                units,
                cost,
                realized,
                unrealized,
                self._cash,
                self._equity(),
            )
        )


def _table(rows: list[tuple[Any, ...]], schema: pl.Schema) -> pl.DataFrame:
    rounded = [
        tuple(v.quantize(PLACES, context=EXACT) if isinstance(v, Decimal) else v for v in row)
        for row in rows
    ]
    return pl.DataFrame(rounded, schema=schema, orient="row")
