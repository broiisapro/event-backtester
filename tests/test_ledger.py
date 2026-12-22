"""The accounts. The four examples at the top were worked out by hand, then written down."""

import math
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction

import polars as pl
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from evbt import schemas
from evbt.events import FillEvent, Side
from evbt.ledger import ExactLedger
from evbt.protocols import Ledger, LedgerError, LedgerSnapshot
from evbt.schemas import check_table

D = Decimal
TOLERANCE = D("1e-9")


def fill(
    fill_id: int,
    ts: int,
    side: Side,
    qty: float,
    price: float,
    fee: float = 0.0,
    symbol: str = "A",
    ref_price: float | None = None,
) -> FillEvent:
    return FillEvent(
        ts=ts,
        fill_id=fill_id,
        order_id=fill_id + 100,
        symbol=symbol,
        side=side,
        qty=qty,
        price=price,
        fee=fee,
        ref_price=price if ref_price is None else ref_price,
        order_ts=ts - 2,
        exec_ts=ts - 1,
    )


def last(table: pl.DataFrame, *columns: str) -> tuple[object, ...]:
    return table.select(columns).row(-1)


# Worked out by hand


def test_a_long_position() -> None:
    ledger = ExactLedger(10_000)

    # 10 x 100 = 1000 paid, and a fee of 1.
    ledger.apply_fill(fill(1, 10, "buy", 10, 100, fee=1))
    ledger.mark(10, {"A": 110})
    equity, _, rows = ledger.tables()
    assert last(equity, "cash", "positions_value", "equity") == (8999, 1100, 10_099)
    assert last(rows, "position", "avg_cost", "unrealized_pnl") == (10, 100, 100)

    # 10 x 120 = 1200 received, and a fee of 1.2. The gain is 10 x (120 - 100).
    ledger.apply_fill(fill(2, 20, "sell", 10, 120, fee=1.2))
    ledger.mark(20, {"A": 125})
    equity, _, rows = ledger.tables()
    assert last(equity, "cash", "positions_value", "equity") == (D("10197.8"), 0, D("10197.8"))
    assert last(rows, "kind", "position", "avg_cost") == ("fill", 0, 0)
    assert last(rows, "realized_pnl", "unrealized_pnl") == (200, 0)


def test_short_position_pnl_sign() -> None:
    ledger = ExactLedger(10_000)

    # Selling 10 at 100 brings in 1000, less a fee of 1. The debt is 10 units.
    ledger.apply_fill(fill(1, 10, "sell", 10, 100, fee=1))
    ledger.mark(10, {"A": 90})
    equity, _, rows = ledger.tables()
    assert last(equity, "cash", "positions_value", "equity") == (10_999, -900, 10_099)
    assert last(rows, "position", "avg_cost", "unrealized_pnl") == (-10, 100, 100)

    # A higher price is a loss for a short position.
    ledger.mark(20, {"A": 130})
    equity, _, rows = ledger.tables()
    assert last(equity, "equity") == (9699,)
    assert last(rows, "unrealized_pnl") == (-300,)

    # Buying back at 80 costs 800 and a fee of 0.8. The gain is 10 x (100 - 80).
    ledger.apply_fill(fill(2, 30, "buy", 10, 80, fee=0.8))
    ledger.mark(30, {"A": 80})
    equity, _, rows = ledger.tables()
    assert last(rows, "position", "realized_pnl") == (0, 200)
    assert last(equity, "cash", "equity") == (D("10198.2"), D("10198.2"))


def test_a_partial_close_keeps_the_average_cost() -> None:
    ledger = ExactLedger(10_000)

    # 10 at 100 and 10 at 130 cost 2300 together: 115 each.
    ledger.apply_fill(fill(1, 10, "buy", 10, 100))
    ledger.apply_fill(fill(2, 10, "buy", 10, 130))
    assert last(ledger.tables()[2], "position", "avg_cost") == (20, 115)

    # The gain on 5 of them is 5 x (125 - 115). The other 15 still cost 115 each.
    ledger.apply_fill(fill(3, 10, "sell", 5, 125))
    ledger.mark(10, {"A": 120})
    equity, _, rows = ledger.tables()
    assert rows["realized_pnl"].to_list() == [0, 0, 50, 0]
    assert last(rows, "position", "avg_cost", "unrealized_pnl") == (15, 115, 75)
    assert last(equity, "cash", "positions_value", "equity") == (8325, 1800, 10_125)


def test_a_trade_that_crosses_zero() -> None:
    ledger = ExactLedger(10_000)

    # Long 4 at 50. Selling 10 at 60 closes them for 4 x (60 - 50) and opens 6 short at 60.
    ledger.apply_fill(fill(1, 10, "buy", 4, 50))
    ledger.apply_fill(fill(2, 10, "sell", 10, 60, fee=3))
    ledger.mark(10, {"A": 55})
    equity, _, rows = ledger.tables()
    assert rows["realized_pnl"].to_list() == [0, 40, 0]
    assert last(rows, "position", "avg_cost", "unrealized_pnl") == (-6, 60, 30)
    # 10000 - 200 + 600 - 3, then 6 x 55 owed.
    assert last(equity, "cash", "positions_value", "equity") == (10_397, -330, 10_067)

    # And back again: buying 8 at 45 closes the 6 for 6 x (60 - 45) and opens 2 long at 45.
    ledger.apply_fill(fill(3, 20, "buy", 8, 45))
    row = last(ledger.tables()[2], "realized_pnl", "position", "avg_cost", "unrealized_pnl")
    assert row == (90, 2, 45, 0)


# Fees, rows and tables


def test_fees_applied_once_per_fill() -> None:
    ledger = ExactLedger(1000)
    ledger.apply_fill(fill(1, 10, "buy", 1, 100, fee=2))
    ledger.apply_fill(fill(2, 10, "sell", 1, 100, fee=3))
    ledger.mark(10, {"A": 100})
    ledger.mark(20, {"A": 100})
    ledger.apply_fill(fill(3, 30, "buy", 1, 100, fee=0.5))
    ledger.mark(30, {"A": 100})

    equity, trades, rows = ledger.tables()
    assert equity["equity"].to_list() == [995, 995, D("994.5")]
    assert equity["fees"].to_list() == [5, 0, D("0.5")]
    assert equity["traded_notional"].to_list() == [200, 0, 100]
    assert trades["fee"].to_list() == [2, 3, D("0.5")]
    assert rows["fee"].to_list() == [2, 3, D("0.5"), 0]
    assert rows["cash_delta"].to_list() == [-102, 97, D("-100.5"), 0]
    # A fee is not part of the gain or of the average cost.
    assert rows["realized_pnl"].to_list() == [0, 0, 0, 0]
    assert rows["avg_cost"].to_list() == [100, 0, 100, 100]


def test_rows_say_what_changed_and_what_the_account_is_afterwards() -> None:
    ledger = ExactLedger(1000)
    ledger.mark(5, {"B": 10})
    ledger.apply_fill(fill(1, 10, "buy", 2, 20, symbol="B", ref_price=19.9))
    ledger.apply_fill(fill(2, 10, "sell", 1, 50, symbol="A"))
    ledger.mark(10, {"A": 40, "B": 30})

    equity, trades, rows = ledger.tables()
    assert rows["row_id"].to_list() == [1, 2, 3, 4]
    assert rows["kind"].to_list() == ["fill", "fill", "mark", "mark"]
    assert rows["symbol"].to_list() == ["B", "A", "A", "B"]
    assert rows["qty_delta"].to_list() == [2, -1, 0, 0]
    assert rows["price"].to_list() == [20, 50, 40, 30]
    assert rows["cash"].to_list() == [960, 1010, 1010, 1010]
    # Row 1 values B at the fill. Row 2 values A at the fill and B at its last mark, 10.
    assert rows["equity"].to_list() == [1000, 980, 1030, 1030]
    assert trades.row(0) == (1, 101, "B", "buy", 2, 20, D("19.9"), 0, 8, 9, 10)
    assert last(equity, "gross_exposure", "net_exposure") == (100 / 1030, 20 / 1030)


def test_exposure_is_empty_when_there_is_no_equity_left() -> None:
    ledger = ExactLedger(100)
    ledger.apply_fill(fill(1, 10, "sell", 1, 100))
    ledger.mark(10, {"A": 200})
    ledger.mark(20, {"A": 300})
    equity = ledger.tables()[0]
    assert equity["equity"].to_list() == [0, -100]
    assert equity["gross_exposure"].to_list() == [None, None]
    assert equity["net_exposure"].to_list() == [None, None]


def test_very_large_amounts_stay_exact() -> None:
    ledger = ExactLedger(0)
    ledger.apply_fill(fill(1, 10, "buy", 123_456_789_012.125, 7_654_321.123456789))
    ledger.mark(10, {"A": 7_654_321.123456789})
    equity = ledger.tables()[0]
    # 123456789012125 x 7654321123456789 in whole numbers, with the point put back.
    digits = str(123_456_789_012_125 * 7_654_321_123_456_789)
    paid = D(f"{digits[:-12]}.{digits[-12:]}")
    assert last(equity, "cash", "positions_value", "equity") == (D(f"-{paid}"), paid, 0)


def test_empty_tables_have_the_agreed_columns() -> None:
    for table, schema in zip(
        ExactLedger(1).tables(), (schemas.EQUITY, schemas.TRADES, schemas.LEDGER), strict=True
    ):
        assert table.is_empty()
        check_table(table, schema)


def test_a_row_cannot_be_changed_after_it_is_written() -> None:
    ledger = ExactLedger(1000)
    ledger.apply_fill(fill(1, 10, "buy", 1, 100))
    ledger.mark(10, {"A": 100})
    before = ledger.tables()

    for rows in (ledger._equity_rows, ledger._trade_rows, ledger._ledger_rows):
        with pytest.raises(AttributeError):
            rows[0].ts = 99  # type: ignore[misc]

    for table in ledger.tables():
        table[0, "ts"] = 99
    for table, same in zip(ledger.tables(), before, strict=True):
        assert table.equals(same)

    ledger.apply_fill(fill(2, 20, "sell", 5, 70, fee=1))
    ledger.mark(20, {"A": 60})
    for table, old in zip(ledger.tables(), before, strict=True):
        assert table.head(old.height).equals(old)


def test_a_snapshot_stays_as_it_was() -> None:
    ledger: Ledger = ExactLedger(1000)
    empty = ledger.snapshot()
    assert empty == LedgerSnapshot(ts=None, cash=D(1000), equity=D(1000), positions={})

    ledger.apply_fill(fill(1, 10, "buy", 1, 100, symbol="B"))
    ledger.apply_fill(fill(2, 10, "sell", 2, 50, symbol="A"))
    unmarked = ledger.snapshot()
    assert unmarked == LedgerSnapshot(
        ts=None, cash=D(1000), equity=D(1000), positions={"A": D(-2), "B": D(1)}
    )
    assert list(unmarked.positions) == ["A", "B"]
    with pytest.raises(TypeError):
        unmarked.positions["A"] = D(0)  # type: ignore[index]

    ledger.mark(10, {"A": 40, "B": 100})
    marked = ledger.snapshot()
    assert marked.ts == 10
    assert marked.equity == 1020

    # A new fill moves cash, but a position is valued at its last mark until the next one.
    ledger.apply_fill(fill(3, 20, "buy", 2, 45, symbol="A"))
    assert ledger.snapshot().ts == 10
    assert ledger.snapshot().equity == 1010
    assert list(ledger.snapshot().positions) == ["B"]
    assert unmarked.positions == {"A": -2, "B": 1}


# What it refuses


def _booked() -> ExactLedger:
    ledger = ExactLedger(1000)
    ledger.apply_fill(fill(1, 10, "buy", 1, 100))
    ledger.mark(10, {"A": 100})
    ledger.apply_fill(fill(2, 20, "buy", 1, 100))
    return ledger


@pytest.mark.parametrize(
    ("action", "message"),
    [
        (lambda ledger: ledger.apply_fill(fill(2, 20, "buy", 1, 100)), "booked twice"),
        (lambda ledger: ledger.apply_fill(fill(3, 10, "buy", 1, 100)), "already valued"),
        (lambda ledger: ledger.apply_fill(fill(3, 15, "buy", 1, 100)), "before the last one"),
        (lambda ledger: ledger.apply_fill(fill(3, 20, "buy", 1e-9, 100)), "8 decimal places"),
        (lambda ledger: ledger.apply_fill(fill(3, 20, "buy", 1 / 3, 100)), "8 decimal places"),
        (lambda ledger: ledger.apply_fill(fill(3, 20, "buy", 1, 0)), "above zero"),
        (lambda ledger: ledger.apply_fill(fill(3, 20, "buy", 1, math.nan)), "finite"),
        (lambda ledger: ledger.apply_fill(fill(3, 20, "buy", 1, 100, fee=math.inf)), "finite"),
        (lambda ledger: ledger.apply_fill(fill(3, 20, "buy", 1, 100, fee=-1)), "below zero"),
        (lambda ledger: ledger.mark(10, {"A": 100}), "isn't later"),
        (lambda ledger: ledger.mark(19, {"A": 100}), "before the last fill"),
        (lambda ledger: ledger.mark(20, {"B": 100}), "without a price: A"),
        (lambda ledger: ledger.mark(20, {"A": math.nan}), "finite"),
        (lambda ledger: ledger.mark(20, {"A": -1}), "above zero"),
    ],
)
def test_a_mistake_is_refused_and_books_nothing(
    action: Callable[[ExactLedger], None], message: str
) -> None:
    ledger = _booked()
    with pytest.raises(LedgerError, match=message):
        action(ledger)

    untouched = _booked()
    assert ledger.snapshot() == untouched.snapshot()
    ledger.mark(20, {"A": 90})
    untouched.mark(20, {"A": 90})
    for table, expected in zip(ledger.tables(), untouched.tables(), strict=True):
        assert table.equals(expected)


@pytest.mark.parametrize("field", ["_cash", "_realized", "_fees"])
def test_accounts_that_do_not_add_up_are_reported(field: str) -> None:
    ledger = _booked()
    setattr(ledger, field, getattr(ledger, field) + D("0.00000001"))
    with pytest.raises(LedgerError, match="don't add up"):
        ledger.mark(20, {"A": 100})
    assert ledger.tables()[0].height == 1


# Random trading

SYMBOLS = ("A", "B", "C")
cents = st.integers(1, 10_000_000).map(lambda n: n / 100)
any_price = st.floats(1e-4, 1e6)
sizes = st.integers(1, 10**12).map(lambda n: n / 10**8)
fees = st.floats(0, 100)
sides = st.sampled_from(["buy", "sell"])


def moments(
    prices: st.SearchStrategy[float],
) -> st.SearchStrategy[list[tuple[list[tuple[str, Side, float, float, float]], dict[str, float]]]]:
    """Some fills, then a close for every asset, up to 30 times."""
    trades = st.lists(st.tuples(st.sampled_from(SYMBOLS), sides, sizes, prices, fees), max_size=5)
    closes = st.fixed_dictionaries(dict.fromkeys(SYMBOLS, prices))
    return st.lists(st.tuples(trades, closes), min_size=1, max_size=30)


def replay(
    steps: list[tuple[list[tuple[str, Side, float, float, float]], dict[str, float]]],
) -> ExactLedger:
    ledger = ExactLedger(1_000_000)
    fill_id = 0
    for ts, (trades, closes) in enumerate(steps, start=1):
        for symbol, side, qty, price, fee in trades:
            fill_id += 1
            ledger.apply_fill(fill(fill_id, ts, side, qty, price, fee, symbol))
        ledger.mark(ts, closes)
    return ledger


@settings(max_examples=300, deadline=None)
@given(steps=moments(any_price))
@example(steps=[([("A", "buy", 3.0, 0.1, 0.0), ("A", "sell", 1.0, 0.1, 0.0)], {"A": 0.1})])
def test_equity_reconciles_every_bar(
    steps: list[tuple[list[tuple[str, Side, float, float, float]], dict[str, float]]],
) -> None:
    """Both ways of working out equity agree, using only what was written to the tables."""
    equity, trades, rows = replay(steps).tables()
    for table, schema in zip(
        (equity, trades, rows), (schemas.EQUITY, schemas.TRADES, schemas.LEDGER), strict=True
    ):
        check_table(table, schema)

    assert equity.height == len(steps)
    for row in equity.iter_rows(named=True):
        so_far = rows.filter(pl.col("ts") <= row["ts"])
        now = so_far.filter((pl.col("ts") == row["ts"]) & (pl.col("kind") == "mark"))
        assert abs(row["equity"] - row["cash"] - row["positions_value"]) <= TOLERANCE

        value = sum((r["position"] * r["price"] for r in now.iter_rows(named=True)), D(0))
        assert abs(row["equity"] - row["cash"] - value) <= TOLERANCE

        gains = sum(so_far["realized_pnl"], D(0)) + sum(now["unrealized_pnl"], D(0))
        assert row["equity"] == 1_000_000 + gains - sum(so_far["fee"], D(0))
        assert row["cash"] == 1_000_000 + sum(so_far["cash_delta"], D(0))


@settings(max_examples=300, deadline=None)
@given(steps=moments(cents))
def test_accounts_match_a_plain_recount(
    steps: list[tuple[list[tuple[str, Side, float, float, float]], dict[str, float]]],
) -> None:
    """The same trades added up as exact fractions, without an average cost anywhere."""
    ledger = replay(steps)
    cash = Fraction(1_000_000)
    units = dict.fromkeys(SYMBOLS, Fraction(0))
    recounted = []
    for trades, closes in steps:
        for symbol, side, qty, price, fee in trades:
            signed = Fraction(repr(qty)) * (1 if side == "buy" else -1)
            units[symbol] += signed
            cash -= signed * Fraction(repr(price)) + Fraction(repr(fee))
        recounted.append(cash + sum(units[s] * Fraction(repr(closes[s])) for s in SYMBOLS))

    for booked, expected in zip(ledger.tables()[0]["equity"], recounted, strict=True):
        assert abs(Fraction(booked) - expected) <= Fraction(1, 10**9)
    assert ledger.snapshot().positions == {s: D(repr(float(u))) for s, u in units.items() if u}
