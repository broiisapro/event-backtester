"""Order-book events, and the whole numbers they count in."""

from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evbt.events import BookChange, BookSnapshot, Instrument, TradePrint

BTC = Instrument(symbol="BTC-USD", tick_size=Decimal("0.01"), lot_size=Decimal("1e-8"))


def test_ticks_and_lots_turn_into_prices_and_sizes_and_back() -> None:
    assert BTC.ticks(27123.45) == 2_712_345
    assert BTC.price(2_712_345) == 27123.45
    assert BTC.lots(0.12345678) == 12_345_678
    assert BTC.qty(12_345_678) == 0.12345678


@given(st.integers(1, 10**9), st.integers(1, 10**13))
def test_nothing_is_lost_on_the_way_there_and_back(ticks: int, lots: int) -> None:
    assert BTC.ticks(BTC.price(ticks)) == ticks
    assert BTC.lots(BTC.qty(lots)) == lots


def test_a_price_between_two_ticks_is_refused_and_a_size_is_rounded_down() -> None:
    with pytest.raises(ValueError, match=r"BTC-USD.*0\.01"):
        BTC.ticks(27123.456)
    coarse = Instrument(symbol="X", tick_size=Decimal("0.5"), lot_size=Decimal("0.001"))
    assert coarse.lots(0.0129) == 12


@pytest.mark.parametrize(
    ("tick", "lot"), [("0", "1"), ("-1", "1"), ("1", "0"), ("1", "1e-9"), ("NaN", "1")]
)
def test_steps_that_cannot_work_are_refused(tick: str, lot: str) -> None:
    with pytest.raises(ValueError, match=r"tick_size|lot_size"):
        Instrument(symbol="X", tick_size=Decimal(tick), lot_size=Decimal(lot))


def change(size: int = 5, price: int = 100) -> BookChange:
    return BookChange(
        ts=2, exchange_ts=1, symbol="X", side="bid", price_ticks=price, size_lots=size
    )


def test_a_change_gives_the_new_total_and_zero_removes_the_level() -> None:
    assert change(0).size_lots == 0
    with pytest.raises(ValueError, match="size_lots"):
        change(-1)


def test_a_trade_has_a_size_and_may_not_know_who_took() -> None:
    trade = TradePrint(
        ts=2, exchange_ts=1, symbol="X", taker_side=None, price_ticks=100, size_lots=1
    )
    assert trade.taker_side is None
    with pytest.raises(ValueError, match="size_lots"):
        TradePrint(ts=2, exchange_ts=1, symbol="X", taker_side="buy", price_ticks=100, size_lots=0)


def snapshot(bids: tuple[tuple[int, int], ...], asks: tuple[tuple[int, int], ...]) -> BookSnapshot:
    return BookSnapshot(ts=2, exchange_ts=1, symbol="X", bids=bids, asks=asks)


def test_a_snapshot_lists_both_sides_from_the_best_price_on() -> None:
    assert snapshot(((99, 1), (98, 2)), ((101, 1), (105, 2))).asks[0] == (101, 1)
    assert snapshot((), ()).bids == (), "an empty side is possible"
    for bids, asks in [
        (((98, 1), (99, 1)), ()),
        ((), ((105, 1), (101, 1))),
        (((99, 1), (99, 1)), ()),
        (((99, 0),), ()),
    ]:
        with pytest.raises(ValueError, match=r"bids|asks"):
            snapshot(bids, asks)
