"""Delay, size limits, limit orders and cancelling."""

import math
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evbt.config import CostConfig, FixedSlippage
from evbt.events import OrderEvent, Side
from evbt.execution.bar_broker import BarBroker
from tests.test_broker import DAY, bar, market


def limit(
    order_id: int, sent_after_day: int, side: Side, limit_price: float, qty: float = 1
) -> OrderEvent:
    return OrderEvent(
        ts=(sent_after_day + 1) * DAY,
        order_id=order_id,
        symbol="A",
        side=side,
        qty=qty,
        kind="limit",
        limit_price=limit_price,
    )


# Delay


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_an_order_waits_for_the_delay(delay: int) -> None:
    broker = BarBroker(CostConfig(delay_bars=delay))
    broker.submit(market(1, 0))
    for day in range(1, 1 + delay):
        assert broker.on_market_event(bar(day)) == []
    (fill,) = broker.on_market_event(bar(1 + delay, open=107))
    assert (fill.price, fill.order_ts, fill.exec_ts) == (107, DAY, (1 + delay) * DAY)


def test_the_delay_counts_bars_of_the_same_symbol_and_applies_to_limit_orders() -> None:
    broker = BarBroker(CostConfig(delay_bars=1))
    broker.submit(limit(1, 0, "buy", 100))
    assert broker.on_market_event(bar(1, symbol="B")) == []
    assert broker.on_market_event(bar(1, open=90)) == []
    assert [f.price for f in broker.on_market_event(bar(2, open=95))] == [95]


# Size limits


def test_an_order_four_times_the_limit_fills_over_four_bars() -> None:
    costs = CostConfig(max_participation=0.1, fee_fixed=2)
    broker = BarBroker(costs)
    broker.submit(market(1, 0, qty=400))
    fills = [f for day in range(1, 7) for f in broker.on_market_event(bar(day, open=100 + day))]
    assert [f.qty for f in fills] == [100, 100, 100, 100]
    assert [f.price for f in fills] == [101, 102, 103, 104]
    assert [f.fill_id for f in fills] == [1, 2, 3, 4]
    assert [f.fee for f in fills] == [2, 2, 2, 2]


@pytest.mark.parametrize("share", [None, 0.5])
def test_a_bar_without_volume_fills_nothing(share: float | None) -> None:
    broker = BarBroker(CostConfig(max_participation=share))
    broker.submit(market(1, 0))
    broker.submit(limit(2, 0, "buy", 200))
    assert broker.on_market_event(bar(1, volume=0)) == []
    assert [f.order_id for f in broker.on_market_event(bar(2))] == [1, 2]


def test_a_bar_whose_volume_is_not_known_fills_when_there_is_no_limit() -> None:
    broker = BarBroker(CostConfig())
    broker.submit(market(1, 0, qty=5))
    broker.submit(limit(2, 0, "buy", 200))
    fills = broker.on_market_event(bar(1, open=103, volume=math.nan))
    assert [(f.order_id, f.qty, f.price) for f in fills] == [(1, 5, 103), (2, 1, 103)]


def test_a_share_of_a_volume_that_is_not_known_is_an_error() -> None:
    """Filling nothing would look like a result, and filling everything would ignore the limit."""
    broker = BarBroker(CostConfig(max_participation=0.1))
    unknown = bar(1, volume=math.nan)
    assert broker.on_market_event(unknown) == [], "no order, so no question"
    broker.submit(market(1, 0))
    with pytest.raises(ValueError, match=r"max_participation.*volume of A.*not known"):
        broker.on_market_event(unknown)


def test_two_orders_share_the_volume_of_a_bar_by_id() -> None:
    broker = BarBroker(CostConfig(max_participation=0.1))
    # Handed over in the other order on purpose. Buys and sells share the same limit.
    broker.submit(market(2, 0, "sell", qty=70))
    broker.submit(market(1, 0, "buy", qty=80))
    first = broker.on_market_event(bar(1))
    assert [(f.order_id, f.qty) for f in first] == [(1, 80), (2, 20)]
    second = broker.on_market_event(bar(2))
    assert [(f.order_id, f.qty) for f in second] == [(2, 50)]


def test_a_very_large_volume_limit_leaves_no_crumbs_for_the_next_order() -> None:
    # A tenth is 333333333.33333333, which has more digits than a float can hold.
    broker = BarBroker(CostConfig(max_participation=0.1, fee_fixed=1))
    broker.submit(market(1, 0, qty=1e10))
    broker.submit(market(2, 0, qty=1e10))
    (fill,) = broker.on_market_event(bar(1, volume=3333333333.3333333))
    assert (fill.order_id, fill.qty) == (1, 333333333.333333)


def test_a_limit_order_out_of_reach_uses_up_no_volume() -> None:
    broker = BarBroker(CostConfig(max_participation=0.1))
    broker.submit(limit(1, 0, "buy", 50, qty=100))
    broker.submit(market(2, 0, qty=100))
    assert [(f.order_id, f.qty) for f in broker.on_market_event(bar(1))] == [(2, 100)]


@given(
    sizes=st.lists(st.floats(1e-8, 1e5), min_size=1, max_size=5),
    volumes=st.lists(st.floats(0, 1e5), min_size=1, max_size=10),
    share=st.floats(0.001, 1),
)
def test_parts_never_exceed_the_order_or_the_volume(
    sizes: list[float], volumes: list[float], share: float
) -> None:
    broker = BarBroker(CostConfig(max_participation=share))
    for order_id, qty in enumerate(sizes, start=1):
        broker.submit(market(order_id, 0, qty=qty))
    filled = dict.fromkeys(range(1, len(sizes) + 1), Decimal(0))
    for day, volume in enumerate(volumes, start=1):
        fills = broker.on_market_event(bar(day, volume=volume))
        total = sum((Decimal(repr(f.qty)) for f in fills), Decimal(0))
        assert total <= Decimal(repr(share)) * Decimal(repr(volume))
        for f in fills:
            filled[f.order_id] += Decimal(repr(f.qty))
    for order_id, qty in enumerate(sizes, start=1):
        assert filled[order_id] <= Decimal(repr(qty))


# Limit orders


@pytest.mark.parametrize(
    ("side", "limit_price", "price", "at"),
    [
        ("buy", 95, 95, 2 * DAY),  # touched exactly at the low
        ("buy", 97, 97, 2 * DAY),  # reached inside the bar
        ("buy", 100, 100, DAY),  # equal to the open
        ("buy", 104, 100, DAY),  # already better at the open
        ("buy", 94.99, None, None),  # missed
        ("sell", 108, 108, 2 * DAY),
        ("sell", 103, 103, 2 * DAY),
        ("sell", 100, 100, DAY),
        ("sell", 96, 100, DAY),
        ("sell", 108.01, None, None),
    ],
)
def test_a_limit_order_fills_at_its_limit_or_better(
    side: Side, limit_price: float, price: float | None, at: int | None
) -> None:
    costs = CostConfig(
        half_spread_bps=50, slippage=FixedSlippage(kind="fixed", bps=50), fee_bps=10, fee_fixed=1
    )
    broker = BarBroker(costs)
    broker.submit(limit(1, 0, side, limit_price, qty=2))
    fills = broker.on_market_event(bar(1, open=100, high=108, low=95, close=101))
    if price is None:
        assert fills == []
        return
    (fill,) = fills
    # No spread and no slippage, but the fee applies.
    assert (fill.price, fill.ref_price, fill.exec_ts) == (price, price, at)
    assert fill.fee == pytest.approx(2 * price * 0.001 + 1, abs=1e-12)


def test_a_missed_limit_order_stays_until_it_is_reached() -> None:
    broker = BarBroker(CostConfig())
    broker.submit(limit(1, 0, "buy", 90))
    assert broker.on_market_event(bar(1, low=91)) == []
    assert broker.on_market_event(bar(2, low=90.5)) == []
    assert [f.price for f in broker.on_market_event(bar(3, low=89))] == [90]
    assert broker.on_market_event(bar(4, low=80)) == []


def test_a_limit_order_fills_in_parts_too() -> None:
    broker = BarBroker(CostConfig(max_participation=0.1))
    broker.submit(limit(1, 0, "sell", 105, qty=150))
    days = [bar(1, high=106), bar(2, high=104), bar(3, open=107)]
    fills = [f for day in days for f in broker.on_market_event(day)]
    assert [(f.qty, f.price, f.exec_ts) for f in fills] == [(100, 105, 2 * DAY), (50, 107, 3 * DAY)]


# Cancelling


def test_cancelling_a_half_filled_order_drops_the_rest() -> None:
    broker = BarBroker(CostConfig(max_participation=0.1))
    broker.submit(market(1, 0, qty=200))
    assert [f.qty for f in broker.on_market_event(bar(1))] == [100]
    assert broker.cancel(1) is True
    assert broker.on_market_event(bar(2)) == []
    assert broker.cancel(1) is False


def test_cancel_is_false_when_nothing_is_waiting() -> None:
    broker = BarBroker(CostConfig())
    assert broker.cancel(7) is False
    broker.submit(market(1, 0))
    broker.on_market_event(bar(1))
    assert broker.cancel(1) is False
    with pytest.raises(ValueError, match="used before"):
        broker.submit(market(1, 1))
