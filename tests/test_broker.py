"""Market orders: when they fill, at what price, and with what fee."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evbt.config import CostConfig, FixedSlippage, RangeSlippage
from evbt.events import Bar, FillEvent, MarketEvent, OrderEvent, Side
from evbt.execution.bar_broker import BarBroker
from evbt.protocols import Broker

DAY = 86_400_000_000


def bar(
    day: int,
    open: float = 100,
    high: float | None = None,
    low: float | None = None,
    close: float | None = None,
    volume: float = 1000,
    symbol: str = "A",
) -> MarketEvent:
    """The bar of one day. It opens the moment the day before closes."""
    close = open if close is None else close
    return MarketEvent(
        ts=(day + 1) * DAY,
        bar=Bar(
            symbol=symbol,
            ts_open=day * DAY,
            ts_close=(day + 1) * DAY,
            open=open,
            high=max(open, close) if high is None else high,
            low=min(open, close) if low is None else low,
            close=close,
            volume=volume,
        ),
    )


def market(
    order_id: int, sent_after_day: int, side: Side = "buy", qty: float = 1, symbol: str = "A"
) -> OrderEvent:
    """An order sent when that day's bar closes."""
    return OrderEvent(
        ts=(sent_after_day + 1) * DAY,
        order_id=order_id,
        symbol=symbol,
        side=side,
        qty=qty,
        kind="market",
    )


def fill_one(
    costs: CostConfig, event: MarketEvent, side: Side = "buy", qty: float = 1
) -> FillEvent:
    broker = BarBroker(costs)
    broker.submit(market(1, 0, side, qty))
    (fill,) = broker.on_market_event(event)
    return fill


def test_order_at_t_fills_at_next_open_not_current_close() -> None:
    broker: Broker = BarBroker(CostConfig())
    monday = bar(0, open=98, close=100)
    assert broker.on_market_event(monday) == []
    broker.submit(market(1, sent_after_day=0))

    # Showing it Monday's bar again must not fill the order that bar led to.
    assert broker.on_market_event(monday) == []

    (fill,) = broker.on_market_event(bar(1, open=103, close=110))
    assert fill.price == 103
    assert (fill.order_ts, fill.exec_ts, fill.ts) == (DAY, DAY, 2 * DAY)
    assert broker.on_market_event(bar(2)) == []


def test_the_worked_example_of_a_buy_with_costs() -> None:
    """Monday closes at 100, Tuesday opens at 103, half-spread and slippage are 10 bps."""
    costs = CostConfig(half_spread_bps=4, slippage=FixedSlippage(kind="fixed", bps=6))
    broker = BarBroker(costs)
    broker.on_market_event(bar(0, open=99, close=100))
    broker.submit(market(1, sent_after_day=0, qty=2))
    assert broker.on_market_event(bar(1, open=103, close=105)) == [
        FillEvent(
            ts=2 * DAY,
            fill_id=1,
            order_id=1,
            symbol="A",
            side="buy",
            qty=2,
            price=103.103,
            fee=0,
            ref_price=103,
            order_ts=DAY,
            exec_ts=DAY,
        )
    ]


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_without_costs_the_price_is_the_open(side: Side) -> None:
    fill = fill_one(CostConfig(), bar(1, open=103.7, high=120, low=90), side)
    assert (fill.price, fill.ref_price, fill.fee) == (103.7, 103.7, 0)


def test_fixed_slippage_and_spread_move_the_price_against_the_order() -> None:
    costs = CostConfig(half_spread_bps=20, slippage=FixedSlippage(kind="fixed", bps=30))
    event = bar(1, open=200, high=260, low=180)
    assert fill_one(costs, event, "buy").price == pytest.approx(201, abs=1e-12)
    assert fill_one(costs, event, "sell").price == pytest.approx(199, abs=1e-12)


def test_range_slippage_grows_with_the_bar_and_adds_to_the_spread() -> None:
    # The range is 80 of 200, and a tenth of that share is 4 %. The spread adds 1 %.
    costs = CostConfig(half_spread_bps=100, slippage=RangeSlippage(kind="range", k=0.1))
    event = bar(1, open=200, high=260, low=180)
    assert fill_one(costs, event, "buy").price == pytest.approx(210, abs=1e-12)
    assert fill_one(costs, event, "sell").price == pytest.approx(190, abs=1e-12)


bps = st.floats(0.01, 1000)
slippages = st.one_of(
    st.builds(FixedSlippage, kind=st.just("fixed"), bps=bps),
    st.builds(RangeSlippage, kind=st.just("range"), k=st.floats(0.01, 0.5)),
)


@given(slippage=slippages, spread=bps, open=st.floats(0.01, 1e6), up=st.floats(0.01, 0.5))
def test_buys_pay_more_and_sells_get_less(
    slippage: FixedSlippage | RangeSlippage, spread: float, open: float, up: float
) -> None:
    event = bar(1, open=open, high=open * (1 + up), low=open)
    for costs in (CostConfig(slippage=slippage), CostConfig(half_spread_bps=spread)):
        buy, sell = fill_one(costs, event, "buy"), fill_one(costs, event, "sell")
        assert sell.price < open < buy.price
        assert buy.ref_price == sell.ref_price == open


def test_the_fee_is_a_share_of_the_traded_amount_plus_a_fixed_part() -> None:
    costs = CostConfig(half_spread_bps=100, fee_bps=10, fee_fixed=0.5)
    fill = fill_one(costs, bar(1, open=100), "buy", qty=20)
    # The spread is in the price, 101, and in the fee only as part of what was paid.
    assert fill.price == pytest.approx(101, abs=1e-12)
    assert fill.fee == pytest.approx(20 * 101 * 0.001 + 0.5, abs=1e-12)


def test_a_sale_that_would_get_nothing_is_an_error() -> None:
    costs = CostConfig(slippage=RangeSlippage(kind="range", k=1))
    with pytest.raises(ValueError, match="would get nothing"):
        fill_one(costs, bar(1, open=100, high=110, low=5), "sell")


def test_orders_fill_only_on_bars_of_their_own_symbol() -> None:
    broker = BarBroker(CostConfig())
    broker.submit(market(1, 0, symbol="B"))
    broker.submit(market(2, 0, symbol="A"))
    assert [f.order_id for f in broker.on_market_event(bar(1, symbol="A"))] == [2]
    (fill,) = broker.on_market_event(bar(1, symbol="B"))
    assert (fill.order_id, fill.fill_id) == (1, 2)


def test_an_order_does_not_fill_in_a_bar_that_was_already_under_way() -> None:
    """With hourly bars of one asset and daily bars of another, orders come mid-day."""
    broker = BarBroker(CostConfig())
    noon = DAY + DAY // 2
    broker.submit(OrderEvent(ts=noon, order_id=1, symbol="A", side="buy", qty=1, kind="market"))
    assert broker.on_market_event(bar(1)) == []
    (fill,) = broker.on_market_event(bar(2, open=104))
    assert (fill.price, fill.exec_ts) == (104, 2 * DAY)


def test_an_order_id_can_be_used_once() -> None:
    broker = BarBroker(CostConfig())
    broker.submit(market(1, 0))
    with pytest.raises(ValueError, match="used before"):
        broker.submit(market(1, 0))
    broker.on_market_event(bar(1))
    with pytest.raises(ValueError, match="used before"):
        broker.submit(market(1, 1, symbol="B"))


def test_a_size_too_small_to_trade_is_refused() -> None:
    broker = BarBroker(CostConfig())
    with pytest.raises(ValueError, match="too small"):
        broker.submit(market(1, 0, qty=1e-9))
    broker.submit(market(1, 0, qty=0.123456789))
    assert broker.on_market_event(bar(1))[0].qty == 0.12345678
