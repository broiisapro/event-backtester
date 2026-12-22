"""Event types: what they hold, and what they refuse."""

import math
from typing import Any

import numpy as np
import pytest

from evbt.events import (
    Bar,
    FillEvent,
    MarketEvent,
    OrderEvent,
    SignalEvent,
    TimerEvent,
    round_qty,
)

BAR = Bar(
    symbol="BTC-USD",
    ts_open=0,
    ts_close=86_400_000_000,
    open=100.0,
    high=110.0,
    low=95.0,
    close=105.0,
    volume=12.5,
)


def order(**changes: Any) -> OrderEvent:
    values: dict[str, Any] = {
        "ts": 1,
        "order_id": 1,
        "symbol": "BTC-USD",
        "side": "buy",
        "qty": 2.0,
        "kind": "market",
    }
    return OrderEvent(**(values | changes))


def test_events_cannot_be_changed() -> None:
    event = TimerEvent(ts=5, name="rebalance")
    with pytest.raises(AttributeError):
        event.ts = 6  # type: ignore[misc]


def test_events_take_keywords_only() -> None:
    with pytest.raises(TypeError):
        TimerEvent(5, "rebalance")  # type: ignore[call-arg]


def test_a_bar_reaches_the_clock_at_its_close() -> None:
    assert MarketEvent(ts=BAR.ts_close, bar=BAR).ts == BAR.ts_close
    with pytest.raises(ValueError, match="ts_close"):
        MarketEvent(ts=BAR.ts_open, bar=BAR)


def test_a_bar_closes_after_it_opens() -> None:
    with pytest.raises(ValueError, match="ts_open"):
        Bar(
            symbol="X",
            ts_open=10,
            ts_close=10,
            open=1.0,
            high=1.0,
            low=1.0,
            close=1.0,
            volume=0.0,
        )


@pytest.mark.parametrize("qty", [0.0, -1.0, math.nan, math.inf])
def test_an_order_needs_a_positive_size(qty: float) -> None:
    with pytest.raises(ValueError, match="qty"):
        order(qty=qty)


def test_a_limit_order_needs_a_price_and_a_market_order_refuses_one() -> None:
    assert order(kind="limit", limit_price=99.0).limit_price == 99.0
    assert order().limit_price is None
    with pytest.raises(ValueError, match="limit_price"):
        order(kind="limit")
    with pytest.raises(ValueError, match="limit_price"):
        order(kind="market", limit_price=99.0)
    with pytest.raises(ValueError, match="limit_price"):
        order(kind="limit", limit_price=math.nan)


def fill(**changes: Any) -> FillEvent:
    values: dict[str, Any] = {
        "ts": 30,
        "fill_id": 1,
        "order_id": 1,
        "symbol": "BTC-USD",
        "side": "buy",
        "qty": 1.0,
        "price": 103.103,
        "fee": 0.1,
        "ref_price": 103.0,
        "order_ts": 10,
        "exec_ts": 20,
    }
    return FillEvent(**(values | changes))


def test_a_fill_happens_after_its_order_and_before_it_is_learned_of() -> None:
    assert fill().exec_ts == 20
    assert fill(order_ts=20).order_ts == 20, "an order can trade the moment it's sent"
    with pytest.raises(ValueError, match="order_ts"):
        fill(order_ts=21)
    with pytest.raises(ValueError, match="exec_ts"):
        fill(exec_ts=31)


@pytest.mark.parametrize("qty", [0.0, -1.0, math.nan, math.inf])
def test_a_fill_needs_a_positive_size(qty: float) -> None:
    with pytest.raises(ValueError, match="qty"):
        fill(qty=qty)


def test_a_signal_can_be_short() -> None:
    assert SignalEvent(ts=1, symbol="BTC-USD", target_weight=-0.25).target_weight == -0.25
    with pytest.raises(ValueError, match="target_weight"):
        SignalEvent(ts=1, symbol="BTC-USD", target_weight=math.nan)


@pytest.mark.parametrize(
    ("qty", "rounded"),
    [
        (0.29, 0.29),
        (1.999999999, 1.99999999),
        (1e-9, 0.0),
        (3.0, 3.0),
        (1234567.123456789, 1234567.12345678),
    ],
)
def test_sizes_are_rounded_down_to_eight_places(qty: float, rounded: float) -> None:
    assert round_qty(qty) == rounded


def test_sizes_worked_out_with_numpy_are_rounded_too() -> None:
    rounded = round_qty(np.float64(1.999999999))
    assert rounded == 1.99999999
    assert type(rounded) is float


@pytest.mark.parametrize("qty", [math.nan, math.inf])
def test_a_size_that_is_not_a_number_cannot_be_rounded(qty: float) -> None:
    with pytest.raises(ValueError, match="qty"):
        round_qty(qty)
