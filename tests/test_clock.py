"""The queue: time order first, then the order in which events were pushed."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evbt.clock import ClockError, EventQueue
from evbt.events import (
    Bar,
    Event,
    FillEvent,
    MarketEvent,
    OrderEvent,
    SignalEvent,
    TimerEvent,
)


def one_of_each(ts: int) -> list[Event]:
    bar = Bar(
        symbol="A",
        ts_open=ts - 1,
        ts_close=ts,
        open=1.0,
        high=1.0,
        low=1.0,
        close=1.0,
        volume=1.0,
    )
    return [
        MarketEvent(ts=ts, bar=bar),
        SignalEvent(ts=ts, symbol="A", target_weight=0.5),
        OrderEvent(ts=ts, order_id=1, symbol="A", side="buy", qty=1.0, kind="market"),
        FillEvent(
            ts=ts,
            fill_id=1,
            order_id=1,
            symbol="A",
            side="buy",
            qty=1.0,
            price=1.0,
            fee=0.0,
            ref_price=1.0,
            order_ts=ts - 1,
            exec_ts=ts - 1,
        ),
        TimerEvent(ts=ts, name="t"),
    ]


def drain(queue: EventQueue) -> list[Event]:
    return [queue.pop() for _ in range(len(queue))]


@given(st.permutations(one_of_each(100)))
def test_equal_timestamps_come_out_in_push_order_whatever_the_type(events: list[Event]) -> None:
    queue = EventQueue()
    for event in events:
        queue.push(event)
    assert drain(queue) == events


@given(st.lists(st.integers(min_value=-(2**62), max_value=2**62)))
def test_any_pushes_come_out_sorted_and_complete(stamps: list[int]) -> None:
    events = [TimerEvent(ts=ts, name=str(i)) for i, ts in enumerate(stamps)]
    queue = EventQueue()
    for event in events:
        queue.push(event)
    # sorted() is stable, so events with equal times keep their push order.
    assert drain(queue) == sorted(events, key=lambda e: e.ts)


@given(st.lists(st.one_of(st.none(), st.integers(0, 50))))
def test_pushes_between_pops_never_turn_time_back(steps: list[int | None]) -> None:
    """None pops one event; a number pushes one that many microseconds after now."""
    queue = EventQueue()
    pushed: list[Event] = []
    popped: list[Event] = []
    for i, step in enumerate(steps):
        if step is not None:
            event = TimerEvent(ts=(queue.now or 0) + step, name=str(i))
            queue.push(event)
            pushed.append(event)
        elif len(queue):
            popped.append(queue.pop())
    popped += drain(queue)
    assert [e.ts for e in popped] == sorted(e.ts for e in popped)
    assert popped == sorted(pushed, key=lambda e: e.ts)


def test_an_event_in_the_past_is_refused_and_changes_nothing() -> None:
    queue = EventQueue()
    queue.push(TimerEvent(ts=10, name="first"))
    queue.pop()
    with pytest.raises(ClockError, match=r"9.*10"):
        queue.push(TimerEvent(ts=9, name="late"))
    assert len(queue) == 0
    assert queue.now == 10


def test_an_event_right_now_is_allowed() -> None:
    queue = EventQueue()
    queue.push(TimerEvent(ts=10, name="first"))
    queue.pop()
    queue.push(TimerEvent(ts=10, name="second"))
    assert queue.pop().ts == 10


def test_now_moves_on_pop_and_not_on_push_or_peek() -> None:
    queue = EventQueue()
    seen = [(queue.now, queue.peek_ts())]
    queue.push(TimerEvent(ts=7, name="t"))
    seen.append((queue.now, queue.peek_ts()))
    queue.pop()
    seen.append((queue.now, queue.peek_ts()))
    assert seen == [(None, None), (None, 7), (7, None)]


def test_an_empty_queue_has_nothing_to_pop() -> None:
    with pytest.raises(IndexError, match="empty"):
        EventQueue().pop()
