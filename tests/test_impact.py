"""The square-root rule for what a large order costs, and the past it is fed with."""

import datetime as dt
import math
from statistics import stdev

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from evbt.data.handler import BarHandler
from evbt.data.volume import DollarVolume, VolumeError, from_bars
from evbt.execution.impact import PastMarket, impact_cost, past_market
from evbt.protocols import LookaheadError
from evbt.synth import day_start, synth_bars

FINE = {"order_usd": 1e6, "daily_volume_usd": 1e8, "daily_volatility": 0.04, "y": 1.0}


def test_the_worked_example_on_the_execution_page() -> None:
    # 1 % of the day's volume, at 4 % daily volatility: 0.5 * 0.04 * sqrt(0.01) = 0.002.
    share = impact_cost(1e6, daily_volume_usd=1e8, daily_volatility=0.04, y=0.5)
    assert share == pytest.approx(0.002, rel=1e-12)
    larger = impact_cost(4e6, daily_volume_usd=1e8, daily_volatility=0.04, y=0.5)
    assert (round(share * 1e6), round(larger * 4e6)) == (2_000, 16_000)


@given(
    order=st.floats(1, 1e9),
    volume=st.floats(1e3, 1e12),
    vol=st.floats(1e-4, 1),
    y=st.floats(0.1, 5),
)
def test_four_times_the_size_costs_twice_as_much_per_unit(
    order: float, volume: float, vol: float, y: float
) -> None:
    one = impact_cost(order, daily_volume_usd=volume, daily_volatility=vol, y=y)
    four = impact_cost(4 * order, daily_volume_usd=volume, daily_volatility=vol, y=y)
    assert one > 0
    assert four == pytest.approx(2 * one, rel=1e-12)


def test_no_order_and_a_price_that_never_moves_cost_nothing() -> None:
    assert impact_cost(0, daily_volume_usd=1e8, daily_volatility=0.04, y=1) == 0
    assert impact_cost(1e6, daily_volume_usd=1e8, daily_volatility=0, y=1) == 0


@pytest.mark.parametrize("volume", [0, -1, math.nan, math.inf])
def test_a_volume_that_is_zero_or_not_known_is_refused(volume: float) -> None:
    # Even for no order at all, so that a gap in the data shows at once.
    for order in (1e6, 0.0):
        with pytest.raises(ValueError, match="daily_volume_usd must be above zero"):
            impact_cost(order, daily_volume_usd=volume, daily_volatility=0.04, y=1)


@pytest.mark.parametrize("bad", [-1e-9, math.nan, math.inf])
@pytest.mark.parametrize("name", ["order_usd", "daily_volatility", "y"])
def test_other_impossible_numbers_are_refused(name: str, bad: float) -> None:
    with pytest.raises(ValueError, match=f"{name} must be zero or more"):
        impact_cost(**{**FINE, name: bad})


# Volume and volatility from before the order

DAY = 24 * 3600 * 1_000_000
START = day_start(dt.date(2024, 1, 1))
END = START + 60 * DAY
BARS = synth_bars(["A", "B"], dt.date(2024, 1, 1), 60, seed=3)


def played(bars: pl.DataFrame, until: int) -> BarHandler:
    """A handler that has handed out every bar up to a time."""
    handler = BarHandler(bars)
    while (ts := handler.peek_ts()) is not None and ts <= until:
        handler.next_event()
    return handler


def look(bars: pl.DataFrame, asof: int, days: int = 20, until: int = END) -> PastMarket:
    """What was known at ``asof``, asked when the bars up to ``until`` are out."""
    prices = played(bars, until)
    volumes = DollarVolume(from_bars(bars), prices)
    return past_market("A", asof, days, prices=prices, volumes=volumes)


def test_volatility_is_that_of_one_day_over_the_days_asked_for() -> None:
    asof = START + 30 * DAY
    own = BARS.filter(pl.col("symbol") == "A")
    closes, units = own["close"].to_list()[:30], own["volume"].to_list()[:30]
    returns = [closes[i] / closes[i - 1] - 1 for i in range(10, 30)]
    found = look(BARS, asof)
    assert found.daily_volatility == pytest.approx(stdev(returns), rel=1e-12)
    traded = [closes[i] * units[i] for i in range(10, 30)]
    assert found.daily_volume_usd == pytest.approx(sum(traded) / 20, rel=1e-12)
    share = impact_cost(1e6, **found._asdict(), y=1)
    assert 0 < share < found.daily_volatility


@given(sent_on=st.integers(21, 59), factor=st.floats(0.01, 100), hour=st.integers(0, 23))
def test_nothing_after_the_order_changes_what_it_costs(
    sent_on: int, factor: float, hour: int
) -> None:
    asof = START + sent_on * DAY + hour * DAY // 24
    later = pl.col("ts_close") > asof
    changed = BARS.with_columns(
        pl.when(later).then(pl.col(name) * factor).otherwise(pl.col(name)).alias(name)
        for name in ("open", "high", "low", "close", "volume")
    )
    assert look(BARS, asof) == look(changed, asof)


def test_asking_during_the_run_and_after_it_gives_the_same() -> None:
    asof = START + 30 * DAY
    assert look(BARS, asof, until=asof) == look(BARS, asof, until=END)


def test_the_bar_that_closed_when_the_order_was_sent_counts() -> None:
    asof = START + 30 * DAY
    assert look(BARS, asof) != look(BARS, asof - 1)


def test_a_time_that_has_not_come_yet_is_refused() -> None:
    with pytest.raises(LookaheadError):
        look(BARS, START + 30 * DAY + 1, until=START + 30 * DAY)


def test_too_few_days_are_an_error_and_not_a_guess() -> None:
    assert look(BARS, START + 21 * DAY).daily_volatility > 0
    with pytest.raises(ValueError, match="20 daily returns need 21 bars, and 20 had closed"):
        look(BARS, START + 20 * DAY)
    with pytest.raises(ValueError, match="at least 2 days"):
        look(BARS, START + 30 * DAY, days=1)


def test_volumes_that_are_zero_or_not_known_never_become_a_cost() -> None:
    asof = START + 30 * DAY
    nothing = look(BARS.with_columns(volume=pl.lit(0.0)), asof)
    with pytest.raises(ValueError, match="daily_volume_usd must be above zero, got 0"):
        impact_cost(1e6, **nothing._asdict(), y=1)
    with pytest.raises(VolumeError, match="isn't known for 20 of the 20 days"):
        look(BARS.with_columns(volume=pl.lit(math.nan)), asof)


def test_bars_shorter_than_a_day_are_refused() -> None:
    first = pl.col("ts_open").min()
    hourly = BARS.with_columns(
        ts_open=first + (pl.col("ts_open") - first) // 24,
        ts_close=first + (pl.col("ts_close") - first) // 24,
    )
    volumes = DollarVolume(from_bars(BARS), played(BARS, END))
    with pytest.raises(ValueError, match="needs daily bars"):
        past_market("A", START + 2 * DAY, 20, prices=played(hourly, END), volumes=volumes)
