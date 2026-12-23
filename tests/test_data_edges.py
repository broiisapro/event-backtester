"""The awkward cases: odd calendars and short or uneven files. Every price is made up."""

import datetime as dt
import time
from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pytest

from evbt import schemas
from evbt.data import checks, commands, store
from evbt.data.handler import BarHandler

HOUR = 3_600_000_000
DAY = 24 * HOUR


def micros(*moment: int) -> int:
    return int(dt.datetime(*moment, tzinfo=dt.UTC).timestamp()) * 1_000_000  # type: ignore[misc,arg-type]


def bars(symbol: str, opens: list[int], step: int = DAY) -> pl.DataFrame:
    return pl.DataFrame(
        [(symbol, at, at + step, 100.0, 101.0, 99.0, 100.0, 1.0) for at in opens],
        schema=schemas.BARS,
        orient="row",
    )


def days(symbol: str, first: dt.date, count: int) -> pl.DataFrame:
    start = micros(first.year, first.month, first.day)
    return bars(symbol, [start + n * DAY for n in range(count)])


def save(root: Path, frame: pl.DataFrame, *, source: str = "coinbase", of: str = "1d") -> None:
    store.write_bars(root, frame, source=source, granularity=of, symbol=frame["symbol"][0])


def events(handler: BarHandler) -> Iterator[tuple[int, str]]:
    while event := handler.next_event():
        yield event.ts, event.bar.symbol


def notes(root: Path) -> dict[str, list[str]]:
    return {Path(report.name).stem: report.notes for report in checks.check_folder(root)}


@pytest.fixture
def clock_change_zone(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A computer in a place that moves its clocks."""
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.usefixtures("clock_change_zone")
@pytest.mark.parametrize("day", [dt.date(2021, 3, 14), dt.date(2021, 11, 7)])
def test_a_day_the_clocks_change_has_24_hours(day: dt.date) -> None:
    after = day + dt.timedelta(1)

    assert commands._midnight(after) - commands._midnight(day) == DAY
    assert commands._midnight(day) == micros(day.year, day.month, day.day)
    assert store.format_time(commands._midnight(day)) == f"{day} 00:00"


@pytest.mark.usefixtures("clock_change_zone")
def test_hourly_bars_across_a_clock_change_have_no_gap(tmp_path: Path) -> None:
    start = micros(2021, 11, 6, 22)
    save(tmp_path, bars("BTC-USD", [start + n * HOUR for n in range(12)], HOUR), of="1h")

    [report] = checks.check_folder(tmp_path)

    assert report.span == "12 bars, 2021-11-06 22:00 to 2021-11-07 09:00"
    assert not report.broken
    assert not report.notes


def test_a_missing_hour_is_named(tmp_path: Path) -> None:
    start = micros(2021, 1, 4)
    save(tmp_path, bars("BTC-USD", [start, start + HOUR, start + 3 * HOUR], HOUR), of="1h")

    assert notes(tmp_path) == {"BTC-USD": ["missing 2021-01-04 02:00 (1 bar)"]}


def test_hourly_bars_appear_hour_by_hour() -> None:
    start = micros(2021, 1, 4)
    handler = BarHandler(bars("BTC-USD", [start, start + HOUR], HOUR))

    first = handler.next_event()

    assert first is not None
    assert first.ts == start + HOUR
    assert handler.history("BTC-USD", ["ts_open"], 9, first.ts).height == 1


@pytest.mark.parametrize("year", [2016, 2020, 2024])
def test_a_leap_day_is_a_day_like_any_other(tmp_path: Path, year: int) -> None:
    save(tmp_path, days("BTC-USD", dt.date(year, 2, 28), 3))
    save(tmp_path, days("ETH-USD", dt.date(year, 2, 28), 3).filter(pl.arange(0, 3) != 1))

    assert notes(tmp_path) == {
        "BTC-USD": [],
        "ETH-USD": [f"missing {year}-02-29 (1 bar)"],
    }


def test_an_asset_with_a_single_bar(tmp_path: Path) -> None:
    save(tmp_path, days("BTC-USD", dt.date(2021, 1, 4), 1))

    handler = BarHandler.from_store(
        tmp_path, source="coinbase", granularity="1d", symbols=["BTC-USD"]
    )
    [(ts, _)] = events(handler)

    assert handler.history("BTC-USD", ["close"], 20, ts).height == 1
    assert handler.universe(ts) == ("BTC-USD",)
    [report] = checks.check_folder(tmp_path)
    assert report.span == "1 bar, 2021-01-04 to 2021-01-04"
    assert not report.broken
    assert not report.notes


def test_an_asset_that_stops_early_keeps_its_history() -> None:
    short, long = days("AAA", dt.date(2021, 1, 4), 2), days("BBB", dt.date(2021, 1, 4), 4)
    handler = BarHandler(pl.concat([short, long]))

    order = [symbol for _, symbol in events(handler)]
    now = handler.now

    assert order == ["AAA", "BBB", "AAA", "BBB", "BBB", "BBB"]
    assert now is not None
    assert handler.universe(now) == ("AAA", "BBB")
    # The old bars keep their own times, so a reader can tell how old they are.
    assert handler.history("AAA", ["ts_close"], 9, now)["ts_close"].to_list() == [
        micros(2021, 1, 5),
        micros(2021, 1, 6),
    ]


def test_check_says_when_a_file_stops_before_the_others(tmp_path: Path) -> None:
    save(tmp_path, days("BTC-USD", dt.date(2021, 1, 4), 5))
    save(tmp_path, days("ETH-USD", dt.date(2021, 1, 4), 3))

    assert notes(tmp_path) == {
        "BTC-USD": [],
        "ETH-USD": ["ends on 2021-01-06, while other coinbase 1d files go on to 2021-01-08"],
    }


def test_files_of_another_source_or_length_are_not_compared(tmp_path: Path) -> None:
    save(tmp_path, days("BTC-USD", dt.date(2021, 1, 4), 7))
    save(tmp_path, days("XLK", dt.date(2021, 1, 4), 5), source="tiingo")
    save(tmp_path, bars("ETH-USD", [micros(2021, 1, 4)], HOUR), of="1h")

    assert notes(tmp_path) == {"BTC-USD": [], "ETH-USD": [], "XLK": []}


def test_a_fund_is_quiet_on_the_weekend_while_a_coin_trades() -> None:
    friday = dt.date(2021, 1, 8)
    coin = days("BTC-USD", friday, 4)
    fund = days("XLK", friday, 4).filter(pl.arange(0, 4).is_in([0, 3]))
    handler = BarHandler(pl.concat([coin, fund]))

    seen: dict[int, list[str]] = {}
    for ts, symbol in events(handler):
        seen.setdefault(ts, []).append(symbol)
        if ts == micros(2021, 1, 11):  # Sunday's bar has just closed
            latest = handler.history("XLK", ["ts_close"], 1, ts)["ts_close"][0]
            assert latest == micros(2021, 1, 9)
            assert "XLK" in handler.universe(ts)

    assert list(seen.values()) == [["BTC-USD", "XLK"], ["BTC-USD"], ["BTC-USD"], ["BTC-USD", "XLK"]]


def test_a_weekend_is_not_a_gap_for_a_fund(tmp_path: Path) -> None:
    fund = days("XLK", dt.date(2021, 1, 8), 4).filter(pl.arange(0, 4).is_in([0, 3]))
    save(tmp_path, fund, source="tiingo")

    assert notes(tmp_path) == {"XLK": []}
