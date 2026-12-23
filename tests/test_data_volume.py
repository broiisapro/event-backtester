"""Dollar volume by day: what it may be asked about, and its download. All numbers are made up."""

import datetime as dt
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from evbt.cli import build_app
from evbt.data import checks, commands, fetch_coinmetrics, store, volume
from evbt.data.fetch_coinbase import FetchError
from evbt.data.handler import BarHandler
from evbt.protocols import LookaheadError
from evbt.synth import synth_bars

DAY = 86_400_000_000
HOUR = DAY // 24
METRIC = "volume_reported_spot_usd_1d"
REAL_CLIENT = fetch_coinmetrics.client


def micros(day: dt.date) -> int:
    return (day - dt.date(1970, 1, 1)).days * DAY


def march(day: int) -> dt.date:
    return dt.date(2021, 3, day)


@dataclass
class Clock:
    now: int | None


def table(volumes: dict[int, float], symbol: str = "BTC-USD") -> pl.DataFrame:
    """A volume for each named day of March 2021."""
    rows = [
        (symbol, micros(march(day)), micros(march(day)) + DAY, amount)
        for day, amount in sorted(volumes.items())
    ]
    return pl.DataFrame(rows, schema=volume.SCHEMA, orient="row")


def known(volumes: dict[int, float], now: int = micros(march(31))) -> volume.DollarVolume:
    return volume.DollarVolume(table(volumes), Clock(now))


TEN_DAYS = {day: float(day) for day in range(1, 11)}


def test_a_day_counts_from_the_moment_it_has_ended() -> None:
    volumes = known(TEN_DAYS)

    assert volumes.average("BTC-USD", 3, micros(march(6))) == 4.0  # the 3rd, 4th and 5th
    assert volumes.average("BTC-USD", 3, micros(march(6)) - 1) == 3.0  # the 5th isn't over
    assert volumes.average("BTC-USD", 3, micros(march(6)) + 23 * HOUR) == 4.0


@given(
    days=st.integers(min_value=1, max_value=9),
    asof=st.integers(min_value=micros(march(10)), max_value=micros(march(11))),
    other=st.floats(min_value=0, max_value=1e12),
)
def test_days_that_have_not_ended_change_nothing(days: int, asof: int, other: float) -> None:
    ended = (asof - micros(march(1))) // DAY
    later = dict.fromkeys(range(ended + 1, 11), other)

    assert known(TEN_DAYS | later).average("BTC-USD", days, asof) == known(TEN_DAYS).average(
        "BTC-USD", days, asof
    )


def test_it_cannot_be_asked_about_more_than_has_been_handed_out() -> None:
    bars = synth_bars(["SYN-A"], march(1), 10, seed=1)
    handler = BarHandler(bars)
    volumes = volume.DollarVolume(volume.from_bars(bars), handler)

    with pytest.raises(LookaheadError):
        volumes.average("SYN-A", 1, micros(march(2)))
    handler.next_event()
    assert volumes.average("SYN-A", 1, micros(march(2))) > 0
    with pytest.raises(LookaheadError):
        volumes.average("SYN-A", 1, micros(march(2)) + 1)
    handler.next_event()
    volumes.average("SYN-A", 2, micros(march(3)))


def test_nothing_traded_is_zero_and_not_an_error() -> None:
    assert known({1: 0.0, 2: 0.0}).average("BTC-USD", 2, micros(march(3))) == 0.0
    assert known({1: 0.0, 2: 4.0}).average("BTC-USD", 2, micros(march(3))) == 2.0


@pytest.mark.parametrize(
    "volumes",
    [{1: 1.0, 2: 1.0, 4: 1.0, 5: 1.0}, {1: 1.0, 2: 1.0, 3: math.nan, 4: 1.0, 5: 1.0}],
    ids=["no row", "a row without a figure"],
)
def test_a_day_without_a_figure_is_not_known(volumes: dict[int, float]) -> None:
    with pytest.raises(volume.VolumeError, match=r"BTC-USD.*isn't known for 1 .*2021-03-03"):
        known(volumes).average("BTC-USD", 4, micros(march(6)))


def test_data_that_ends_early_is_not_known() -> None:
    with pytest.raises(volume.VolumeError, match=r"isn't known for 2 .*2021-03-11"):
        known(TEN_DAYS).average("BTC-USD", 5, micros(march(13)))


def test_too_few_days_say_how_many_there_are() -> None:
    volumes = known(TEN_DAYS)

    with pytest.raises(volume.VolumeError, match=r"only 3 of the 5 days .*start on 2021-03-01"):
        volumes.average("BTC-USD", 5, micros(march(4)))
    with pytest.raises(volume.VolumeError, match="only 0 of the 1 day"):
        volumes.average("BTC-USD", 1, micros(march(1)) - DAY)


def test_an_asset_without_volumes_is_not_known() -> None:
    with pytest.raises(volume.VolumeError, match=r"no dollar volume .*ETH-USD"):
        known(TEN_DAYS).average("ETH-USD", 1, micros(march(3)))


def test_at_least_one_day_must_be_asked_for() -> None:
    with pytest.raises(ValueError, match="days"):
        known(TEN_DAYS).average("BTC-USD", 0, micros(march(3)))


def test_bars_give_their_volume_at_the_closing_price() -> None:
    bars = synth_bars(["SYN-A", "SYN-B"], march(1), 3, seed=1)

    made = volume.from_bars(bars)

    assert made.schema == volume.SCHEMA
    first = bars.row(0, named=True)
    assert made.row(0, named=True)["volume_usd"] == first["volume"] * first["close"]


def test_bars_without_a_volume_stay_unknown_and_hourly_bars_are_refused() -> None:
    bars = synth_bars(["SYN-A"], march(1), 3, seed=1)
    blank = volume.from_bars(bars.with_columns(volume=pl.lit(math.nan)))

    with pytest.raises(volume.VolumeError, match="isn't known"):
        volume.DollarVolume(blank, Clock(micros(march(4)))).average("SYN-A", 1, micros(march(4)))
    with pytest.raises(volume.VolumeError, match="daily"):
        volume.from_bars(bars.with_columns(ts_close=pl.col("ts_open") + HOUR))


@pytest.mark.parametrize(
    "broken",
    [
        table({1: -1.0}),
        table({1: math.inf}),
        pl.concat([table({2: 1.0}), table({1: 1.0})]),
        pl.concat([table({1: 1.0}), table({1: 2.0})]),
        table({1: 1.0}).with_columns(ts_close=pl.col("ts_close") - 1),
        table({1: 1.0}).rename({"volume_usd": "volume"}),
    ],
    ids=["negative", "infinite", "unsorted", "twice", "not a day", "columns"],
)
def test_a_table_that_cannot_be_right_is_refused(tmp_path: Path, broken: pl.DataFrame) -> None:
    with pytest.raises(store.StoreError):
        volume.write(tmp_path, broken, source="coinmetrics", symbol="BTC-USD")
    with pytest.raises(store.StoreError):
        volume.DollarVolume(broken, Clock(0))
    assert list(tmp_path.iterdir()) == []


def test_what_is_written_is_read_back_and_a_changed_file_is_not(tmp_path: Path) -> None:
    volume.write(tmp_path, table(TEN_DAYS), source="coinmetrics", symbol="BTC-USD")

    volumes = volume.DollarVolume.from_store(
        tmp_path, Clock(micros(march(11))), source="coinmetrics", symbols=["BTC-USD"]
    )

    assert volumes.average("BTC-USD", 10, micros(march(11))) == 5.5
    path = tmp_path / "volume/coinmetrics/BTC-USD.parquet"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(store.StoreError, match="checksum"):
        volume.read(tmp_path, source="coinmetrics", symbol="BTC-USD")
    with pytest.raises(store.StoreError, match="fetch coinmetrics-volume"):
        volume.read(tmp_path, source="coinmetrics", symbol="ETH-USD")


def test_the_hash_is_of_the_volumes_and_leaves_the_prices_alone(tmp_path: Path) -> None:
    bars = synth_bars(["SYN-A"], march(1), 3, seed=1)
    store.write_bars(tmp_path, bars, source="synth", granularity="1d", symbol="SYN-A")
    prices = store.data_hash(tmp_path)
    wanted: dict[str, Any] = {"source": "coinmetrics", "symbols": ["BTC-USD"]}

    volume.write(tmp_path, table(TEN_DAYS), source="coinmetrics", symbol="BTC-USD")
    first = volume.data_hash(tmp_path, **wanted)
    volume.write(tmp_path, table(TEN_DAYS), source="coinmetrics", symbol="BTC-USD", downloaded_at=9)
    volume.write(tmp_path, table(TEN_DAYS, "ETH-USD"), source="coinmetrics", symbol="ETH-USD")

    assert volume.data_hash(tmp_path, **wanted) == first
    assert store.data_hash(tmp_path) == prices
    assert [report.name for report in checks.check_folder(tmp_path)] == [
        "bars/synth/1d/SYN-A.parquet"
    ]
    volume.write(tmp_path, table({1: 9.0}), source="coinmetrics", symbol="BTC-USD")
    assert volume.data_hash(tmp_path, **wanted) != first


class Server:
    """A made-up figure for each day of March 2021 up to and including ``newest``."""

    def __init__(self, newest: int = 31) -> None:
        self.newest = march(newest)
        self.absent: set[dt.date] = set()
        self.answer: httpx.Response | None = None
        self.requests: list[dict[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v4/timeseries/asset-metrics"
        params = dict(request.url.params)
        self.requests.append(params)
        if self.answer is not None:
            return self.answer
        first = max(dt.date.fromisoformat(params["start_time"]), march(1))
        last = min(dt.date.fromisoformat(params["end_time"]), self.newest)
        days = (first + dt.timedelta(n) for n in range((last - first).days + 1))
        rows = [
            {
                "asset": params["assets"],
                "time": f"{day.isoformat()}T00:00:00.000000000Z",
                params["metrics"]: f"{1000 * day.day}.25",
            }
            for day in days
            if day not in self.absent
        ]
        return httpx.Response(200, json={"data": rows})


def fetch(
    root: Path, server: Server, *, now: int = micros(march(12)), end: dt.date | None = None
) -> Any:
    with fetch_coinmetrics.client(httpx.MockTransport(server)) as http:
        return fetch_coinmetrics.download_volume(
            http,
            root,
            "BTC-USD",
            start=micros(march(1)),
            now=now,
            end=None if end is None else micros(end),
            sleep=lambda _: None,
        )


def test_the_download_takes_reported_volume_of_days_a_day_old(tmp_path: Path) -> None:
    server = Server()

    result = fetch(tmp_path, server, now=micros(march(12)) - 1)

    assert server.requests[0]["metrics"] == METRIC
    # The 11th isn't over, and the 10th ended less than a day ago.
    assert result.new == 9
    held = volume.read(tmp_path, source="coinmetrics", symbol="BTC-USD")
    assert held.equals(table({day: 1000 * day + 0.25 for day in range(1, 10)}))
    assert fetch(tmp_path, server, now=micros(march(12))).new == 1


def test_the_download_stops_at_the_end_asked_for_and_leaves_gaps(tmp_path: Path) -> None:
    server = Server()
    server.absent = {march(3)}

    result = fetch(tmp_path, server, end=march(6))

    assert result.bars["ts_open"].to_list() == [micros(march(day)) for day in (1, 2, 4, 5)]


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(404),
        httpx.Response(200, json={"data": [{"asset": "eth"}]}),
        httpx.Response(200, json={"data": []}),
    ],
    ids=["refused", "not what was asked", "nothing"],
)
def test_a_download_that_fails_writes_nothing(tmp_path: Path, answer: httpx.Response) -> None:
    server = Server()
    server.answer = answer

    with pytest.raises(FetchError, match="BTC-USD"):
        fetch(tmp_path, server)

    assert list(tmp_path.iterdir()) == []


def test_fewer_days_than_are_stored_keep_the_old_file(tmp_path: Path) -> None:
    server = Server()
    fetch(tmp_path, server)
    server.absent = {march(3)}

    with pytest.raises(FetchError, match="fewer"):
        fetch(tmp_path, server)

    assert volume.read(tmp_path, source="coinmetrics", symbol="BTC-USD").height == 10


def test_the_command_fetches_volumes_and_lists_missing_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = Server()
    server.absent = {march(3)}
    monkeypatch.setattr(
        fetch_coinmetrics, "client", lambda: REAL_CLIENT(httpx.MockTransport(server))
    )
    monkeypatch.setattr(fetch_coinmetrics, "PAUSE", 0)
    monkeypatch.setattr(commands, "_now", lambda: micros(march(20)))

    result = CliRunner().invoke(
        build_app(),
        [
            "data", "fetch", "coinmetrics-volume", "--products", "BTC-USD",
            "--start", "2021-03-01", "--end", "2021-03-06", "--out", str(tmp_path),
        ],
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    assert "BTC-USD: dollar volume for 4 days, 2021-03-01 to 2021-03-05, 4 new" in result.output
    assert "missing 2021-03-03" in result.output
    assert not (tmp_path / "manifest.json").exists()
