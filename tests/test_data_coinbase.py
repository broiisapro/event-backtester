"""The Coinbase download, against a made-up server that answers the way the real one does."""

import datetime as dt
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from polars.testing import assert_frame_equal
from typer.testing import CliRunner

from evbt.cli import build_app
from evbt.data import commands, fetch_coinbase, store

DAY = 86_400
MICRO = 1_000_000
FIRST = int(dt.datetime(2020, 1, 1, tzinfo=dt.UTC).timestamp())


def candle(time: int) -> list[float]:
    """A made-up row in Coinbase's order: time, low, high, open, close, volume."""
    day = (time - FIRST) // DAY
    return [time, 90.0 + day, 120.0 + day, 100.0 + day, 110.0 + day, 5.0]


class Server:
    """Candles from ``listed`` on, newest first, both ends of a range included."""

    def __init__(self, *, listed: int = FIRST, now: int, step: int = DAY) -> None:
        self.listed = listed
        self.now = now
        self.step = step
        self.missing: set[int] = set()
        self.failures: list[int] = []
        self.requests: list[tuple[str, int, int]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.failures:
            return httpx.Response(self.failures.pop(0), json={"message": "not now"})
        product = request.url.path.split("/")[2]
        params = request.url.params
        assert params["granularity"] == str(self.step)
        start, end = (
            int(dt.datetime.fromisoformat(params[k]).timestamp()) for k in ("start", "end")
        )
        self.requests.append((product, start, end))
        if (end - start) // self.step + 1 > 300:
            return httpx.Response(400, json={"message": "exceeds 300"})
        times = range(end, start - 1, -self.step)
        # The period still running is listed too.
        return httpx.Response(
            200,
            json=[
                candle(t) for t in times if self.listed <= t <= self.now and t not in self.missing
            ],
        )

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self), base_url=fetch_coinbase.URL)


def download(
    server: Server, root: Path, *, start: int = FIRST, granularity: str = "1d", **more: Any
) -> fetch_coinbase.Download:
    more.setdefault("sleep", lambda _: None)
    with server.client() as client:
        return fetch_coinbase.download(
            client,
            root,
            "BTC-USD",
            granularity=granularity,
            start=start * MICRO,
            now=server.now * MICRO,
            **more,
        )


def stored(root: Path) -> list[int]:
    bars = store.read_bars(root, source="coinbase", granularity="1d", symbol="BTC-USD")
    return [t // MICRO for t in bars["ts_open"]]


def days(first: int, count: int) -> list[int]:
    return [FIRST + DAY * day for day in range(first, first + count)]


def test_each_column_is_read_from_its_own_place(tmp_path: Path) -> None:
    result = download(Server(now=FIRST + DAY), tmp_path)

    # Coinbase sends low, high, open, close: here 90, 120, 100, 110.
    assert result.bars.row(0, named=True) == {
        "symbol": "BTC-USD",
        "ts_open": FIRST * MICRO,
        "ts_close": (FIRST + DAY) * MICRO,
        "open": 100.0,
        "high": 120.0,
        "low": 90.0,
        "close": 110.0,
        "volume": 5.0,
    }


def test_a_long_range_is_asked_for_in_pieces_of_300(tmp_path: Path) -> None:
    server = Server(now=FIRST + 700 * DAY)
    pauses: list[float] = []

    result = download(server, tmp_path, sleep=pauses.append)

    assert [(end - start) // DAY + 1 for _, start, end in server.requests] == [300, 300, 100]
    assert stored(tmp_path) == days(0, 700)
    assert (result.new, result.bars.height) == (700, 700)
    assert pauses == [fetch_coinbase.PAUSE] * 3


@pytest.mark.parametrize("into_the_day", [0, 1, DAY - 1])
def test_the_period_still_running_is_left_out(tmp_path: Path, into_the_day: int) -> None:
    download(Server(now=FIRST + 3 * DAY + into_the_day), tmp_path)

    assert stored(tmp_path) == days(0, 3)


def test_periods_without_a_candle_stay_missing(tmp_path: Path) -> None:
    server = Server(now=FIRST + 6 * DAY)
    server.missing = set(days(2, 2))

    result = download(server, tmp_path)

    assert stored(tmp_path) == days(0, 2) + days(4, 2)
    assert store.find_gaps(result.bars, DAY * MICRO) == [
        (days(2, 1)[0] * MICRO, days(3, 1)[0] * MICRO)
    ]


def test_running_again_asks_only_for_what_is_new(tmp_path: Path) -> None:
    download(Server(now=FIRST + 3 * DAY), tmp_path)

    later = Server(now=FIRST + 5 * DAY)
    result = download(later, tmp_path)

    assert later.requests == [("BTC-USD", days(3, 1)[0], days(4, 1)[0])]
    assert stored(tmp_path) == days(0, 5)
    assert result.new == 2


def test_running_again_at_once_asks_nothing_and_changes_nothing(tmp_path: Path) -> None:
    download(Server(now=FIRST + 3 * DAY), tmp_path)
    manifest = (tmp_path / store.MANIFEST).read_bytes()

    again = Server(now=FIRST + 3 * DAY + 60)
    assert download(again, tmp_path).new == 0

    assert again.requests == []
    assert (tmp_path / store.MANIFEST).read_bytes() == manifest


def test_time_before_an_asset_was_listed_is_asked_about_once(tmp_path: Path) -> None:
    listed = days(400, 1)[0]
    download(Server(listed=listed, now=FIRST + 403 * DAY), tmp_path)

    again = Server(listed=listed, now=FIRST + 403 * DAY)
    download(again, tmp_path)

    assert again.requests == []
    assert stored(tmp_path) == days(400, 3)


def test_an_earlier_start_fetches_only_the_earlier_part(tmp_path: Path) -> None:
    download(Server(now=FIRST + 5 * DAY), tmp_path, start=days(3, 1)[0])

    again = Server(now=FIRST + 5 * DAY)
    download(again, tmp_path, start=FIRST)

    assert again.requests == [("BTC-USD", days(0, 1)[0], days(2, 1)[0])]
    assert stored(tmp_path) == days(0, 5)


def test_a_later_start_leaves_no_hole(tmp_path: Path) -> None:
    download(Server(now=FIRST + 2 * DAY), tmp_path)

    download(Server(now=FIRST + 9 * DAY), tmp_path, start=days(6, 1)[0])

    assert stored(tmp_path) == days(0, 9)


def test_fetching_in_two_goes_gives_the_same_data_as_in_one(tmp_path: Path) -> None:
    download(Server(now=FIRST + 320 * DAY), tmp_path / "two")
    download(Server(now=FIRST + 650 * DAY), tmp_path / "two")
    download(Server(now=FIRST + 650 * DAY), tmp_path / "one")

    assert store.data_hash(tmp_path / "two") == store.data_hash(tmp_path / "one")


def test_a_deleted_file_is_downloaded_again(tmp_path: Path) -> None:
    server = Server(now=FIRST + 3 * DAY)
    first = download(server, tmp_path).bars
    (tmp_path / "bars" / "coinbase" / "1d" / "BTC-USD.parquet").unlink()

    assert_frame_equal(download(server, tmp_path).bars, first)


def test_a_changed_file_is_not_added_to(tmp_path: Path) -> None:
    download(Server(now=FIRST + 3 * DAY), tmp_path)
    (tmp_path / "bars" / "coinbase" / "1d" / "BTC-USD.parquet").write_bytes(b"edited")

    with pytest.raises(store.StoreError, match="checksum"):
        download(Server(now=FIRST + 5 * DAY), tmp_path)


def test_hourly_candles(tmp_path: Path) -> None:
    result = download(Server(now=FIRST + 5 * 3600, step=3600), tmp_path, granularity="1h")

    assert result.bars["ts_close"].to_list() == [(FIRST + h * 3600) * MICRO for h in range(1, 6)]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_busy_or_failing_server_is_tried_again(tmp_path: Path, status: int) -> None:
    server = Server(now=FIRST + 3 * DAY)
    server.failures = [status, status]
    waits: list[float] = []

    download(server, tmp_path, sleep=waits.append)

    assert stored(tmp_path) == days(0, 3)
    assert waits == [fetch_coinbase.PAUSE, 1.0, 2.0]


def test_it_gives_up_after_a_few_tries(tmp_path: Path) -> None:
    server = Server(now=FIRST + 3 * DAY)
    server.failures = [503] * 100

    with pytest.raises(fetch_coinbase.FetchError, match="503"):
        download(server, tmp_path)

    assert len(server.failures) == 100 - fetch_coinbase.ATTEMPTS
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("status", [400, 401, 404])
def test_any_other_refusal_is_not_tried_again(tmp_path: Path, status: int) -> None:
    server = Server(now=FIRST + 3 * DAY)
    server.failures = [status] * 2

    with pytest.raises(fetch_coinbase.FetchError, match=str(status)):
        download(server, tmp_path)

    assert server.failures == [status]


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(200, text="<html>"),
        httpx.Response(200, json={"message": "odd"}),
        httpx.Response(200, json=[[FIRST, 1.0, 2.0]]),
        httpx.Response(200, json=[[FIRST, None, 2.0, 1.0, 1.0, 1.0]]),
        httpx.Response(200, json=[[FIRST + 1, 1.0, 2.0, 1.0, 1.0, 1.0]]),
    ],
)
def test_an_answer_that_is_not_candles_is_refused(tmp_path: Path, answer: httpx.Response) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _: answer), base_url="http://x")

    with client, pytest.raises(fetch_coinbase.FetchError, match="BTC-USD"):
        fetch_coinbase.download(
            client,
            tmp_path,
            "BTC-USD",
            granularity="1d",
            start=FIRST * MICRO,
            now=(FIRST + 3 * DAY) * MICRO,
            sleep=lambda _: None,
        )

    assert not list(tmp_path.iterdir())


def test_nothing_to_fetch_at_all_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(fetch_coinbase.FetchError, match="no finished candles"):
        download(Server(listed=FIRST + 100 * DAY, now=FIRST + 3 * DAY), tmp_path)


def run(monkeypatch: pytest.MonkeyPatch, server: Server, *arguments: str) -> tuple[int, str]:
    monkeypatch.setattr(fetch_coinbase, "client", server.client)
    monkeypatch.setattr(fetch_coinbase.time, "sleep", lambda _: None)
    monkeypatch.setattr(commands, "_now", lambda: server.now * MICRO)
    result = CliRunner().invoke(build_app(), ["data", "fetch", "coinbase", *arguments])
    return result.exit_code, result.output


def test_the_command_fetches_every_product_and_says_what_it_got(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = Server(now=FIRST + 6 * DAY)
    server.missing = set(days(2, 1))

    code, output = run(
        monkeypatch,
        server,
        *("--products", "BTC-USD,ETH-USD", "--granularity", "1d"),
        *("--start", "2020-01-01", "--out", str(tmp_path)),
    )

    assert code == 0, output
    assert "BTC-USD: 5 bars, 2020-01-01 to 2020-01-06, 5 new" in output
    assert "ETH-USD: 5 bars" in output
    assert "missing 2020-01-03 (1 bar)" in output
    assert list(store.read_manifest(tmp_path)) == [
        "bars/coinbase/1d/BTC-USD.parquet",
        "bars/coinbase/1d/ETH-USD.parquet",
    ]


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--granularity", "2d"),
        ("--start", "yesterday"),
        ("--products", "../x"),
        ("--products", ","),
    ],
)
def test_wrong_usage_exits_2_before_asking_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: str, value: str
) -> None:
    server = Server(now=FIRST + 3 * DAY)
    arguments = {"--products": "BTC-USD", "--start": "2020-01-01", "--out": str(tmp_path)}
    arguments[option] = value

    code, _ = run(monkeypatch, server, *(a for pair in arguments.items() for a in pair))

    assert code == 2
    assert server.requests == []


def test_a_refused_download_exits_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = Server(now=FIRST + 3 * DAY)
    server.failures = [404]

    code, output = run(
        monkeypatch,
        server,
        *("--products", "NOPE-USD", "--start", "2020-01-01", "--out", str(tmp_path)),
    )

    assert code == 1
    assert "NOPE-USD" in output
    assert "404" in output


def test_a_write_stopped_before_the_manifest_says_which_file_to_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    download(Server(now=FIRST + 3 * DAY), tmp_path)
    path = tmp_path / "bars" / "coinbase" / "1d" / "BTC-USD.parquet"
    before = path.read_bytes()
    replace = os.replace

    def stop_at_the_manifest(source: Path, target: Path) -> None:
        if target.name == store.MANIFEST:
            raise KeyboardInterrupt
        replace(source, target)

    monkeypatch.setattr("os.replace", stop_at_the_manifest)
    with pytest.raises(KeyboardInterrupt):
        download(Server(now=FIRST + 5 * DAY), tmp_path)
    monkeypatch.undo()
    assert path.read_bytes() != before  # the new file is in place, the manifest is old

    with pytest.raises(store.StoreError, match="Delete it") as caught:
        download(Server(now=FIRST + 5 * DAY), tmp_path)
    assert str(path) in str(caught.value)

    path.unlink()
    download(Server(now=FIRST + 5 * DAY), tmp_path)
    assert stored(tmp_path) == days(0, 5)


def test_up_to_a_fixed_day_the_data_is_the_same_whenever_it_is_fetched(tmp_path: Path) -> None:
    end = days(5, 1)[0] * MICRO
    download(Server(now=FIRST + 5 * DAY + 60), tmp_path / "soon", end=end)
    download(Server(now=FIRST + 40 * DAY), tmp_path / "late", end=end)

    assert stored(tmp_path / "late") == days(0, 5)  # the end day itself is left out
    assert store.data_hash(tmp_path / "soon") == store.data_hash(tmp_path / "late")


def test_fetching_again_with_the_same_end_asks_nothing(tmp_path: Path) -> None:
    end = days(5, 1)[0] * MICRO
    download(Server(now=FIRST + 8 * DAY), tmp_path, end=end)

    again = Server(now=FIRST + 40 * DAY)
    assert download(again, tmp_path, end=end).new == 0

    assert again.requests == []


def test_an_end_in_the_future_still_leaves_out_the_running_period(tmp_path: Path) -> None:
    download(Server(now=FIRST + 3 * DAY + 60), tmp_path, end=days(30, 1)[0] * MICRO)

    assert stored(tmp_path) == days(0, 3)


def test_the_command_takes_an_end_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arguments = ("--products", "BTC-USD", "--start", "2020-01-01", "--out", str(tmp_path))

    code, output = run(monkeypatch, Server(now=FIRST + 9 * DAY), *arguments, "--end", "2020-01-04")

    assert code == 0, output
    assert "BTC-USD: 3 bars, 2020-01-01 to 2020-01-03" in output


@pytest.mark.parametrize("end", ["2020-01-01", "2019-12-31", "later"])
def test_an_end_that_is_not_after_the_start_is_wrong_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, end: str
) -> None:
    server = Server(now=FIRST + 9 * DAY)
    arguments = ("--products", "BTC-USD", "--start", "2020-01-01", "--out", str(tmp_path))

    code, _ = run(monkeypatch, server, *arguments, "--end", end)

    assert code == 2
    assert server.requests == []
