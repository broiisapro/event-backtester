"""The Coin Metrics download, against a made-up server."""

import datetime as dt
import functools
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from evbt.cli import build_app
from evbt.data import checks, commands, fetch_coinmetrics, store
from evbt.data.fetch_coinbase import FetchError
from evbt.data.handler import BarHandler

DAY = 86_400_000_000
MINUTE = 60_000_000
REAL_CLIENT = fetch_coinmetrics.client


def micros(day: dt.date) -> int:
    return (day - dt.date(1970, 1, 1)).days * DAY


def january(day: int) -> dt.date:
    return dt.date(2021, 1, day)


class Server:
    """A made-up price for each day from 4 January 2021 up to and including ``newest``."""

    def __init__(self, newest: dt.date = dt.date(2021, 1, 31)) -> None:
        self.newest = newest
        self.prices: dict[dt.date, str | None] = {}
        self.page = 10_000
        self.failures: list[int] = []
        self.answer: httpx.Response | Exception | None = None
        self.requests: list[dict[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v4/timeseries/asset-metrics"
        params = dict(request.url.params)
        self.requests.append(params)
        if self.failures:
            return httpx.Response(self.failures.pop(0))
        if isinstance(self.answer, Exception):
            raise self.answer
        if self.answer is not None:
            return self.answer
        first = max(dt.date.fromisoformat(params["start_time"]), january(4))
        last = min(dt.date.fromisoformat(params["end_time"]), self.newest)
        rows = [
            {
                "asset": params["assets"],
                "time": f"{day.isoformat()}T00:00:00.000000000Z",
                "PriceUSD": self.prices.get(day, f"{100 + day.day}.5"),
            }
            for day in (first + dt.timedelta(n) for n in range((last - first).days + 1))
        ]
        at = int(params.get("next_page_token", "0"))
        body: dict[str, Any] = {"data": rows[at : at + self.page]}
        if at + self.page < len(rows):
            body["next_page_token"] = str(at + self.page)
        return httpx.Response(200, json=body)


def fetch(
    root: Path,
    server: Server,
    *,
    start: dt.date = dt.date(2021, 1, 4),
    now: int = micros(dt.date(2021, 1, 11)) + 60 * MINUTE,
    end: dt.date | None = None,
    product: str = "BTC-USD",
) -> Any:
    with fetch_coinmetrics.client(httpx.MockTransport(server)) as http:
        return fetch_coinmetrics.download(
            http,
            root,
            product,
            start=micros(start),
            now=now,
            end=None if end is None else micros(end),
            sleep=lambda _: None,
        )


def stored(root: Path) -> Any:
    return store.read_bars(root, source="coinmetrics", granularity="1d", symbol="BTC-USD")


def test_a_days_price_is_its_whole_bar_and_the_volume_is_unknown(tmp_path: Path) -> None:
    result = fetch(tmp_path, Server(), end=january(6))

    bars = stored(tmp_path)
    assert result.new == 2
    assert bars["ts_open"].to_list() == [micros(january(4)), micros(january(5))]
    assert bars["ts_close"].to_list() == [micros(january(5)), micros(january(6))]
    for column in ("open", "high", "low", "close"):
        assert bars[column].to_list() == [104.5, 105.5]
    assert bars["volume"].is_nan().all()


def test_it_asks_for_the_daily_price_of_one_asset(tmp_path: Path) -> None:
    server = Server()

    fetch(tmp_path, server, end=january(8))

    [params] = server.requests
    assert params["assets"] == "btc"
    assert params["metrics"] == "PriceUSD"
    assert params["frequency"] == "1d"
    assert (params["start_time"], params["end_time"]) == ("2021-01-04", "2021-01-07")
    assert params["paging_from"] == "start"


@pytest.mark.parametrize(("minutes", "newest"), [(-1, 9), (4, 9), (5, 10)])
def test_a_day_is_taken_once_it_is_over_and_published(
    tmp_path: Path, minutes: int, newest: int
) -> None:
    fetch(tmp_path, Server(), now=micros(january(11)) + minutes * MINUTE)

    assert stored(tmp_path)["ts_open"][-1] == micros(january(newest))


def test_a_price_cannot_be_read_before_its_day_is_over(tmp_path: Path) -> None:
    fetch(tmp_path, Server(), end=january(8))
    handler = BarHandler.from_store(
        tmp_path, source="coinmetrics", granularity="1d", symbols=["BTC-USD"]
    )

    event = handler.next_event()

    assert event is not None
    assert event.ts == micros(january(5))
    assert handler.history("BTC-USD", ["close"], 5, event.ts)["close"].to_list() == [104.5]


def test_every_page_is_read(tmp_path: Path) -> None:
    server = Server()
    server.page = 3

    fetch(tmp_path, server)

    assert stored(tmp_path).height == 7
    assert [p.get("next_page_token") for p in server.requests] == [None, "3", "6"]


def test_a_second_run_takes_corrected_prices(tmp_path: Path) -> None:
    server = Server()
    fetch(tmp_path, server)
    server.prices[january(5)] = "99.0"

    result = fetch(tmp_path, server, now=micros(january(12)) + 60 * MINUTE)

    assert result.new == 1
    assert stored(tmp_path)["close"][1] == 99.0


def test_the_file_keeps_its_range(tmp_path: Path) -> None:
    server = Server()
    fetch(tmp_path, server, start=january(6))

    result = fetch(tmp_path, server, start=january(8), end=january(9))

    assert result.new == 0
    assert stored(tmp_path)["ts_open"][0] == micros(january(6))
    assert stored(tmp_path)["ts_open"][-1] == micros(january(10))


def test_a_shorter_history_keeps_the_old_file(tmp_path: Path) -> None:
    server = Server()
    fetch(tmp_path, server)
    server.prices[january(5)] = None

    with pytest.raises(FetchError, match="fewer bars"):
        fetch(tmp_path, server)

    assert stored(tmp_path).height == 7


def test_a_day_without_a_price_is_a_gap(tmp_path: Path) -> None:
    server = Server()
    server.prices[january(6)] = None

    fetch(tmp_path, server)

    [report] = checks.check_folder(tmp_path)
    assert not report.broken
    assert report.notes == ["missing 2021-01-06 (1 bar)", "volume not known"]


@pytest.mark.parametrize("product", ["BTC", "BTC-EUR", "-USD"])
def test_only_dollar_prices(tmp_path: Path, product: str) -> None:
    server = Server()

    with pytest.raises(FetchError, match="like BTC-USD"):
        fetch(tmp_path, server, product=product)

    assert not server.requests


@pytest.mark.parametrize("status", [429, 503])
def test_a_busy_server_is_asked_again(tmp_path: Path, status: int) -> None:
    server = Server()
    server.failures = [status, status]

    fetch(tmp_path, server)

    assert len(server.requests) == 3


@pytest.mark.parametrize(
    ("status", "message", "tries"),
    [(400, "Is the name right", 1), (403, "answered 403", 1), (500, "answered 500", 5)],
)
def test_a_refusal_writes_nothing(tmp_path: Path, status: int, message: str, tries: int) -> None:
    server = Server()
    server.failures = [status] * 10

    with pytest.raises(FetchError, match=message):
        fetch(tmp_path, server)

    assert len(server.requests) == tries
    assert not list(tmp_path.iterdir())


def row(**changes: Any) -> dict[str, Any]:
    return {"asset": "btc", "time": "2021-01-04T00:00:00.000000000Z", "PriceUSD": "1"} | changes


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(200, text="<html>"),
        httpx.Response(200, json={"error": "no"}),
        httpx.Response(200, json={"data": [row(asset="eth")]}),
        httpx.Response(200, json={"data": [row(time="2021-01-04T16:00:00.000000000Z")]}),
        httpx.Response(200, json={"data": [row(PriceUSD="soon")]}),
        httpx.Response(200, json={"data": [{"asset": "btc"}]}),
        httpx.Response(200, json={"data": []}),
        httpx.ConnectError("refused"),
    ],
)
def test_a_wrong_answer_writes_nothing(tmp_path: Path, answer: httpx.Response | Exception) -> None:
    server = Server()
    server.answer = answer

    with pytest.raises(FetchError, match="BTC-USD"):
        fetch(tmp_path, server)

    assert not list(tmp_path.iterdir())


def test_the_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = Server()
    fake = functools.partial(REAL_CLIENT, httpx.MockTransport(server))
    monkeypatch.setattr(fetch_coinmetrics, "client", fake)
    monkeypatch.setattr(fetch_coinmetrics, "PAUSE", 0)
    monkeypatch.setattr(commands, "_now", lambda: micros(january(11)) + 60 * MINUTE)
    command = [
        "data",
        "fetch",
        "coinmetrics",
        "--products",
        "BTC-USD,ETH-USD",
        "--start",
        "2021-01-04",
        "--end",
        "2021-01-08",
        "--out",
        str(tmp_path),
    ]

    result = CliRunner().invoke(build_app(), command)

    assert result.exit_code == 0, result.output
    assert "BTC-USD: 4 bars, 2021-01-04 to 2021-01-07, 4 new" in result.output
    assert "ETH-USD: 4 bars" in result.output


def test_the_command_refuses_an_end_before_the_start(tmp_path: Path) -> None:
    command = ["data", "fetch", "coinmetrics", "--products", "BTC-USD", "--out", str(tmp_path)]

    result = CliRunner().invoke(
        build_app(), [*command, "--start", "2021-01-04", "--end", "2021-01-04"]
    )

    assert result.exit_code == 2
