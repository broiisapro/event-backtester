"""The Tiingo download, against a made-up server. The key must never show anywhere."""

import datetime as dt
import functools
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from evbt.cli import build_app
from evbt.data import commands, fetch_tiingo, store

KEY = "made-up-key-4f9c2a7e81"
DAY = 86_400_000_000
REAL_CLIENT = fetch_tiingo.client


def micros(day: dt.date) -> int:
    return (day - dt.date(1970, 1, 1)).days * DAY


def row(day: dt.date, factor: float = 1.0) -> dict[str, Any]:
    """A made-up day: the adjusted prices are half the raw ones, times ``factor``."""
    return {
        "date": f"{day.isoformat()}T00:00:00.000Z",
        "open": 200.0,
        "high": 220.0,
        "low": 180.0,
        "close": 210.0,
        "volume": 1000,
        "adjOpen": 100.0 * factor,
        "adjHigh": 110.0 * factor,
        "adjLow": 90.0 * factor,
        "adjClose": 105.0 * factor,
        "adjVolume": 2000,
        "divCash": 0.0,
        "splitFactor": 1.0,
    }


class Server:
    """Weekday prices from 4 January 2021 up to and including ``today``."""

    def __init__(self, today: dt.date, *, factor: float = 1.0) -> None:
        self.today = today
        self.factor = factor
        self.holidays: set[dt.date] = set()
        self.answer: httpx.Response | Exception | None = None
        self.failures: list[int] = []
        self.requests: list[tuple[str, str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Token {KEY}"
        assert KEY not in str(request.url)
        ticker = request.url.path.split("/")[3]
        start, end = (request.url.params[k] for k in ("startDate", "endDate"))
        self.requests.append((ticker, start, end))
        if self.failures:
            status = self.failures.pop(0)
            return httpx.Response(status, json={"detail": f"no, {KEY}"})
        if isinstance(self.answer, Exception):
            raise self.answer
        if self.answer is not None:
            return self.answer
        day = max(dt.date.fromisoformat(start), dt.date(2021, 1, 4))
        rows = []
        while day <= min(dt.date.fromisoformat(end), self.today):
            if day.weekday() < 5 and day not in self.holidays:
                rows.append(row(day, self.factor))
            day += dt.timedelta(days=1)
        return httpx.Response(200, json=rows)

    def now(self) -> int:
        """Noon of ``today``."""
        return micros(self.today) + DAY // 2


def run(
    monkeypatch: pytest.MonkeyPatch,
    server: Server,
    root: Path,
    *,
    tickers: str = "XLK",
    start: str = "2021-01-04",
    key: str | None = KEY,
) -> tuple[int, str]:
    client = functools.partial(REAL_CLIENT, transport=httpx.MockTransport(server))
    monkeypatch.setattr(fetch_tiingo, "client", client)
    monkeypatch.setattr(fetch_tiingo.time, "sleep", lambda _: None)
    monkeypatch.setattr(commands, "_now", server.now)
    if key is None:
        monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    else:
        monkeypatch.setenv("TIINGO_API_KEY", key)
    arguments = ["--tickers", tickers, "--start", start, "--out", str(root)]
    result = CliRunner().invoke(build_app(), ["data", "fetch", "tiingo", *arguments])
    if result.exception and not isinstance(result.exception, SystemExit):
        raise result.exception
    return result.exit_code, result.output


def stored(root: Path, ticker: str = "XLK") -> Any:
    return store.read_bars(root, source="tiingo", granularity="1d", symbol=ticker)


def test_the_adjusted_prices_are_kept_as_they_come(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Tuesday noon: Tuesday isn't over, so only Monday is kept.
    code, output = run(monkeypatch, Server(dt.date(2021, 1, 5)), tmp_path)

    assert code == 0, output
    monday = micros(dt.date(2021, 1, 4))
    assert stored(tmp_path).rows() == [
        ("XLK", monday, monday + DAY, 100.0, 110.0, 90.0, 105.0, 2000.0)
    ]
    assert "XLK: 1 bar, 2021-01-04 to 2021-01-04, 1 new" in output


def test_every_run_replaces_the_whole_history_in_one_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run(monkeypatch, Server(dt.date(2021, 1, 12)), tmp_path)

    # A dividend has since changed every earlier adjusted price.
    later = Server(dt.date(2021, 1, 19), factor=0.5)
    code, output = run(monkeypatch, later, tmp_path, start="2021-01-11")

    assert code == 0, output
    assert later.requests == [("XLK", "2021-01-04", "2021-01-18")]  # nothing is dropped
    assert stored(tmp_path)["close"].to_list() == [52.5] * 11


def test_an_answer_with_fewer_bars_than_before_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run(monkeypatch, Server(dt.date(2021, 1, 12)), tmp_path)
    before = stored(tmp_path)

    short = Server(dt.date(2021, 1, 12))
    short.answer = httpx.Response(200, json=[row(dt.date(2021, 1, 4))])
    code, output = run(monkeypatch, short, tmp_path)

    assert code == 1
    assert "fewer bars" in output
    assert stored(tmp_path).equals(before)


def test_without_a_key_it_says_so_and_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in (None, "", "  "):
        server = Server(dt.date(2021, 1, 12))
        code, output = run(monkeypatch, server, tmp_path, key=key)

        assert code == 2
        assert "TIINGO_API_KEY" in output
        assert server.requests == []


def test_a_key_that_cannot_be_sent_is_not_repeated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, output = run(monkeypatch, Server(dt.date(2021, 1, 12)), tmp_path, key=f"{KEY}\nx")

    assert code == 2
    assert KEY not in output


def test_the_rate_limit_is_not_hammered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = Server(dt.date(2021, 1, 12))
    server.failures = [429]

    code, output = run(monkeypatch, server, tmp_path, tickers="XLK,XLF")

    assert code == 1
    assert "50 requests an hour" in output
    assert len(server.requests) == 1


def test_a_failing_server_is_tried_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = Server(dt.date(2021, 1, 12))
    server.failures = [500, 503]

    assert run(monkeypatch, server, tmp_path)[0] == 0
    assert len(server.requests) == 3


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(401, json={"detail": f"Invalid token {KEY}."}),
        httpx.Response(404, json={"detail": "Not found."}),
        httpx.Response(200, text=f"<html>{KEY}"),
        httpx.Response(200, json={"detail": KEY}),
        httpx.Response(200, json=[{"date": "2021-01-04", "adjOpen": KEY}]),
        httpx.Response(200, json=[row(dt.date(2021, 1, 4)) | {"adjClose": None}]),
        httpx.Response(200, json=[]),
        httpx.ConnectError(f"refused, sent {KEY}"),
    ],
)
def test_the_key_never_shows_when_something_goes_wrong(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    answer: httpx.Response | Exception,
) -> None:
    caplog.set_level(logging.DEBUG)
    server = Server(dt.date(2021, 1, 12))
    server.answer = answer

    code, output = run(monkeypatch, server, tmp_path)

    assert code == 1
    assert "XLK" in output
    assert KEY not in output
    assert KEY not in caplog.text
    assert not list(tmp_path.iterdir())


def test_the_key_is_not_in_the_output_or_the_files_of_a_good_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    code, output = run(monkeypatch, Server(dt.date(2021, 1, 12)), tmp_path, tickers="XLK,XLF")

    assert code == 0, output
    assert KEY not in output
    assert KEY not in caplog.text
    assert KEY not in repr(fetch_tiingo.client(KEY).headers)
    for path in tmp_path.rglob("*"):
        assert path.is_dir() or KEY.encode() not in path.read_bytes()


def test_check_does_not_list_weekends_and_lone_holidays_as_holes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = Server(dt.date(2021, 2, 1))
    server.holidays = {dt.date(2021, 1, 18), dt.date(2021, 1, 26), dt.date(2021, 1, 27)}
    run(monkeypatch, server, tmp_path)

    result = CliRunner().invoke(build_app(), ["data", "check", "--data", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert "1 single weekday without a bar: 2021-01-18" in result.output
    assert "missing 2021-01-26 to 2021-01-27 (2 weekdays)" in result.output
    assert "01-09" not in result.output


@pytest.mark.parametrize("status", [401, 403])
def test_a_refused_key_is_named_by_its_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    server = Server(dt.date(2021, 1, 12))
    server.failures = [status]

    code, output = run(monkeypatch, server, tmp_path)

    assert code == 1
    assert f"{status}. Is TIINGO_API_KEY right?" in output
