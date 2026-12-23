"""The Tardis download, against a made-up server and made-up rows."""

import datetime as dt
import gzip
import random
import shutil
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from evbt.cli import build_app
from evbt.data import commands, fetch_tardis, l2_files, store
from evbt.data.fetch_coinbase import FetchError

REAL_CLIENT = fetch_tardis.client
DAY = dt.date(2021, 3, 1)
MIDNIGHT = 1_614_556_800_000_000
HOUR = 3_600_000_000

COMMON = "exchange,symbol,timestamp,local_timestamp"
HEADERS = {
    "incremental_book_L2": f"{COMMON},is_snapshot,side,price,amount",
    "trades": f"{COMMON},id,side,price,amount",
}


def row(data_type: str, at: int, amount: str = "0.5") -> str:
    """One made-up row that arrived ``at`` microseconds after midnight."""
    local = MIDNIGHT + at
    middle = "false,bid" if data_type == "incremental_book_L2" else "7,buy"
    return f"coinbase,BTC-USD,{local - 40},{local},{middle},100.01,{amount}"


def csv(data_type: str, rows: list[str]) -> bytes:
    return "".join(line + "\n" for line in [HEADERS[data_type], *rows]).encode()


class Server:
    """Serves made-up files, one row each half hour unless given others."""

    def __init__(self) -> None:
        self.files = {
            data_type: gzip.compress(csv(data_type, [row(data_type, n * HOUR // 2) for n in times]))
            for data_type, times in (("incremental_book_L2", range(6)), ("trades", range(4)))
        }
        self.failures: list[int | Exception] = []
        self.requests: list[str] = []
        self.piece = 1 << 16
        self.sent = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "datasets.tardis.dev"
        self.requests.append(request.url.path)
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return httpx.Response(failure)
        data_type = request.url.path.split("/")[3]
        return httpx.Response(200, content=self._pieces(self.files[data_type]))

    def _pieces(self, content: bytes) -> Iterator[bytes]:
        for at in range(0, len(content), self.piece):
            piece = content[at : at + self.piece]
            self.sent += len(piece)
            yield piece


def fetch(
    root: Path,
    server: Server,
    data_type: str = "incremental_book_L2",
    *,
    hours: int = 1,
    date: dt.date = DAY,
    now: int = 0,
    exchange: str = "coinbase",
    symbol: str = "BTC-USD",
) -> fetch_tardis.Fetched:
    with fetch_tardis.client(httpx.MockTransport(server)) as http:
        return fetch_tardis.download(
            http,
            root,
            exchange=exchange,
            data_type=data_type,
            symbol=symbol,
            date=date,
            hours=hours,
            now=now,
            sleep=lambda _: None,
        )


def stored(root: Path, data_type: str = "incremental_book_L2") -> bytes:
    path = root / "tardis" / "coinbase" / data_type / "2021-03-01" / "BTC-USD.csv.gz"
    return gzip.decompress(path.read_bytes())


@pytest.mark.parametrize("data_type", ["incremental_book_L2", "trades"])
def test_the_first_hour_is_kept_as_it_came(tmp_path: Path, data_type: str) -> None:
    server = Server()

    result = fetch(tmp_path, server, data_type)

    # The row that arrived exactly one hour after midnight belongs to the next hour.
    first_two = [row(data_type, 0), row(data_type, HOUR // 2)]
    assert stored(tmp_path, data_type) == csv(data_type, first_two)
    assert server.requests == [f"/v1/coinbase/{data_type}/2021/03/01/BTC-USD.csv.gz"]
    assert (result.rows, result.new) == (2, True)


def test_a_whole_day_keeps_everything(tmp_path: Path) -> None:
    server = Server()

    result = fetch(tmp_path, server, hours=24)

    assert stored(tmp_path) == gzip.decompress(server.files["incremental_book_L2"])
    assert result.rows == 6


def test_it_stops_reading_once_the_hours_are_complete(tmp_path: Path) -> None:
    server = Server()
    numbers = random.Random(1)
    rows = [
        row("trades", n * HOUR // 20_000, amount=f"{numbers.random():.8f}") for n in range(200_000)
    ]
    server.files["trades"] = gzip.compress(csv("trades", rows))
    server.piece = 4096

    result = fetch(tmp_path, server, "trades")

    assert result.rows == 20_000
    assert stored(tmp_path, "trades") == csv("trades", rows[:20_000])
    assert server.sent < len(server.files["trades"]) / 2


def test_a_file_in_several_gzip_parts_is_read_to_the_end(tmp_path: Path) -> None:
    server = Server()
    first, second = row("trades", 0), row("trades", 5)
    server.files["trades"] = gzip.compress(csv("trades", [first])) + gzip.compress(
        (second + "\n").encode()
    )
    server.piece = 7

    fetch(tmp_path, server, "trades")

    assert stored(tmp_path, "trades") == csv("trades", [first, second])


def test_a_last_row_without_a_line_end_is_kept(tmp_path: Path) -> None:
    server = Server()
    server.files["trades"] = gzip.compress(csv("trades", [row("trades", 0)]).rstrip(b"\n"))

    result = fetch(tmp_path, server, "trades")

    assert stored(tmp_path, "trades") == csv("trades", [row("trades", 0)])
    assert result.rows == 1


def test_running_again_asks_only_for_what_is_missing(tmp_path: Path) -> None:
    server = Server()
    fetch(tmp_path, server, hours=2)

    again = fetch(tmp_path, server, hours=1)

    assert (again.rows, again.new) == (4, False)
    assert len(server.requests) == 1

    longer = fetch(tmp_path, server, hours=3)

    assert (longer.rows, longer.new) == (6, True)
    assert len(server.requests) == 2


def test_a_changed_or_lost_file_is_fetched_again(tmp_path: Path) -> None:
    server = Server()
    fetch(tmp_path, server)
    path = tmp_path / l2_files.file_path("coinbase", "incremental_book_L2", "BTC-USD", DAY)

    path.write_bytes(b"something else")
    assert fetch(tmp_path, server).new
    path.unlink()
    assert fetch(tmp_path, server).new

    assert len(server.requests) == 3


@pytest.mark.parametrize("day", [dt.date(2021, 3, 2), dt.date(2021, 3, 31)])
def test_only_the_first_of_a_month_is_asked_for(tmp_path: Path, day: dt.date) -> None:
    server = Server()

    with pytest.raises(FetchError, match="only the first day of a month"):
        fetch(tmp_path, server, date=day)

    assert server.requests == []


@pytest.mark.parametrize(
    ("field", "value"),
    [("exchange", "../x"), ("symbol", "BTC/USD"), ("data_type", "quotes"), ("hours", 0)],
)
def test_a_request_that_makes_no_sense_is_not_sent(
    tmp_path: Path, field: str, value: str | int
) -> None:
    server = Server()

    with pytest.raises(FetchError):
        fetch(tmp_path, server, **{field: value})  # type: ignore[arg-type]

    assert server.requests == []


def test_a_busy_or_failing_server_is_asked_again(tmp_path: Path) -> None:
    server = Server()
    server.failures = [429, 503]

    assert fetch(tmp_path, server).new
    assert len(server.requests) == 3


@pytest.mark.parametrize(
    ("status", "message"),
    [(400, "Are the exchange and symbol right?"), (401, "without a key"), (404, "404")],
)
def test_a_refusal_is_not_retried(tmp_path: Path, status: int, message: str) -> None:
    server = Server()
    server.failures = [status, status]

    with pytest.raises(FetchError, match=message.replace("?", r"\?")):
        fetch(tmp_path, server)

    assert len(server.requests) == 1


def test_a_server_that_stays_busy_gives_up(tmp_path: Path) -> None:
    server = Server()
    server.failures = [500] * 10

    with pytest.raises(FetchError, match="500"):
        fetch(tmp_path, server)

    assert len(server.requests) == fetch_tardis.ATTEMPTS


def test_a_request_that_fails_is_reported(tmp_path: Path) -> None:
    server = Server()
    server.failures = [httpx.ConnectError("no")]

    with pytest.raises(FetchError, match="ConnectError"):
        fetch(tmp_path, server)


def good_file(data_type: str = "trades") -> bytes:
    return gzip.compress(csv(data_type, [row(data_type, 0)]))


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (good_file()[:-9], "cut short or damaged"),
        (b"not gzip at all", "cut short or damaged"),
        (gzip.compress(b""), "no data"),
        (gzip.compress(b"a,b,c\n1,2,3\n"), "columns"),
        (gzip.compress(csv("trades", ["coinbase,BTC-USD,1,soon,7,buy,1,1"])), "local_timestamp"),
        (gzip.compress(csv("trades", ["coinbase,BTC-USD"])), "local_timestamp"),
    ],
)
def test_a_file_that_cannot_be_right_leaves_nothing_behind(
    tmp_path: Path, content: bytes, message: str
) -> None:
    server = Server()
    server.files["trades"] = content

    with pytest.raises(FetchError, match=message):
        fetch(tmp_path, server, "trades")

    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


def test_an_hour_may_be_without_trades_but_not_without_a_book(tmp_path: Path) -> None:
    server = Server()
    server.files = {
        data_type: gzip.compress(csv(data_type, [row(data_type, 2 * HOUR)]))
        for data_type in l2_files.TYPES
    }

    assert fetch(tmp_path, server, "trades").rows == 0
    assert stored(tmp_path, "trades") == csv("trades", [])
    with pytest.raises(FetchError, match="no rows before"):
        fetch(tmp_path, server, "incremental_book_L2")


def test_the_hash_covers_the_two_files_of_one_day_and_nothing_else(tmp_path: Path) -> None:
    one, two = tmp_path / "one", tmp_path / "two"
    for root, now in ((one, 1), (two, 2)):
        for data_type in l2_files.TYPES:
            fetch(root, Server(), data_type, now=now)
    wanted = {"exchange": "coinbase", "symbol": "BTC-USD", "date": DAY}
    first = l2_files.data_hash(one, **wanted)

    # Neither the time of the download nor another symbol changes it.
    assert l2_files.data_hash(two, **wanted) == first
    fetch(two, Server(), "trades", symbol="ETH-USD")
    assert l2_files.data_hash(two, **wanted) == first

    other = Server()
    other.files["trades"] = gzip.compress(csv("trades", [row("trades", 0, amount="0.25")]))
    shutil.rmtree(two)
    for data_type in l2_files.TYPES:
        fetch(two, other, data_type)
    assert l2_files.data_hash(two, **wanted) != first


def test_the_hash_needs_both_files(tmp_path: Path) -> None:
    fetch(tmp_path, Server(), "trades")

    with pytest.raises(store.StoreError, match="incremental_book_L2"):
        l2_files.data_hash(tmp_path, exchange="coinbase", symbol="BTC-USD", date=DAY)


def test_an_unreadable_manifest_is_reported(tmp_path: Path) -> None:
    (tmp_path / "tardis").mkdir()
    (tmp_path / "tardis" / "manifest.json").write_text("{")

    with pytest.raises(store.StoreError, match="unreadable manifest"):
        fetch(tmp_path, Server())


def invoke(monkeypatch: pytest.MonkeyPatch, server: Server, *arguments: str) -> tuple[int, str]:
    monkeypatch.setattr(
        commands.fetch_tardis, "client", lambda: REAL_CLIENT(httpx.MockTransport(server))
    )
    result = CliRunner().invoke(build_app(), ["data", "fetch", "tardis", *arguments])
    return result.exit_code, result.output


def test_the_command_fetches_both_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = Server()
    arguments = (
        "--exchange", "kraken", "--symbol", "BTC-USD", "--date", "2021-03-01",
        "--types", "incremental_book_L2,trades", "--hours", "1", "--out", str(tmp_path),
    )  # fmt: skip

    code, output = invoke(monkeypatch, server, *arguments)

    assert code == 0, output
    assert output == (
        "incremental_book_L2: 2 rows, the first 1 hour(s) of 2021-03-01\n"
        "trades: 2 rows, the first 1 hour(s) of 2021-03-01\n"
    )
    code, output = invoke(monkeypatch, server, *arguments)
    assert output.count("already there") == 2
    assert len(server.requests) == 2


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--date", "2021-03-02", "first day of a month"),
        ("--date", "March", "must be a date"),
        ("--types", "quotes", "incremental_book_L2"),
        ("--types", ",", "names nothing"),
        ("--symbol", "BTC/USD", "not a usable name"),
        ("--exchange", "a b", "not a usable name"),
        ("--hours", "25", "24"),
    ],
)
def test_the_command_refuses_wrong_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: str, value: str, message: str
) -> None:
    server = Server()
    arguments = {
        "--exchange": "coinbase",
        "--symbol": "BTC-USD",
        "--date": "2021-03-01",
        "--out": str(tmp_path),
        option: value,
    }
    monkeypatch.setenv("COLUMNS", "200")

    flat = [part for pair in arguments.items() for part in pair]
    code, output = invoke(monkeypatch, server, *flat)

    assert code == 2, output
    assert message in output
    assert server.requests == []


def test_the_command_says_what_went_wrong(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = Server()
    server.failures = [400]

    code, output = invoke(
        monkeypatch, server, "--exchange", "coinbase", "--symbol", "NOPE", "--date", "2021-03-01",
        "--out", str(tmp_path),
    )  # fmt: skip

    assert code == 1
    assert "coinbase incremental_book_L2 NOPE 2021-03-01: the server answered 400" in output


@pytest.mark.parametrize(
    ("exchange", "warned"),
    [("coinbase", True), ("coinbase-international", True), ("kraken", False)],
)
def test_the_command_warns_about_coinbase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exchange: str, warned: bool
) -> None:
    code, output = invoke(
        monkeypatch, Server(), "--exchange", exchange, "--symbol", "BTC-USD",
        "--date", "2021-03-01", "--out", str(tmp_path),
    )  # fmt: skip

    assert code == 0, output
    assert ("terms don't allow" in output) == warned
