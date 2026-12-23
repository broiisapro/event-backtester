"""The order-book handler, on made-up files in the recorded format."""

import datetime as dt
import gzip
import json
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from polars.testing import assert_frame_equal
from typer.testing import CliRunner

from evbt.book.l2 import L2Book
from evbt.cli import build_app
from evbt.config import L2RunConfig, TardisData, load_run
from evbt.data import fetch_tardis, l2_files, store
from evbt.data.l2_handler import TardisBookHandler
from evbt.engine_l2 import run_books
from evbt.events import BookChange, BookSnapshot, Instrument, L2Event, TradePrint
from evbt.synth import SynthBookHandler, synth_book

DAY = dt.date(2021, 3, 1)
MIDNIGHT = 1_614_556_800_000_000
HOUR = 3_600_000_000
EXCHANGE = "coinbase"
"""Only a folder name here: every row is made up."""


def book_row(
    at: int, side: str, price: str, amount: str, *, snapshot: bool = False, sent: int = 40
) -> str:
    """One book row that arrived ``at`` microseconds after midnight."""
    local = MIDNIGHT + at
    flag = "true" if snapshot else "false"
    return f"x,BTCUSD,{local - sent},{local},{flag},{side},{price},{amount}"


def trade_row(at: int, side: str, price: str, amount: str) -> str:
    local = MIDNIGHT + at
    return f"x,BTCUSD,{local - 40},{local},7,{side},{price},{amount}"


def snapshot(at: int) -> list[str]:
    """A small book, its levels in no particular order."""
    levels = [("bid", "99.00", "2"), ("ask", "101.00", "1"), ("bid", "100.00", "1")]
    return [book_row(at, *level, snapshot=True) for level in [*levels, ("ask", "102.00", "3")]]


def save(
    root: Path,
    book: list[str],
    trades: list[str],
    *,
    hours: int = 24,
    exchange: str = EXCHANGE,
    date: dt.date = DAY,
) -> None:
    """Put made-up rows where the download would, by way of the download."""

    def serve(request: httpx.Request) -> httpx.Response:
        data_type = request.url.path.split("/")[3]
        rows = book if data_type == "incremental_book_L2" else trades
        header = ",".join(fetch_tardis.COLUMNS[data_type])
        content = gzip.compress("\n".join([header, *rows, ""]).encode())
        return httpx.Response(200, content=iter([content]))

    with fetch_tardis.client(httpx.MockTransport(serve)) as http:
        for data_type in l2_files.TYPES:
            fetch_tardis.download(
                http,
                root,
                exchange=exchange,
                data_type=data_type,
                symbol="BTCUSD",
                date=date,
                hours=hours,
                now=0,
            )


def wanted(**changes: object) -> TardisData:
    settings: dict[str, object] = {
        "kind": "tardis",
        "exchange": EXCHANGE,
        "symbol": "BTCUSD",
        "date": DAY,
        "hours": 1,
        "lot_size": Decimal("0.001"),
    }
    return TardisData.model_validate(settings | changes)


def events(root: Path, **changes: object) -> list[L2Event]:
    handler = TardisBookHandler(wanted(**changes), root)
    found = []
    while event := handler.next_event():
        found.append(event)
    return found


def short(event: L2Event) -> tuple[object, ...]:
    """What matters about an event, with times counted from midnight."""
    at = event.ts - MIDNIGHT
    if isinstance(event, BookSnapshot):
        return (at, "snapshot", event.bids, event.asks)
    if isinstance(event, BookChange):
        return (at, "change", event.side, event.price_ticks, event.size_lots)
    return (at, "trade", event.taker_side, event.price_ticks, event.size_lots)


SNAPSHOT = (((10000, 1000), (9900, 2000)), ((10100, 1000), (10200, 3000)))


def test_at_the_same_time_trades_come_before_the_book(tmp_path: Path) -> None:
    book = [
        *snapshot(5),
        book_row(10, "ask", "101.00", "0.5"),
        book_row(10, "bid", "99.00", "0"),
        book_row(20, "bid", "100.00", "4"),
    ]
    trades = [
        trade_row(5, "sell", "100.00", "0.1"),
        trade_row(10, "buy", "101.00", "0.3"),
        trade_row(10, "buy", "101.00", "0.2"),
        trade_row(30, "sell", "100.00", "1"),
    ]
    save(tmp_path, book, trades)

    assert [short(event) for event in events(tmp_path)] == [
        (5, "trade", "sell", 10000, 100),
        (5, "snapshot", *SNAPSHOT),
        (10, "trade", "buy", 10100, 300),
        (10, "trade", "buy", 10100, 200),
        (10, "change", "ask", 10100, 500),
        (10, "change", "bid", 9900, 0),
        (20, "change", "bid", 10000, 4000),
        (30, "trade", "sell", 10000, 1000),
    ]


def test_rows_before_the_first_snapshot_are_left_out(tmp_path: Path) -> None:
    save(tmp_path, [book_row(1, "bid", "50.00", "1"), *snapshot(5)], [])

    assert [short(event) for event in events(tmp_path)] == [(5, "snapshot", *SNAPSHOT)]


def test_each_snapshot_is_one_event_and_an_empty_level_is_not_in_it(tmp_path: Path) -> None:
    again = [
        book_row(8, "bid", "98.00", "1", snapshot=True),
        book_row(8, "ask", "103.00", "0", snapshot=True),
        book_row(8, "ask", "104.00", "2", snapshot=True),
    ]
    save(tmp_path, [*snapshot(5), *again, book_row(9, "ask", "104.00", "1")], [])

    assert [short(event) for event in events(tmp_path)] == [
        (5, "snapshot", *SNAPSHOT),
        (8, "snapshot", ((9800, 1000),), ((10400, 2000),)),
        (9, "change", "ask", 10400, 1000),
    ]


def test_events_carry_both_clocks_and_the_symbol(tmp_path: Path) -> None:
    save(tmp_path, snapshot(5), [trade_row(7, "buy", "101.00", "1")])

    first, second = events(tmp_path)

    assert (first.symbol, first.exchange_ts) == ("BTCUSD", MIDNIGHT - 35)
    assert (second.symbol, second.exchange_ts) == ("BTCUSD", MIDNIGHT - 33)


def test_sizes_become_whole_lots(tmp_path: Path) -> None:
    book = [
        *snapshot(5),
        book_row(6, "bid", "99.00", "1.2349"),
        book_row(7, "bid", "99.00", "8e-8"),
    ]
    trades = [
        trade_row(8, "unknown", "100.00", "2.5e-3"),
        trade_row(9, "buy", "101.00", "8e-8"),
    ]
    save(tmp_path, book, trades)

    # A trade of less than one lot is left out, and so little left on a level is none.
    assert [short(event) for event in events(tmp_path)][1:] == [
        (6, "change", "bid", 9900, 1234),
        (7, "change", "bid", 9900, 0),
        (8, "trade", None, 10000, 2),
    ]


@pytest.mark.parametrize("where", ["snapshot", "change", "trade"])
def test_a_price_between_two_ticks_is_an_error(tmp_path: Path, where: str) -> None:
    odd = "100.005"
    book = snapshot(5)
    trades: list[str] = []
    if where == "snapshot":
        book.append(book_row(5, "bid", odd, "1", snapshot=True))
    elif where == "change":
        book.append(book_row(6, "bid", odd, "1"))
    else:
        trades = [trade_row(6, "buy", odd, "1")]
    save(tmp_path, book, trades)

    with pytest.raises(store.StoreError, match=r"100\.005.*tick_size"):
        events(tmp_path)


def test_later_hours_start_with_the_book_as_it_stood(tmp_path: Path) -> None:
    book = [
        *snapshot(5),
        book_row(10, "ask", "101.00", "0"),
        book_row(HOUR - 3, "bid", "100.00", "7"),
        book_row(HOUR, "bid", "99.00", "5"),
        book_row(2 * HOUR - 1, "ask", "102.00", "1"),
        book_row(2 * HOUR, "ask", "102.00", "9"),
    ]
    trades = [
        trade_row(20, "buy", "102.00", "1"),
        trade_row(HOUR + 1, "buy", "102.00", "1"),
        trade_row(2 * HOUR, "buy", "102.00", "1"),
    ]
    save(tmp_path, book, trades)

    assert [short(event) for event in events(tmp_path, start_hour=1)] == [
        (HOUR - 3, "snapshot", ((10000, 7000), (9900, 2000)), ((10200, 3000),)),
        (HOUR, "change", "bid", 9900, 5000),
        (HOUR + 1, "trade", "buy", 10200, 1000),
        (2 * HOUR - 1, "change", "ask", 10200, 1000),
    ]


def test_a_quiet_window_still_has_its_book(tmp_path: Path) -> None:
    save(tmp_path, snapshot(5), [])

    assert [short(event) for event in events(tmp_path, start_hour=3)] == [
        (5, "snapshot", *SNAPSHOT)
    ]


def test_the_handler_looks_ahead_without_moving(tmp_path: Path) -> None:
    save(tmp_path, snapshot(5), [trade_row(7, "buy", "101.00", "1")])
    handler = TardisBookHandler(wanted(), tmp_path)

    assert handler.symbols() == ("BTCUSD",)
    assert handler.instrument("BTCUSD") == Instrument(
        symbol="BTCUSD", tick_size=Decimal("0.01"), lot_size=Decimal("0.001")
    )
    with pytest.raises(KeyError):
        handler.instrument("ETHUSD")
    assert (handler.now, handler.peek_ts()) == (None, MIDNIGHT + 5)
    assert (handler.now, handler.peek_ts()) == (None, MIDNIGHT + 5)
    handler.next_event()
    assert (handler.now, handler.peek_ts()) == (MIDNIGHT + 5, MIDNIGHT + 7)
    handler.next_event()
    assert handler.peek_ts() is None
    assert handler.next_event() is None
    assert handler.next_event() is None
    assert handler.now == MIDNIGHT + 7


def test_the_events_build_a_book(tmp_path: Path) -> None:
    save(tmp_path, [*snapshot(5), book_row(6, "ask", "101.00", "0")], [])
    book = L2Book()

    for event in events(tmp_path):
        assert isinstance(event, BookSnapshot | BookChange)
        book.apply(event)

    assert (book.best("bid"), book.best("ask")) == ((10000, 1000), (10200, 3000))


def test_files_are_read_as_the_run_goes(tmp_path: Path) -> None:
    rows = [book_row(10 + n, "bid", "99.00", "1") for n in range(5_000)]
    bad = book_row(10_000, "middle", "99.00", "1")
    save(tmp_path, [*snapshot(5), *rows, bad], [])
    handler = TardisBookHandler(wanted(), tmp_path)

    for _ in range(100):
        assert handler.next_event() is not None
    with pytest.raises(store.StoreError, match="row"):
        list(iter(handler.next_event, None))


def test_it_says_which_data_it_reads(tmp_path: Path) -> None:
    save(tmp_path, snapshot(5), [])

    handler = TardisBookHandler(wanted(), tmp_path)

    assert handler.data_hash == l2_files.data_hash(
        tmp_path, exchange=EXCHANGE, symbol="BTCUSD", date=DAY
    )


def test_files_that_were_never_fetched_are_named(tmp_path: Path) -> None:
    command = (
        f"evbt data fetch tardis --exchange coinbase --symbol BTCUSD --date 2021-03-01 "
        f"--hours 3 --out {tmp_path}"
    )

    with pytest.raises(store.StoreError, match=command):
        TardisBookHandler(wanted(start_hour=2), tmp_path)


def test_too_few_hours_are_refused(tmp_path: Path) -> None:
    save(tmp_path, snapshot(5), [], hours=1)

    events(tmp_path)
    with pytest.raises(store.StoreError, match="--hours 2"):
        TardisBookHandler(wanted(hours=2), tmp_path)


def as_row(event: L2Event, instrument: Instrument) -> list[str]:
    """An event as the rows a recording of it would hold."""
    times = f"x,BTCUSD,{event.exchange_ts},{event.ts}"

    def level(side: str, ticks: int, lots: int) -> str:
        return f"{side},{ticks * instrument.tick_size},{lots * instrument.lot_size}"

    if isinstance(event, TradePrint):
        side = event.taker_side or "unknown"
        return [f"{times},7,{level(side, event.price_ticks, event.size_lots)}"]
    if isinstance(event, BookChange):
        return [f"{times},false,{level(event.side, event.price_ticks, event.size_lots)}"]
    levels = [("bid", *at) for at in event.bids] + [("ask", *at) for at in event.asks]
    return [f"{times},true,{level(*at)}" for at in levels]


@pytest.mark.parametrize("name", ["obi_naive", "obi_queue"])
def test_a_recording_runs_like_the_events_it_recorded(tmp_path: Path, name: str) -> None:
    loaded = load_run(Path(__file__).parents[1] / "configs" / f"{name}.yaml")
    assert isinstance(loaded, L2RunConfig)
    data = wanted(lot_size=Decimal("0.00000001"))
    instrument = Instrument(symbol="BTCUSD", tick_size=data.tick_size, lot_size=data.lot_size)
    made = list(synth_book(instrument, MIDNIGHT, 900, seed=1, messages_per_second=5))
    rows: dict[bool, list[str]] = {True: [], False: []}
    for event in made:
        rows[isinstance(event, TradePrint)] += as_row(event, instrument)
    save(tmp_path, rows[False], rows[True])

    assert events(tmp_path, lot_size=data.lot_size) == made
    recorded = run_books(loaded, TardisBookHandler(data, tmp_path))
    direct = run_books(loaded, SynthBookHandler(instrument, made))
    assert recorded.trades.height > 0
    assert_frame_equal(recorded.trades, direct.trades)
    assert_frame_equal(recorded.equity, direct.equity)


@pytest.mark.parametrize("data_type", l2_files.TYPES)
def test_a_changed_file_is_not_read(tmp_path: Path, data_type: str) -> None:
    save(tmp_path, snapshot(5), [])
    path = tmp_path / l2_files.file_path(EXCHANGE, data_type, "BTCUSD", DAY)
    path.write_bytes(path.read_bytes() + b"x")

    with pytest.raises(store.StoreError, match="checksum"):
        TardisBookHandler(wanted(), tmp_path)


@pytest.mark.parametrize("data_type", l2_files.TYPES)
def test_one_different_size_changes_the_hash(tmp_path: Path, data_type: str) -> None:
    for name, size in (("one", "1"), ("two", "2")):
        book_size = size if data_type == "incremental_book_L2" else "1"
        trade_size = size if data_type == "trades" else "1"
        save(
            tmp_path / name,
            [*snapshot(5), book_row(6, "bid", "99.00", book_size)],
            [trade_row(7, "buy", "101.00", trade_size)],
        )
    key = l2_files.file_path(EXCHANGE, data_type, "BTCUSD", DAY)
    one, two = (l2_files.read_manifest(tmp_path / name)[key] for name in ("one", "two"))
    assert (one.rows, one.until) == (two.rows, two.until), "nothing but the rows' content differs"

    hashes = {
        l2_files.data_hash(tmp_path / name, exchange=EXCHANGE, symbol="BTCUSD", date=DAY)
        for name in ("one", "two")
    }

    assert len(hashes) == 2


@pytest.mark.parametrize("bid", ["101.00", "101.50"], ids=["at the ask", "above it"])
@pytest.mark.parametrize("start_hour", [0, 1])
def test_a_crossed_snapshot_stops_a_run_with_one_line(
    tmp_path: Path, bid: str, start_hour: int
) -> None:
    crossed = [*snapshot(5), book_row(5, "bid", bid, "1", snapshot=True)]
    later = book_row(HOUR + 1, "bid", "99.00", "3")
    save(tmp_path / "files", [*crossed, later], [])
    example = Path(__file__).parents[1] / "configs/obi_queue.yaml"
    settings = load_run(example).model_dump(mode="json")
    settings["data"] = wanted(start_hour=start_hour).model_dump(mode="json")
    (tmp_path / "run.yaml").write_text(json.dumps(settings))
    out = tmp_path / "out"

    result = CliRunner().invoke(
        build_app(),
        ["run", str(tmp_path / "run.yaml"), "--data", str(tmp_path / "files"), "--out", str(out)],
    )

    assert result.exit_code == 1, result.output
    (line,) = result.output.strip().splitlines()
    assert line.startswith("Error: ")
    assert "BTCUSD.csv.gz" in line
    assert f"local_timestamp {MIDNIGHT + 5} is crossed" in line
    assert f"bid of {bid}" in line
    assert "ask of 101.00" in line
    assert not out.exists()


@pytest.mark.parametrize(
    ("book", "trades", "message"),
    [
        ([book_row(9, "bid", "99.00", "1")], [], "no snapshot"),
        ([*snapshot(9), book_row(5, "bid", "99.00", "1")], [], "out of order"),
        (
            snapshot(5),
            [trade_row(9, "buy", "1.00", "1"), trade_row(8, "buy", "1.00", "1")],
            "order",
        ),
        ([*snapshot(5), book_row(6, "middle", "99.00", "1")], [], "row"),
        (snapshot(5), [trade_row(9, "both", "1.00", "1")], "row"),
        ([*snapshot(5), book_row(6, "bid", "cheap", "1")], [], "row"),
        ([*snapshot(5), book_row(6, "bid", "99.00", "-1")], [], "row"),
        ([*snapshot(5), book_row(6, "bid", "0", "1")], [], "above zero"),
        ([*snapshot(5), book_row(6, "bid", "NaN", "1")], [], "price"),
        ([*snapshot(5), book_row(6, "bid", "99.00", "Infinity")], [], "row"),
        (snapshot(5), [trade_row(9, "buy", "1.00", "NaN")], "row"),
    ],
)
def test_rows_that_cannot_be_right_stop_the_run(
    tmp_path: Path, book: list[str], trades: list[str], message: str
) -> None:
    save(tmp_path, book, trades)

    with pytest.raises(store.StoreError, match=message):
        events(tmp_path)
