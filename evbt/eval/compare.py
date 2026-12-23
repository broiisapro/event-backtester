"""Order-book runs side by side: how much was filled, what it earned, and what came after.

A run's folder has its fills but not the orders that never filled, nor the prices after a
fill. Both are found by running it again from its manifest, which gives the same run. If
it doesn't, the comparison stops.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
from numpy.typing import NDArray

from evbt.book.l2 import L2Book
from evbt.config import L2RunConfig, QueueFills
from evbt.data.l2_handler import TardisBookHandler
from evbt.engine_l2 import replay_books
from evbt.eval.study import STUDY_FILE
from evbt.events import FillEvent, L2Event, OrderEvent, TradePrint
from evbt.execution.l2_broker import BookBroker
from evbt.ledger import CashLedger
from evbt.protocols import BookView, L2Broker, L2Handler
from evbt.runs import MANIFEST, open_books, read_manifest, read_tables
from evbt.strategy.build import build_l2_strategy

type FloatArray = NDArray[np.float64]

HORIZONS_S = (1, 10, 60)
"""Seconds after a fill at which the price is looked at again."""


class CompareError(ValueError):
    """The runs can't be compared."""


class Middles(NamedTuple):
    """The middle between the best bid and ask, each from its time until the next one."""

    ts: NDArray[np.int64]
    price: FloatArray


@dataclass(frozen=True, kw_only=True)
class Move:
    """How the middle moved in the ``horizon_s`` seconds after a fill, on average.

    In basis points, weighted by the amount traded. Above zero it went the fill's way: up
    after buying, down after selling. ``fills`` is how many had a price that much later.
    """

    horizon_s: int
    bps: float | None
    fills: int


@dataclass(frozen=True, kw_only=True)
class FillQuality:
    """``orders`` counts every order sent, also those cancelled later.

    ``share_filled`` is the share of the units sent that traded. ``kept_bps`` is how much
    better than the middle the fills were at that moment.
    """

    orders: int
    orders_filled: int
    share_filled: float
    traded: float
    kept_bps: float | None
    moves: tuple[Move, ...]


@dataclass(frozen=True, kw_only=True)
class Row:
    """One run. ``gain`` is in USD, after fees, with what's still held at the last middle."""

    name: str
    quality: FillQuality
    gain: float


class Replay(NamedTuple):
    """``sent`` has the units of every order by its id. ``data_hash`` is None for made-up books."""

    trades: pl.DataFrame
    equity: pl.DataFrame
    sent: dict[int, float]
    middles: dict[str, Middles]
    data_hash: str | None


def compare(folders: Sequence[Path], *, data: Path | None = None) -> list[Row]:
    """The runs in these folders, in the same order.

    ``data`` is the folder of the recorded order books, if the runs used any.

    ``CompareError`` if one isn't on an order book, if they differ in anything but the way
    orders fill, or if a run doesn't come out the same again.
    """
    runs = [_book_run(folder) for folder in folders]
    configs = [config for config, _ in runs]
    for folder, config in zip(folders[1:], configs[1:], strict=True):
        if differences := _differences(configs[0], config):
            raise CompareError(
                f"{folder} and {folders[0]} differ in more than how orders fill: "
                + ", ".join(differences)
            )
    rows = []
    for folder, (config, data_hash) in zip(folders, runs, strict=True):
        again = replay(config, data)
        # The hash comes first: a change after the last fill can leave both tables alone and
        # still move the prices that fills are compared with.
        if again.data_hash != data_hash:
            raise CompareError(f"{folder} was run on other data than the data folder has now")
        saved = read_tables(folder)
        for name, now, then in (
            ("trades", again.trades, saved.trades),
            ("equity", again.equity, saved.equity),
        ):
            if not now.equals(then):
                raise CompareError(
                    f"running {folder} again gives other {name}: the code has changed, or a file "
                    "in the folder"
                )
        rows.append(
            Row(
                name=fills_name(config),
                quality=fill_quality(again.trades, again.sent, again.middles),
                gain=float(again.equity["equity"][-1]) - config.initial_cash
                if again.equity.height
                else 0.0,
            )
        )
    return rows


def replay(config: L2RunConfig, data: Path | None = None) -> Replay:
    """Do a run once more, and keep every order it sent and every price it saw.

    Always with the Python core: the other one gives the same tables.
    """
    handler = open_books(config, data)
    broker = _Recorder(
        BookBroker(config.execution, [handler.instrument(s) for s in handler.symbols()])
    )
    ledger = CashLedger(config.initial_cash)
    replay_books(
        handler,
        broker,
        ledger,
        build_l2_strategy(config),
        L2Book,
        step_us=config.step_ms * 1000,
        mark_us=config.mark_ms * 1000,
    )
    equity, trades, _ = ledger.tables()
    return Replay(
        trades,
        equity,
        broker.sent,
        _middles(open_books(config, data)),
        handler.data_hash if isinstance(handler, TardisBookHandler) else None,
    )


def fill_quality(
    trades: pl.DataFrame,
    sent: Mapping[int, float],
    middles: Mapping[str, Middles],
    *,
    horizons_s: Sequence[int] = HORIZONS_S,
) -> FillQuality:
    """Work out the numbers from a run's fills, its orders and the prices.

    A fill less than a horizon before the last price is left out of that average.
    """
    qty, price, middle = (
        trades[c].cast(pl.Float64).to_numpy() for c in ("qty", "price", "ref_price")
    )
    sign = np.where(trades["side"].to_numpy() == "buy", 1.0, -1.0)
    weight = qty * middle
    later = [_later(trades, middles, horizon * 1_000_000) for horizon in horizons_s]
    return FillQuality(
        orders=len(sent),
        orders_filled=trades["order_id"].n_unique(),
        share_filled=float(qty.sum()) / total if (total := sum(sent.values())) else 0.0,
        traded=float((qty * price).sum()),
        kept_bps=_average(sign * (middle - price) / middle, weight),
        moves=tuple(
            Move(
                horizon_s=horizon,
                bps=_average(sign * (after - middle) / middle, weight),
                fills=int(np.isfinite(after).sum()),
            )
            for horizon, after in zip(horizons_s, later, strict=True)
        ),
    )


def to_markdown(rows: Sequence[Row]) -> str:
    """A table with one column per run, to read in a terminal or put on a page."""

    def bps(value: float | None) -> str:
        return "none" if value is None else f"{value:.3f}"

    lines: list[tuple[str, list[str]]] = [
        ("Orders sent", [f"{r.quality.orders:,}" for r in rows]),
        ("Orders filled at least in part", [f"{r.quality.orders_filled:,}" for r in rows]),
        ("Share filled, of the units sent", [f"{r.quality.share_filled:.1%}" for r in rows]),
        ("Traded, USD", [f"{r.quality.traded:,.2f}" for r in rows]),
        ("Gain, USD", [f"{r.gain:,.2f}" for r in rows]),
        ("Better than the middle when filled, bps", [bps(r.quality.kept_bps) for r in rows]),
    ]
    for i, move in enumerate(rows[0].quality.moves):
        lines.append(
            (
                f"Price move after {move.horizon_s} s, bps",
                [bps(r.quality.moves[i].bps) for r in rows],
            )
        )
    head = ["", *(r.name for r in rows)]
    return "\n".join(
        "| " + " | ".join(cells) + " |"
        for cells in (head, ["---"] * len(head), *([name, *values] for name, values in lines))
    )


def fills_name(config: L2RunConfig) -> str:
    """How a run's orders fill, in a few words."""
    fills = config.execution.fills
    if not isinstance(fills, QueueFills):
        return "Nobody ahead"
    if fills.cancels_ahead == "proportional":
        return "Queue, cancellations in proportion"
    return f"Queue, {fills.cancels_ahead:.0%} of cancellations ahead"


class _Recorder:
    """A broker that also writes down every order it is sent."""

    def __init__(self, broker: L2Broker) -> None:
        self._broker = broker
        self.sent: dict[int, float] = {}

    def submit(self, order: OrderEvent) -> None:
        self._broker.submit(order)
        self.sent[order.order_id] = order.qty

    def cancel(self, order_id: int, ts: int) -> bool:
        return self._broker.cancel(order_id, ts)

    def on_event(self, event: L2Event, book: BookView) -> list[FillEvent]:
        return self._broker.on_event(event, book)


def _middles(handler: L2Handler) -> dict[str, Middles]:
    """Every change of the middle. A side that's empty changes nothing."""
    books = {symbol: L2Book() for symbol in handler.symbols()}
    found: dict[str, tuple[list[int], list[float]]] = {symbol: ([], []) for symbol in books}
    while (event := handler.next_event()) is not None:
        if isinstance(event, TradePrint):
            continue
        book = books[event.symbol]
        book.apply(event)
        bid, ask = book.best("bid"), book.best("ask")
        if bid is None or ask is None:
            continue
        price = handler.instrument(event.symbol).price
        times, prices = found[event.symbol]
        times.append(event.ts)
        prices.append((price(bid[0]) + price(ask[0])) / 2)
    return {symbol: Middles(np.array(ts), np.array(price)) for symbol, (ts, price) in found.items()}


def _later(trades: pl.DataFrame, middles: Mapping[str, Middles], wait_us: int) -> FloatArray:
    """The middle ``wait_us`` after each fill. NaN after the last known one."""
    after = np.full(trades.height, np.nan)
    symbols, wanted = trades["symbol"].to_numpy(), trades["exec_ts"].to_numpy() + wait_us
    for symbol, (ts, price) in middles.items():
        mine = np.flatnonzero((symbols == symbol) & (wanted <= (ts[-1] if len(ts) else -1)))
        after[mine] = price[np.searchsorted(ts, wanted[mine], side="right") - 1]
    return after


def _average(values: FloatArray, weight: FloatArray) -> float | None:
    """In basis points, without the values that aren't known."""
    known = np.isfinite(values)
    if not known.any():
        return None
    return float(np.average(values[known], weights=weight[known])) * 10_000


def _book_run(folder: Path) -> tuple[L2RunConfig, str | None]:
    """The settings of a run, and the hash of the recorded data it read."""
    refusal = CompareError(f"{folder} isn't a run on an order book")
    if (folder / STUDY_FILE).exists():  # A study's manifest isn't a run's.
        raise refusal
    manifest = read_manifest(folder / MANIFEST)
    if not isinstance(manifest.config, L2RunConfig):
        raise refusal
    return manifest.config, manifest.data_manifest_hash


def _differences(one: L2RunConfig, other: L2RunConfig) -> list[str]:
    """The settings that differ, apart from ``execution.fills``.

    ``core`` doesn't count: both cores give the same tables.
    """

    def flat(value: object, name: str = "") -> dict[str, object]:
        if not isinstance(value, dict):
            return {name: value}
        found: dict[str, object] = {}
        for key, inner in value.items():
            found |= flat(inner, f"{name}.{key}" if name else str(key))
        return found

    a, b = (flat(c.model_dump(mode="json")) for c in (one, other))
    names = [n for n in a | b if n != "core" and not n.startswith("execution.fills.")]
    return [n for n in names if a.get(n) != b.get(n)]
