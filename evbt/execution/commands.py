"""The ``evbt bench`` command: how fast the two versions of the order book are."""

import datetime as dt
import platform
import time
from collections.abc import Callable
from typing import Annotated, cast, get_args

import typer

import evbt
from evbt.config import L2RunConfig, ObiConfig, SynthBookData
from evbt.engine_l2 import replay_books
from evbt.events import BookSide, Instrument, L2Event, OrderEvent, Side, TradePrint
from evbt.execution.cores import Core, book_parts
from evbt.ledger import CashLedger
from evbt.strategy.build import build_l2_strategy
from evbt.synth import SynthBookHandler, day_start, synth_book

_ORDER_EVERY = 40
"""Messages between two pairs of new orders in the test with orders."""

_QUOTES: tuple[tuple[Side, BookSide], ...] = (("buy", "bid"), ("sell", "ask"))
"""An order to buy waits with the bids, and one to sell with the asks."""


def register(app: typer.Typer) -> None:
    app.command("bench")(_bench)


def _bench(
    core: Annotated[
        str, typer.Option(help="What to time: python, cpp, or both with a comma between.")
    ] = "cpp,python",
    messages: Annotated[int, typer.Option(min=1000, help="About how many messages.")] = 300_000,
    repeats: Annotated[int, typer.Option(min=1, help="The fastest of this many counts.")] = 5,
) -> None:
    """Time the order book and its broker on a made-up stream, in messages per second."""
    names = [name.strip() for name in core.split(",")]
    if unknown := [name for name in names if name not in get_args(Core)]:
        typer.echo(f"Error: --core takes python and cpp, not {unknown[0]!r}", err=True)
        raise typer.Exit(2)
    cores = cast(list[Core], list(dict.fromkeys(names)))
    if "cpp" in cores:
        try:
            evbt.compiled_part()
        except evbt.CompiledPartMissing as error:
            typer.echo(f"Error: {error}", err=True)
            raise typer.Exit(2) from error

    config = L2RunConfig(
        mode="book",
        data=SynthBookData(
            kind="synth_book",
            symbol="SYN-A",
            date=dt.date(2024, 1, 1),
            seconds=max(1, messages // 80),
            messages_per_second=80,
        ),
        strategy=ObiConfig(name="obi", size=0.1),
    )
    assert isinstance(config.data, SynthBookData)
    data = config.data
    coin = Instrument(symbol=data.symbol, tick_size=data.tick_size, lot_size=data.lot_size)
    events = synth_book(
        coin,
        day_start(data.date),
        data.seconds,
        config.seed,
        messages_per_second=data.messages_per_second,
    )
    tests: list[tuple[str, Callable[[Core], float]]] = [
        ("Book and broker, no orders", lambda one: _parts(one, config, coin, events, False)),
        ("Book and broker, 2 orders waiting", lambda one: _parts(one, config, coin, events, True)),
        ("Whole run, one decision a second", lambda one: _run(one, config, coin, events)),
    ]
    typer.echo(
        f"{len(events):,} made-up messages, fastest of {repeats}, {platform.system()} "
        f"{platform.machine()}, Python {platform.python_version()}. Messages per second:"
    )
    typer.echo(f"{'':36}" + "".join(f"{one:>12}" for one in cores))
    for title, measure in tests:
        # In turns, so that a slow moment of the computer doesn't fall on one of them.
        times: dict[Core, list[float]] = {one: [] for one in cores}
        for _ in range(repeats):
            for one in cores:
                times[one].append(measure(one))
        speeds = {one: len(events) / min(times[one]) for one in cores}
        line = f"{title:36}" + "".join(f"{speeds[one]:12,.0f}" for one in cores)
        if len(cores) == 2:
            line += f"   cpp is {speeds['cpp'] / speeds['python']:.1f} times as fast"
        typer.echo(line)


def _parts(
    core: Core, config: L2RunConfig, coin: Instrument, events: list[L2Event], orders: bool
) -> float:
    """Seconds for the broker and the book alone."""
    broker, new_book = book_parts(core, config.execution, [coin])
    book = new_book()
    next_id = 1
    start = time.perf_counter()
    for i, event in enumerate(events):
        broker.on_event(event, book)
        if not isinstance(event, TradePrint):
            book.apply(event)
        if orders and i % _ORDER_EVERY == 0:
            for old in (next_id - 2, next_id - 1):
                broker.cancel(old, event.ts)
            for side, own in _QUOTES:
                best = book.best(own)
                if best is not None:
                    price = coin.price(best[0])
                    broker.submit(
                        OrderEvent(
                            ts=event.ts,
                            order_id=next_id,
                            symbol=coin.symbol,
                            side=side,
                            qty=0.1,
                            kind="limit",
                            limit_price=price,
                        )
                    )
                next_id += 1
    return time.perf_counter() - start


def _run(core: Core, config: L2RunConfig, coin: Instrument, events: list[L2Event]) -> float:
    """Seconds for a run with a strategy and an account, without making the stream."""
    broker, new_book = book_parts(core, config.execution, [coin])
    handler = SynthBookHandler(coin, events)
    ledger = CashLedger(config.initial_cash)
    strategy = build_l2_strategy(config)
    start = time.perf_counter()
    replay_books(handler, broker, ledger, strategy, new_book)
    return time.perf_counter() - start
