"""Choose settings on the past, judge them on what came next, and repeat.

Each window has a train part and, right after it, a test part. Every setting of the grid
runs on the train part, the one with the best Sharpe ratio is kept, and only that one
runs on the test part. The test parts together are the result of the study: they are the
only prices that no setting was chosen on.
"""

import datetime as dt
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import count

import polars as pl

from evbt.config import CostConfig, RunConfig, Setting, WalkForwardConfig, WindowsConfig
from evbt.engine import RunResult, run_backtest
from evbt.eval.metrics import bar_returns, drawdowns, sharpe_per_bar
from evbt.protocols import DataHandler
from evbt.schemas import EQUITY, TRADES
from evbt.synth import day_start

type HandlerFactory = Callable[[], DataHandler]
"""Gives a fresh handler over the same prices each time. A handler serves one run."""

TRAIN = pl.Schema({"window": pl.Int64, "setting": pl.String, "sharpe_per_bar": pl.Float64})
"""One row per window and grid setting, on the train part. No Sharpe if it never traded."""

TRIALS = pl.Schema({"setting": pl.String, "sharpe_per_bar": pl.Float64})
"""One row per grid setting, over the whole test period."""

WINDOWS = pl.Schema(
    {
        "window": pl.Int64,
        "train_start": pl.Int64,
        "test_start": pl.Int64,
        "test_end": pl.Int64,
        "setting": pl.String,
        "train_sharpe": pl.Float64,
        "test_sharpe": pl.Float64,
        "test_return": pl.Float64,
        "test_max_drawdown": pl.Float64,
    }
)
"""One row per window, with the setting that was chosen. Sharpes are yearly. The test
numbers are empty for windows after the account was ruined."""


class WindowError(ValueError):
    """The prices don't cover even one train part and the start of a test part."""


@dataclass(frozen=True, kw_only=True)
class Window:
    """One step of the study. A part has the bars from its start up to its end.

    Times are in microseconds since 1970. The test part starts where the train part ends.
    """

    train_start: int
    test_start: int
    test_end: int


@dataclass(frozen=True, kw_only=True)
class Joined:
    """The test parts one after the other, as if it had been a single account.

    ``equity`` and ``trades`` have the columns of a run's tables. ``parts`` has the tables
    of each window by itself, its closing trades included.
    """

    equity: pl.DataFrame
    trades: pl.DataFrame
    parts: tuple[tuple[pl.DataFrame, pl.DataFrame], ...]


@dataclass(frozen=True, kw_only=True)
class WalkForward:
    """Everything the study produced.

    ``train`` has one row per window and setting, ``trials`` one per setting over the
    whole test period, and ``summary`` one per window.
    """

    windows: tuple[Window, ...]
    chosen: tuple[Setting, ...]
    joined: Joined
    train: pl.DataFrame
    trials: pl.DataFrame
    summary: pl.DataFrame


def walk_forward(config: WalkForwardConfig, make_handler: HandlerFactory) -> WalkForward:
    """Run the study. ``WindowError`` if there are too few prices for one window.

    ``ValueError`` if closing a window could take several days, see ``check_closing``.
    """
    check_closing(config.run.costs)
    windows = make_windows(config.windows, *_span(make_handler()))
    settings = config.grid.settings()
    train = _train(config, settings, windows, make_handler)
    chosen = tuple(
        settings[choose(train.filter(pl.col("window") == i)["sharpe_per_bar"].to_list())]
        for i in range(1, len(windows) + 1)
    )
    joined = run_tests(config.run_for, windows, chosen, make_handler)
    return WalkForward(
        windows=windows,
        chosen=chosen,
        joined=joined,
        train=train,
        trials=_trials(config, settings, windows, make_handler),
        summary=_summary(config, windows, chosen, train, joined),
    )


def check_closing(costs: CostConfig) -> None:
    """``ValueError`` if an order can be made to wait, by a delay or a size limit.

    A window would then be closed over several days, and the next one would start with
    money that is only known at the end of them.
    """
    if costs.delay_bars:
        raise ValueError("a walk-forward has to close its windows at once: set delay_bars to 0")
    if costs.max_participation is not None:
        raise ValueError(
            "a walk-forward has to close its windows at once: set max_participation to null"
        )


def make_windows(config: WindowsConfig, first: int, last: int) -> tuple[Window, ...]:
    """The windows between the open of the first bar and the close of the last.

    Test parts follow each other without a gap. The last one is cut short where the
    prices end, so that no price goes unused.
    """
    start = config.start or _day(first)
    end = last if config.end is None else min(last, day_start(config.end))
    windows = []
    for i in count():
        # Every date counts from the study's start. Counting from the window's own would
        # move it by a day after a 29 February, and two test parts could overlap.
        years = i * config.step_years
        tested = years + config.train_years
        test_start = day_start(_add_years(start, tested))
        if test_start >= end:
            break
        windows.append(
            Window(
                train_start=day_start(_add_years(start, years)),
                test_start=test_start,
                test_end=min(day_start(_add_years(start, tested + config.test_years)), end),
            )
        )
    if not windows:
        raise WindowError(
            f"no window fits: prices from {start} to {_day(end)} don't reach past "
            f"a train part of {config.train_years} years"
        )
    return tuple(windows)


def choose(sharpes: Sequence[float | None]) -> int:
    """The place of the best Sharpe. The first one wins a tie; None is worse than any number."""
    return max(
        range(len(sharpes)),
        key=lambda i: -math.inf if (sharpe := sharpes[i]) is None else sharpe,
    )


def run_tests(
    config_for: Callable[[Mapping[str, bool | int | float | str]], RunConfig],
    windows: Sequence[Window],
    chosen: Sequence[Setting],
    make_handler: HandlerFactory,
) -> Joined:
    """Run each window's chosen setting on its test part and join the results.

    A window starts with the money the one before it ended with. What it still holds at
    its end is sold at the next open, and that belongs to the first day of the next
    window: a run can't trade on its first day, so no day is counted twice or left out.
    An asset without a bar on that day is sold on its next one, and that still counts on
    the first day. An account with nothing left stops there.
    """
    parts = []
    cash = config_for(chosen[0]).initial_cash
    for window, setting in zip(windows, chosen, strict=True):
        config = config_for(setting).model_copy(update={"initial_cash": cash})
        result = run_backtest(
            config,
            make_handler(),
            start=window.test_start,
            end=window.test_end,
            close_out=True,
        )
        equity = _until_closed(result, window.test_end)
        parts.append((equity, result.trades))
        if equity.height:
            cash = float(equity["equity"][-1])
        if cash <= 0:
            break
    return Joined(
        equity=_join_equity(parts, windows), trades=_join_trades(parts), parts=tuple(parts)
    )


def _train(
    config: WalkForwardConfig,
    settings: Sequence[Setting],
    windows: Sequence[Window],
    make_handler: HandlerFactory,
) -> pl.DataFrame:
    rows = []
    for i, window in enumerate(windows, start=1):
        for setting in settings:
            # Not closed out: that would read the first price of the test part.
            result = run_backtest(
                config.run_for(setting),
                make_handler(),
                start=window.train_start,
                end=window.test_start,
            )
            rows.append((i, setting_text(setting), sharpe_per_bar(bar_returns(result.equity))))
    return pl.DataFrame(rows, schema=TRAIN, orient="row")


def _trials(
    config: WalkForwardConfig,
    settings: Sequence[Setting],
    windows: Sequence[Window],
    make_handler: HandlerFactory,
) -> pl.DataFrame:
    """Every setting over the whole test period, for the spread between them.

    A setting that never traded has no Sharpe. It earned nothing, so it counts as 0.
    """
    rows = []
    for setting in settings:
        result = run_backtest(
            config.run_for(setting),
            make_handler(),
            start=windows[0].test_start,
            end=windows[-1].test_end,
        )
        rows.append((setting_text(setting), sharpe_per_bar(bar_returns(result.equity)) or 0.0))
    return pl.DataFrame(rows, schema=TRIALS, orient="row")


def _summary(
    config: WalkForwardConfig,
    windows: Sequence[Window],
    chosen: Sequence[Setting],
    train: pl.DataFrame,
    joined: Joined,
) -> pl.DataFrame:
    yearly = math.sqrt(config.run.bars_per_year)
    rows = []
    for i, (window, setting) in enumerate(zip(windows, chosen, strict=True), start=1):
        text = setting_text(setting)
        before = train.filter(pl.col("window") == i, pl.col("setting") == text)["sharpe_per_bar"]
        returns = bar_returns(joined.parts[i - 1][0]) if i <= len(joined.parts) else None
        after = None if returns is None else sharpe_per_bar(returns)
        rows.append(
            {
                "window": i,
                "train_start": window.train_start,
                "test_start": window.test_start,
                "test_end": window.test_end,
                "setting": text,
                "train_sharpe": None if before[0] is None else before[0] * yearly,
                "test_sharpe": None if after is None else after * yearly,
                "test_return": None if returns is None else float((1 + returns).prod()) - 1,
                "test_max_drawdown": None
                if returns is None or not len(returns)
                else float(drawdowns(joined.parts[i - 1][0]).max()),
            }
        )
    return pl.DataFrame(rows, schema=WINDOWS)


def setting_text(setting: Mapping[str, bool | int | float | str]) -> str:
    """A setting as text that is the same every time: JSON with sorted names."""
    return json.dumps(dict(setting), sort_keys=True)


def _until_closed(result: RunResult, end: int) -> pl.DataFrame:
    """The equity table without the rows after the last closing trade.

    An asset whose prices have stopped can't be sold, and the run then reads on to the
    last bar. Those rows belong to later windows.
    """
    last = max(end, result.trades["ts"].max() or end)
    return result.equity.filter(pl.col("ts") <= last)


def _join_equity(
    parts: Sequence[tuple[pl.DataFrame, pl.DataFrame]], windows: Sequence[Window]
) -> pl.DataFrame:
    spent = ("traded_notional", "fees")
    tables = [pl.DataFrame(schema=EQUITY)]
    closing = pl.DataFrame(schema=EQUITY)
    for (equity, _), window in zip(parts, windows, strict=False):
        table = equity.filter(pl.col("ts") <= window.test_end)
        if table.height and closing.height:
            # The first row is the money that's left after closing. Only what was traded
            # and paid to get there is missing from it.
            first = pl.int_range(pl.len()) == 0
            table = table.with_columns(
                pl.when(first).then(pl.col(c) + closing[c].sum()).otherwise(pl.col(c)).alias(c)
                for c in spent
            ).cast(dict(EQUITY))  # type: ignore[arg-type]
            closing = closing.clear()
        tables.append(table)
        closing = pl.concat([closing, equity.filter(pl.col("ts") > window.test_end)])
    return pl.concat([*tables, closing])


def _join_trades(parts: Sequence[tuple[pl.DataFrame, pl.DataFrame]]) -> pl.DataFrame:
    tables = [pl.DataFrame(schema=TRADES)]
    fills = orders = 0
    for _, trades in parts:
        tables.append(trades.with_columns(pl.col("fill_id") + fills, pl.col("order_id") + orders))
        if trades.height:
            fills = int(tables[-1]["fill_id"][-1])
            orders = int(tables[-1]["order_id"].max())  # type: ignore[arg-type]
    return pl.concat(tables)


def _span(handler: DataHandler) -> tuple[int, int]:
    """The open of the first bar and the close of the last."""
    event = handler.next_event()
    if event is None:
        raise WindowError("there are no prices")
    first, last = event.bar.ts_open, event.ts
    while (event := handler.next_event()) is not None:
        first, last = min(first, event.bar.ts_open), event.ts
    return first, last


def _day(ts: int) -> dt.date:
    return dt.datetime.fromtimestamp(ts // 1_000_000, tz=dt.UTC).date()


def _add_years(day: dt.date, years: int) -> dt.date:
    """The same day some years on. 29 February becomes 1 March where there is none."""
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return dt.date(day.year + years, 3, 1)
