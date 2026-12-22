"""One run, from the first bar to the last."""

import msgspec
import polars as pl

from evbt.config import RunConfig
from evbt.events import OrderEvent
from evbt.protocols import DataHandler


class OpenOrder(msgspec.Struct, frozen=True, kw_only=True):
    """An order that was still waiting when the run ended. ``remaining`` is in units."""

    order: OrderEvent
    remaining: float


class RunResult(msgspec.Struct, frozen=True, kw_only=True):
    """What a run leaves behind: the three tables in ``schemas``, and the config's hash.

    ``open_orders`` are the orders that never filled, or only in part, by order id.
    """

    equity: pl.DataFrame
    trades: pl.DataFrame
    ledger: pl.DataFrame
    config_hash: str
    open_orders: tuple[OpenOrder, ...] = ()


def run_backtest(
    config: RunConfig,
    handler: DataHandler,
    *,
    start: int | None = None,
    end: int | None = None,
) -> RunResult:
    """Run the config's strategy over the handler's bars.

    A bar is in the run if ``ts_open >= start`` and ``ts_close <= end``, so runs that
    share a boundary share no bar. None means no limit. Bars before ``start`` can be
    read through ``history``, but nothing is decided, traded or valued on them. Bars
    after ``end`` are never read.

    The handler must be fresh: ``ValueError`` if it has already handed out a bar.
    """
    raise NotImplementedError
