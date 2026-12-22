"""The smallest class that fits each interface. mypy checks these in CI."""

from collections.abc import Mapping, Sequence
from decimal import Decimal

import polars as pl
import pytest

from evbt import schemas
from evbt.config import RunConfig, SynthData, TsmomConfig
from evbt.engine import run_backtest
from evbt.events import FillEvent, MarketEvent, OrderEvent, OrderKind, Side
from evbt.protocols import (
    Broker,
    Context,
    DataHandler,
    Ledger,
    LedgerSnapshot,
    Strategy,
)


class SmallHandler:
    @property
    def now(self) -> int | None:
        return None

    def symbols(self) -> tuple[str, ...]:
        return ("A",)

    def peek_ts(self) -> int | None:
        return None

    def next_event(self) -> MarketEvent | None:
        return None

    def history(self, symbol: str, fields: Sequence[str], n: int, asof: int) -> pl.DataFrame:
        return pl.DataFrame(schema={name: schemas.BARS[name] for name in fields})

    def universe(self, asof: int) -> tuple[str, ...]:
        return ()


class SmallBroker:
    def submit(self, order: OrderEvent) -> None:
        pass

    def cancel(self, order_id: int) -> bool:
        return False

    def on_market_event(self, event: MarketEvent) -> list[FillEvent]:
        return []


class SmallLedger:
    def apply_fill(self, fill: FillEvent) -> None:
        pass

    def mark(self, ts: int, prices: Mapping[str, float]) -> None:
        pass

    def snapshot(self) -> LedgerSnapshot:
        return LedgerSnapshot(ts=None, cash=Decimal(1), equity=Decimal(1), positions={})

    def tables(self) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        return (
            pl.DataFrame(schema=schemas.EQUITY),
            pl.DataFrame(schema=schemas.TRADES),
            pl.DataFrame(schema=schemas.LEDGER),
        )


class SmallContext:
    @property
    def now(self) -> int:
        return 0

    @property
    def equity(self) -> float:
        return 1.0

    @property
    def positions(self) -> Mapping[str, float]:
        return {}

    def universe(self) -> tuple[str, ...]:
        return ()

    def history(
        self, symbol: str, fields: Sequence[str], n: int, asof: int | None = None
    ) -> pl.DataFrame:
        return pl.DataFrame()

    def submit_order(
        self,
        symbol: str,
        side: Side,
        qty: float,
        kind: OrderKind = "market",
        limit_price: float | None = None,
    ) -> int:
        return 1

    def signal(self, symbol: str, target_weight: float) -> None:
        pass


class SmallStrategy:
    def on_bar(self, ctx: Context) -> None:
        pass

    def on_fill(self, ctx: Context, fill: FillEvent) -> None:
        pass


HANDLER: DataHandler = SmallHandler()
BROKER: Broker = SmallBroker()
LEDGER: Ledger = SmallLedger()
CONTEXT: Context = SmallContext()
STRATEGY: Strategy = SmallStrategy()


def test_run_backtest_is_not_written_yet() -> None:
    config = RunConfig.model_validate(
        {
            "data": SynthData(kind="synth", symbols=("A",), start="2020-01-01", days=10),
            "strategy": TsmomConfig(name="tsmom", lookback=5),
        }
    )
    with pytest.raises(NotImplementedError):
        run_backtest(config, HANDLER, start=0, end=1)
