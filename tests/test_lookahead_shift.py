"""Move the strategy's data by one bar, and the result has to notice.

A strategy that gains nothing from seeing tomorrow's bar has probably seen it already.
"""

import datetime as dt
from bisect import bisect_right
from collections.abc import Sequence

import polars as pl
import pytest

from evbt.config import CostConfig, TsmomConfig
from evbt.data.handler import BarHandler
from evbt.engine import replay
from evbt.execution.bar_broker import BarBroker
from evbt.ledger import CashLedger
from evbt.strategy.tsmom import TimeSeriesMomentum
from evbt.synth import synth_bars


class ShiftedHandler(BarHandler):
    """Shows a history that ends ``shift`` bars after the right one, or before it."""

    def __init__(self, bars: pl.DataFrame, shift: int) -> None:
        super().__init__(bars)
        self._shift = shift

    def history(self, symbol: str, fields: Sequence[str], n: int, asof: int) -> pl.DataFrame:
        everything = self._bars[symbol]
        end = bisect_right(self._closes[symbol], asof) + self._shift
        end = min(max(end, 0), everything.height)
        start = max(0, end - n)
        return everything.slice(start, end - start).select(fields)

    def universe(self, asof: int) -> tuple[str, ...]:
        there = super().universe(asof)
        return tuple(s for s in there if self.history(s, ["close"], 1, asof).height)


def yearly_sharpe(bars: pl.DataFrame, shift: int) -> tuple[float, pl.DataFrame]:
    """The Sharpe ratio and the trades of a fast momentum strategy without costs."""
    config = TsmomConfig(name="tsmom", lookback=5, vol_window=20, rebalance_every=1)
    ledger = CashLedger(1_000_000)
    replay(
        ShiftedHandler(bars, shift),
        BarBroker(CostConfig()),
        ledger,
        TimeSeriesMomentum(config, bars_per_year=365),
    )
    equity, trades, _ = ledger.tables()
    returns = equity["equity"].cast(pl.Float64).pct_change().drop_nulls()
    mean, deviation = returns.mean(), returns.std()
    assert isinstance(mean, float)
    assert isinstance(deviation, float)
    return mean / deviation * 365**0.5, trades


@pytest.mark.parametrize("seed", range(5))
def test_one_bar_late_changes_the_result_and_one_bar_early_makes_it_clearly_better(
    seed: int,
) -> None:
    bars = synth_bars(["A", "B"], dt.date(2016, 1, 1), 500, seed, trend=1.0)
    right, trades = yearly_sharpe(bars, 0)
    _, late_trades = yearly_sharpe(bars, -1)
    early, _ = yearly_sharpe(bars, 1)
    assert not late_trades.equals(trades)
    assert early > right + 2, "seeing tomorrow's close is worth a lot"
