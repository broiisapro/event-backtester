"""How much money a strategy can hold before its own trades eat what it earns.

A large order moves the price against itself. The capacity is the account at which all
costs together, this one included, have taken half of the Sharpe ratio before any costs.

It is worked out from a finished study. Its trades stay as they are, as shares of the
account, and only their size in dollars follows the account asked about. That account is
taken to stay the same size throughout. In the study it grows and shrinks, but then no
single size would be the answer.
"""

import math
from collections.abc import Callable
from typing import Protocol

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from evbt.eval.metrics import bar_returns, sharpe_per_bar

type Floats = NDArray[np.float64]
type Past = Callable[[str, int], tuple[float, float]]
"""For a symbol and the moment an order was sent: the average volume of a day in USD and the
volatility of one day, both from days that had ended by then."""

CURVE_STEPS = 6
"""Points of the curve for every tenfold of the account."""


class Impact(Protocol):
    """How far an order moves the price against itself, as a share of the price."""

    def __call__(
        self, order_usd: float, /, *, daily_volume_usd: float, daily_volatility: float, y: float
    ) -> float: ...


class Point(BaseModel):
    """The yearly Sharpe ratio after all costs, for an account of this size in USD."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    account: float
    sharpe: float


class Capacity(BaseModel):
    """``account`` is the capacity in USD. If there is none, ``reason`` says why.

    The Sharpe ratios are per year: ``gross_sharpe`` before any costs, and
    ``other_costs_sharpe`` after all costs but the order's own effect on the price.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    account: float | None
    reason: str | None
    gross_sharpe: float | None
    other_costs_sharpe: float | None
    curve: tuple[Point, ...] = ()


def estimate(
    equity: pl.DataFrame,
    trades: pl.DataFrame,
    *,
    y: float,
    past: Past,
    impact: Impact,
    bars_per_year: float,
) -> Capacity:
    """Find the capacity by search. ``y`` is the strength of the impact.

    ``past`` and ``impact`` raise ``ValueError`` for an order whose market isn't known, and
    that ends the estimate: leaving such an order out would make it look free.
    """
    yearly = math.sqrt(bars_per_year)
    net = bar_returns(equity)
    paid, at_one_dollar = _costs(equity, trades, len(net), y, past, impact)
    gross = net + paid

    def sharpe(root: float) -> float:
        """At an account of ``root`` squared. The impact grows with the root of the size."""
        return sharpe_per_bar(net - root * at_one_dollar) or 0.0

    before, after = sharpe_per_bar(gross), sharpe(0.0)

    def none(reason: str) -> Capacity:
        return Capacity(
            account=None,
            reason=reason,
            gross_sharpe=None if before is None else before * yearly,
            other_costs_sharpe=None if before is None else after * yearly,
        )

    if not trades.height:
        return none("the strategy never traded")
    if before is None or before <= 0:
        return none("the strategy made nothing before costs")
    if after <= before / 2:
        return none("the other costs alone take half of the Sharpe ratio or more")

    # At the upper end the costs have taken the whole mean, so the answer lies in between.
    low, high = 0.0, float(net.mean() / at_one_dollar.mean())
    while high - low > 1e-12 * high:
        middle = (low + high) / 2
        if middle in (low, high):
            break
        if sharpe(middle) > before / 2:
            low = middle
        else:
            high = middle
    account = low**2
    steps = range(-3 * CURVE_STEPS, CURVE_STEPS + 1)
    sizes = [account * 10 ** (step / CURVE_STEPS) for step in steps]
    return Capacity(
        account=account,
        reason=None,
        gross_sharpe=before * yearly,
        other_costs_sharpe=after * yearly,
        curve=tuple(Point(account=a, sharpe=sharpe(math.sqrt(a)) * yearly) for a in sizes),
    )


def _costs(
    equity: pl.DataFrame, trades: pl.DataFrame, n: int, y: float, past: Past, impact: Impact
) -> tuple[Floats, Floats]:
    """What trading took from each return: as paid, and by impact at an account of 1 USD.

    Both are shares of the account before the return.
    """
    paid, moved = np.zeros(n), np.zeros(n)
    qty, price, ref, fee = (
        pl.col(c).cast(pl.Float64) for c in ("qty", "price", "ref_price", "fee")
    )
    sign = pl.when(pl.col("side") == "buy").then(1.0).otherwise(-1.0)
    # An order filled in parts moves the price as one.
    orders = trades.group_by("order_id", "ts", maintain_order=True).agg(
        pl.col("symbol", "order_ts").first(),
        size=(qty * ref).sum(),
        cost=(sign * (price - ref) * qty + fee).sum(),
    )
    times = equity["ts"].to_numpy()
    values = equity["equity"].cast(pl.Float64).to_numpy()
    rows = np.searchsorted(times, orders["ts"].to_numpy()) - 1
    for row, symbol, sent, size, cost in zip(
        rows, *(orders[c] for c in ("symbol", "order_ts", "size", "cost")), strict=True
    ):
        # Nothing is traded before the first return, and an empty account has none.
        if row < 0 or values[row] <= 0:
            continue
        share = size / values[row]
        volume, volatility = past(symbol, sent)
        paid[row] += cost / values[row]
        moved[row] += share * impact(
            share, daily_volume_usd=volume, daily_volatility=volatility, y=y
        )
    return paid, moved
