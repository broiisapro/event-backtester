"""What a run's tables say about it: growth, risk, trading, and how sure to be.

Returns are per bar, from one row of the equity table to the next. The first row is the
starting cash, because nothing can fill before it. Yearly figures use ``bars_per_year``
from the config. The Sharpe ratio is over zero: nothing is subtracted for interest.

A number that can't be worked out is None, never 0 or infinity.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import ndtri

from evbt.schemas import EQUITY, TRADES, check_table

type Interval = tuple[float, float]
type Floats = NDArray[np.float64]

DAY = 86_400_000_000
"""Microseconds."""

MIN_RETURNS_FOR_INTERVAL = 30
"""Both intervals rest on large samples. Below this they look far surer than they are."""

FLAT = 1e-12
"""Returns that vary less than this are rounding, and a Sharpe from them means nothing."""


@dataclass(frozen=True, kw_only=True)
class Metrics:
    """One run in numbers. Shares are fractions, so 0.1 is 10 %. Intervals are 95 %."""

    n_returns: int
    total_return: float | None
    cagr: float | None
    """Yearly growth that compounds to ``total_return``."""
    volatility: float | None
    """Yearly standard deviation of the returns."""
    sharpe: float | None
    """Yearly."""
    sharpe_per_bar: float | None
    """What the deflated Sharpe ratio needs."""
    sharpe_lo: Interval | None
    """Yearly, from Lo's formula, which assumes returns that don't depend on each other."""
    sharpe_bootstrap: Interval | None
    """Yearly, from resampled blocks of returns, which keeps short-term dependence."""
    max_drawdown: float | None
    """Largest fall from an earlier high, as a share of that high."""
    turnover: float | None
    """Traded amount per year, buys plus sells, as a multiple of equity."""
    gross_exposure: float | None
    """Average of longs plus shorts, as a share of equity."""
    net_exposure: float | None
    """Average of longs minus shorts, as a share of equity."""
    round_trips: int
    """Positions that were opened and fully closed."""
    hit_rate: float | None
    """Share of round trips that made money after fees."""
    holding_days: float | None
    """Average length of a round trip."""
    went_broke: bool
    """Equity reached zero or less. From there on the account counts as closed."""


def compute_metrics(
    equity: pl.DataFrame, trades: pl.DataFrame, *, bars_per_year: float, seed: int
) -> Metrics:
    """Every metric of one run, from its equity and trades tables.

    ``seed`` is for the bootstrap. Raises ``SchemaError`` for a table that doesn't fit.
    """
    check_table(equity, EQUITY)
    check_table(trades, TRADES)
    returns = bar_returns(equity)
    n = len(returns)
    total = float(np.prod(1 + returns)) - 1 if n else None
    sharpe = sharpe_per_bar(returns)
    yearly = math.sqrt(bars_per_year)

    lo = bootstrap = None
    if sharpe is not None and n >= MIN_RETURNS_FOR_INTERVAL:
        lo = _scaled(lo_interval(sharpe, n), yearly)
        bootstrap = _scaled(bootstrap_interval(returns, seed=seed), yearly)

    solvent = equity.filter(pl.col("equity") > 0).select(
        pl.col("traded_notional").cast(pl.Float64) / pl.col("equity").cast(pl.Float64),
        "gross_exposure",
        "net_exposure",
    )
    trips = round_trips(trades)
    return Metrics(
        n_returns=n,
        total_return=total,
        cagr=None if total is None else (1 + total) ** (bars_per_year / n) - 1,
        volatility=float(returns.std(ddof=1)) * yearly if n > 1 else None,
        sharpe=None if sharpe is None else sharpe * yearly,
        sharpe_per_bar=sharpe,
        sharpe_lo=lo,
        sharpe_bootstrap=bootstrap,
        max_drawdown=float(drawdowns(equity).max()) if n else None,
        turnover=float(solvent["traded_notional"].sum()) * bars_per_year / n if n else None,
        gross_exposure=_mean(solvent["gross_exposure"]),
        net_exposure=_mean(solvent["net_exposure"]),
        round_trips=trips.height,
        hit_rate=_mean((trips["pnl"] > 0).cast(pl.Float64)),
        holding_days=_mean(trips["days"]),
        went_broke=bool((equity["equity"] <= 0).any()),
    )


def bar_returns(equity: pl.DataFrame) -> Floats:
    """The return of each row over the one before it: one fewer than there are rows.

    They compound to the equity curve. An account that reaches zero or less has lost
    everything: that return is -1 and every later one is 0.
    """
    values = _equity_values(equity)
    if len(values) < 2:
        return np.empty(0, dtype=np.float64)
    before = values[:-1]
    return np.divide(values[1:], before, out=np.ones(len(before)), where=before > 0) - 1


def drawdowns(equity: pl.DataFrame) -> Floats:
    """How far each row is below the highest one so far, as a share of that high."""
    values = _equity_values(equity)
    if len(values) == 0:
        return values
    high = np.maximum.accumulate(values)
    return 1 - np.divide(values, high, out=np.zeros(len(values)), where=high > 0)


def sharpe_per_bar(returns: Floats) -> float | None:
    """Mean over standard deviation. None if there are under 2 returns or they don't vary."""
    if len(returns) < 2:
        return None
    spread = float(returns.std(ddof=1))
    return float(returns.mean()) / spread if spread > FLAT else None


def lo_interval(sharpe: float, n_returns: int) -> Interval:
    """The 95 % interval of a per-bar Sharpe from ``n_returns`` returns.

    Lo (2002), "The Statistics of Sharpe Ratios", Financial Analysts Journal 58(4),
    equations 9 and 10. It assumes returns that are independent and all alike.
    """
    reach = float(ndtri(0.975)) * math.sqrt((1 + sharpe**2 / 2) / n_returns)
    return sharpe - reach, sharpe + reach


def bootstrap_interval(
    returns: Floats, *, seed: int, resamples: int = 10_000, block: int | None = None
) -> Interval:
    """The 95 % interval of the per-bar Sharpe from resampling the returns in blocks.

    Each resample joins random blocks of neighbouring returns, going round from the last
    one to the first, until it is as long as the original. The interval holds the middle
    95 % of the resamples' Sharpes. ``block`` is the cube root of the number of returns
    unless given. A resample in which nothing happens counts as a Sharpe of 0.
    """
    n = len(returns)
    if n < 2:
        raise ValueError(f"a bootstrap needs at least 2 returns, got {n}")
    size = max(1, round(n ** (1 / 3))) if block is None else block
    if not 1 <= size <= n:
        raise ValueError(f"block must be from 1 to {n}, got {size}")

    # Sums over blocks are enough for a mean and a standard deviation, so no resample
    # is ever written out. Taking the mean off first keeps the squares exact.
    mean = float(returns.mean())
    centred = returns - mean
    blocks = math.ceil(n / size)
    starts = np.random.default_rng(seed).integers(0, n, size=(resamples, blocks))
    last = n - (blocks - 1) * size

    def total(values: Floats) -> Floats:
        whole, part = _window_sums(values, size), _window_sums(values, last)
        sums: Floats = whole[starts[:, :-1]].sum(axis=1) + part[starts[:, -1]]
        return sums

    means = total(centred) / n
    variances = (total(centred**2) - n * means**2) / (n - 1)
    spreads = np.sqrt(np.maximum(variances, 0.0))
    sharpes = np.divide(mean + means, spreads, out=np.zeros(resamples), where=spreads > FLAT)
    low, high = np.quantile(sharpes, [0.025, 0.975])
    return float(low), float(high)


def round_trips(trades: pl.DataFrame) -> pl.DataFrame:
    """Every position that was opened and fully closed, in the order they closed.

    Columns: ``symbol``, ``side`` (``long`` or ``short``), ``opened`` and ``closed``
    (when the first and last fill happened), ``pnl`` in USD after fees, and ``days``.
    Adding to a position or trimming it doesn't end the trip. A fill that crosses zero
    ends one and starts the next, and its fee is split by size.
    """
    rows = [trip for _, table in _by_symbol(trades) for trip in _trips_of(table)]
    schema = {
        "symbol": pl.String,
        "side": pl.String,
        "opened": pl.Int64,
        "closed": pl.Int64,
        "pnl": pl.Float64,
    }
    return (
        pl.DataFrame(rows, schema=schema, orient="row")
        .with_columns(((pl.col("closed") - pl.col("opened")) / DAY).alias("days"))
        .sort("closed", "symbol", maintain_order=True)
    )


def _by_symbol(trades: pl.DataFrame) -> Iterator[tuple[str, pl.DataFrame]]:
    for symbol in trades["symbol"].unique().sort():
        yield symbol, trades.filter(pl.col("symbol") == symbol)


def _trips_of(trades: pl.DataFrame) -> Iterator[tuple[str, str, int, int, float]]:
    position = cash = Decimal(0)
    opened = 0
    columns = trades.select("symbol", "side", "qty", "price", "fee", "exec_ts")
    for symbol, side, qty, price, fee, ts in columns.iter_rows():
        change = qty if side == "buy" else -qty
        if position == 0:
            opened = ts
        after = position + change
        if position * after < 0:
            closing = fee * abs(position) / qty
            cash += position * price - closing
            yield symbol, _side(position), opened, ts, float(cash)
            cash, opened = -after * price - (fee - closing), ts
        else:
            cash -= change * price + fee
            if after == 0:
                yield symbol, _side(position), opened, ts, float(cash)
                cash = Decimal(0)
        position = after


def _side(position: Decimal) -> str:
    return "long" if position > 0 else "short"


def _equity_values(equity: pl.DataFrame) -> Floats:
    """The equity column as floats, held at zero from the first time it gets there."""
    values = equity["equity"].cast(pl.Float64).to_numpy()
    broke = np.logical_or.accumulate(values <= 0) if len(values) else values.astype(bool)
    return np.where(broke, 0.0, values)


def _window_sums(values: Floats, size: int) -> Floats:
    """The sum of ``size`` neighbours from each place on, going round at the end."""
    sums = np.concatenate([[0.0], np.cumsum(np.concatenate([values, values[: size - 1]]))])
    result: Floats = sums[size:] - sums[:-size]
    return result


def _scaled(interval: Interval, factor: float) -> Interval:
    return interval[0] * factor, interval[1] * factor


def _mean(column: pl.Series) -> float | None:
    values = column.drop_nulls()
    return float(values.to_numpy().mean()) if len(values) else None
