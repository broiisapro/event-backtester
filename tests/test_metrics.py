"""Every number that describes a run, against sums done another way."""

import math
from decimal import Decimal

import numpy as np
import polars as pl
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from numpy.typing import NDArray

from evbt.eval.metrics import (
    bar_returns,
    bootstrap_interval,
    compute_metrics,
    drawdowns,
    lo_interval,
    round_trips,
)
from evbt.schemas import EQUITY, TRADES, SchemaError
from tests.support.fake_run import fake_run

DAY = 86_400_000_000


def equity_table(
    equity: list[float],
    *,
    traded: list[float] | None = None,
    gross: list[float | None] | None = None,
    net: list[float | None] | None = None,
) -> pl.DataFrame:
    n = len(equity)
    zeros = [0.0] * n
    return pl.DataFrame(
        {
            "ts": [DAY * (i + 1) for i in range(n)],
            "cash": equity,
            "positions_value": zeros,
            "equity": equity,
            "gross_exposure": zeros if gross is None else gross,
            "net_exposure": zeros if net is None else net,
            "traded_notional": zeros if traded is None else traded,
            "fees": zeros,
        },
        schema_overrides={"gross_exposure": pl.Float64, "net_exposure": pl.Float64},
    ).cast(dict(EQUITY))  # type: ignore[arg-type]


def trades_table(*fills: tuple[str, str, float, float, float, int]) -> pl.DataFrame:
    """Fills as (symbol, side, qty, price, fee, day)."""
    rows = [
        {
            "fill_id": i,
            "order_id": i,
            "symbol": symbol,
            "side": side,
            "qty": Decimal(str(qty)),
            "price": Decimal(str(price)),
            "ref_price": Decimal(str(price)),
            "fee": Decimal(str(fee)),
            "order_ts": day * DAY,
            "exec_ts": day * DAY,
            "ts": (day + 1) * DAY,
        }
        for i, (symbol, side, qty, price, fee, day) in enumerate(fills, start=1)
    ]
    return pl.DataFrame(rows, schema=TRADES)


def curve(returns: NDArray[np.float64], start: float = 1_000_000.0) -> list[float]:
    return [start, *(start * np.cumprod(1 + returns)).tolist()]


# Returns


@given(st.lists(st.floats(min_value=1.0, max_value=1e7), min_size=2, max_size=60))
@example([9999999.0, 1.0, 9999999.0, 1.0])
def test_returns_compounding_matches_equity_curve(equity: list[float]) -> None:
    table = equity_table(equity)
    returns = bar_returns(table)
    assert len(returns) == len(equity) - 1
    values = table["equity"].cast(pl.Float64).to_numpy()  # rounded to 12 places
    rebuilt = values[0] * np.cumprod(1 + returns)
    # A return is rounded next to 1, so a step that leaves a small share of the money
    # keeps fewer digits of it. This is that rounding, added up: 2e-15 for a normal step.
    growth = values[1:] / values[:-1]
    allowed = 4 * np.finfo(np.float64).eps * np.cumsum(1 + 1 / growth)
    assert (np.abs(rebuilt / values[1:] - 1) <= allowed).all()


def test_first_return_belongs_to_the_second_row() -> None:
    np.testing.assert_allclose(bar_returns(equity_table([100, 110, 99])), [0.1, -0.1])


def test_an_account_that_goes_broke_has_lost_everything_and_stays_there() -> None:
    table = equity_table([100, 50, -20, 30])
    np.testing.assert_allclose(bar_returns(table), [-0.5, -1.0, 0.0])
    metrics = compute_metrics(table, trades_table(), bars_per_year=365, seed=0)
    assert metrics.went_broke
    assert metrics.total_return == -1.0
    assert metrics.cagr == -1.0
    assert metrics.max_drawdown == 1.0


# Sharpe and its two intervals


def test_sharpe_equals_the_plain_numpy_calculation() -> None:
    table = equity_table(curve(np.random.default_rng(1).normal(0.001, 0.02, 700)))
    metrics = compute_metrics(table, trades_table(), bars_per_year=365, seed=0)

    equity = table["equity"].cast(pl.Float64).to_numpy()
    returns = equity[1:] / equity[:-1] - 1
    sharpe = returns.mean() / returns.std(ddof=1) * np.sqrt(365)

    assert metrics.sharpe == pytest.approx(sharpe, rel=1e-12)
    assert metrics.sharpe_per_bar == pytest.approx(sharpe / math.sqrt(365), rel=1e-12)


@pytest.mark.parametrize(("sharpe", "n", "error"), [(1.5, 60, 0.188), (3.0, 60, 0.303)])
def test_lo_interval_matches_the_published_standard_errors(
    sharpe: float, n: int, error: float
) -> None:
    # Lo (2002), "The Statistics of Sharpe Ratios", equation 9 and Table 1.
    low, high = lo_interval(sharpe, n)
    assert round((high - low) / (2 * 1.96), 3) == error
    assert (low + high) / 2 == pytest.approx(sharpe)


def test_yearly_interval_is_the_per_bar_one_scaled() -> None:
    table = equity_table(curve(np.random.default_rng(1).normal(0.001, 0.02, 700)))
    metrics = compute_metrics(table, trades_table(), bars_per_year=365, seed=0)
    assert metrics.sharpe_per_bar is not None
    assert metrics.sharpe_lo is not None
    expected = [x * math.sqrt(365) for x in lo_interval(metrics.sharpe_per_bar, 700)]
    assert metrics.sharpe_lo == pytest.approx(expected)


def coverage(returns: NDArray[np.float64], true_sharpe: float) -> tuple[float, float]:
    """How often the bootstrap and the Lo interval hold the truth, one row per sample."""
    boot = lo = 0
    for i, row in enumerate(returns):
        low, high = bootstrap_interval(row, seed=i, resamples=1000)
        boot += low <= true_sharpe <= high
        low, high = lo_interval(row.mean() / row.std(ddof=1), len(row))
        lo += low <= true_sharpe <= high
    return boot / len(returns), lo / len(returns)


def test_both_intervals_cover_the_truth_about_95_percent_of_the_time() -> None:
    returns = np.random.default_rng(11).normal(0.0005, 0.01, size=(1000, 750))
    boot, lo = coverage(returns, true_sharpe=0.05)
    assert 0.92 <= boot <= 0.97
    assert 0.93 <= lo <= 0.97


def test_bootstrap_holds_up_better_when_returns_follow_each_other() -> None:
    # Each return keeps 0.3 of the one before it. Lo's formula assumes that never happens.
    keep, n = 0.3, 750
    noise = np.random.default_rng(12).normal(size=(1000, n + 50))
    series = np.zeros_like(noise)
    for t in range(1, noise.shape[1]):
        series[:, t] = keep * series[:, t - 1] + noise[:, t]
    returns = 0.05 + series[:, 50:] * math.sqrt(1 - keep**2)
    boot, lo = coverage(returns, true_sharpe=0.05)
    assert lo < 0.88
    assert boot > lo + 0.03


def test_bootstrap_repeats_exactly_and_depends_on_the_seed() -> None:
    returns = np.random.default_rng(1).normal(0.001, 0.02, 700)
    assert bootstrap_interval(returns, seed=5) == bootstrap_interval(returns, seed=5)
    assert bootstrap_interval(returns, seed=5) != bootstrap_interval(returns, seed=6)


def test_bootstrap_matches_a_slow_one_written_out() -> None:
    returns = np.random.default_rng(1).normal(0.001, 0.02, 103)
    n, block = len(returns), 10
    starts = np.random.default_rng(5).integers(0, n, size=(200, 11))
    sharpes = []
    for row in starts:
        picked = [returns[(start + i) % n] for start in row for i in range(block)][:n]
        sharpes.append(np.mean(picked) / np.std(picked, ddof=1))
    expected = np.quantile(sharpes, [0.025, 0.975])
    result = bootstrap_interval(returns, seed=5, resamples=200, block=block)
    np.testing.assert_allclose(result, expected, rtol=1e-9)


# Growth, risk and trading


def test_growth_and_volatility() -> None:
    returns = np.random.default_rng(2).normal(0.001, 0.02, 730)
    metrics = compute_metrics(
        equity_table(curve(returns)), trades_table(), bars_per_year=365, seed=0
    )
    growth = float(np.prod(1 + returns))
    assert metrics.total_return == pytest.approx(growth - 1)
    assert metrics.cagr == pytest.approx(math.sqrt(growth) - 1)
    assert metrics.volatility == pytest.approx(returns.std(ddof=1) * math.sqrt(365))


def test_drawdown_is_measured_from_the_highest_point_so_far() -> None:
    table = equity_table([100, 120, 90, 130, 117])
    np.testing.assert_allclose(drawdowns(table), [0, 0, 0.25, 0, 0.1])
    metrics = compute_metrics(table, trades_table(), bars_per_year=365, seed=0)
    assert metrics.max_drawdown == pytest.approx(0.25)


def test_turnover_and_exposure() -> None:
    table = equity_table(
        [100, 100, 200, 200, 200],
        traded=[0, 50, 0, 100, 0],
        gross=[0.0, 0.5, 0.5, 1.0, 1.0],
        net=[0.0, 0.5, 0.5, -1.0, -1.0],
    )
    metrics = compute_metrics(table, trades_table(), bars_per_year=8, seed=0)
    # Half the account twice, in 4 bars, which are half a year.
    assert metrics.turnover == pytest.approx(2.0)
    assert metrics.gross_exposure == pytest.approx(0.6)
    assert metrics.net_exposure == pytest.approx(-0.2)


def test_round_trips_follow_a_position_from_flat_to_flat() -> None:
    trades = trades_table(
        ("A", "buy", 1, 100, 1, 0),
        ("B", "sell", 2, 50, 0, 1),
        ("A", "buy", 1, 110, 1, 2),
        ("B", "buy", 2, 60, 0, 5),
        ("A", "sell", 2, 120, 2, 10),
    )
    trips = round_trips(trades)
    assert trips.select("symbol", "side", "pnl", "days").rows() == [
        ("B", "short", -20.0, 4.0),
        ("A", "long", 26.0, 10.0),
    ]


def test_a_fill_through_zero_ends_one_trip_and_starts_the_next() -> None:
    trades = trades_table(
        ("A", "buy", 1, 100, 0, 0),
        ("A", "sell", 3, 110, 3, 4),
        ("A", "buy", 2, 90, 1, 6),
    )
    trips = round_trips(trades)
    # A third of the fee of 3 belongs to the sale that closed, the rest to the new short.
    assert trips.select("side", "pnl", "days").rows() == [("long", 9.0, 4.0), ("short", 37.0, 2.0)]


def test_round_trips_add_up_to_what_the_account_gained() -> None:
    result = fake_run()
    last = result.ledger.filter(pl.col("ts") == result.ledger["ts"].max(), kind="mark")
    fills = result.trades.height
    closing = pl.DataFrame(
        [
            {
                "fill_id": fills + i,
                "order_id": fills + i,
                "symbol": row["symbol"],
                "side": "sell" if row["position"] > 0 else "buy",
                "qty": abs(row["position"]),
                "price": row["price"],
                "ref_price": row["price"],
                "fee": Decimal(0),
                "order_ts": row["ts"],
                "exec_ts": row["ts"],
                "ts": row["ts"],
            }
            for i, row in enumerate(last.iter_rows(named=True), start=1)
        ],
        schema=TRADES,
    )
    assert closing.height > 0
    trips = round_trips(pl.concat([result.trades, closing]))
    assert trips.height > 10
    gained = float(result.equity["equity"][-1] - result.equity["equity"][0])
    assert trips["pnl"].sum() == pytest.approx(gained, abs=1e-6)


def test_hit_rate_counts_fees_and_leaves_out_what_is_still_open() -> None:
    trades = trades_table(
        ("A", "buy", 1, 100, 0, 0),
        ("A", "sell", 1, 110, 0, 2),
        ("A", "buy", 1, 100, 1, 3),
        ("A", "sell", 1, 101, 1, 7),
        ("A", "buy", 1, 100, 0, 8),
    )
    metrics = compute_metrics(equity_table([100, 101]), trades, bars_per_year=365, seed=0)
    assert metrics.round_trips == 2
    assert metrics.hit_rate == 0.5
    assert metrics.holding_days == pytest.approx(3.0)


# Curves with little or nothing in them


@pytest.mark.parametrize("equity", [[], [100.0]])
def test_empty_and_one_row_curves_have_no_numbers(equity: list[float]) -> None:
    metrics = compute_metrics(equity_table(equity), trades_table(), bars_per_year=365, seed=0)
    assert metrics.n_returns == 0
    for name in ("total_return", "cagr", "volatility", "sharpe", "sharpe_lo", "sharpe_bootstrap"):
        assert getattr(metrics, name) is None
    assert metrics.hit_rate is None
    assert metrics.holding_days is None


def test_flat_curve_earns_nothing_and_has_no_sharpe() -> None:
    metrics = compute_metrics(equity_table([100.0] * 50), trades_table(), bars_per_year=365, seed=0)
    assert metrics.total_return == 0.0
    assert metrics.cagr == 0.0
    assert metrics.volatility == 0.0
    assert metrics.max_drawdown == 0.0
    assert metrics.turnover == 0.0
    assert metrics.sharpe is None
    assert metrics.sharpe_lo is None
    assert metrics.sharpe_bootstrap is None


def test_steady_growth_has_no_sharpe_instead_of_a_huge_one() -> None:
    table = equity_table(curve(np.full(50, 0.001)))
    metrics = compute_metrics(table, trades_table(), bars_per_year=365, seed=0)
    assert metrics.sharpe is None


def test_a_short_curve_has_a_sharpe_but_no_interval() -> None:
    table = equity_table(curve(np.random.default_rng(1).normal(0, 0.01, 29)))
    metrics = compute_metrics(table, trades_table(), bars_per_year=365, seed=0)
    assert metrics.sharpe is not None
    assert metrics.sharpe_lo is None
    assert metrics.sharpe_bootstrap is None


def test_mostly_idle_strategy_still_gets_an_interval() -> None:
    returns = np.zeros(400)
    returns[200] = 0.01
    metrics = compute_metrics(
        equity_table(curve(returns)), trades_table(), bars_per_year=365, seed=0
    )
    assert metrics.sharpe_bootstrap is not None
    low, high = metrics.sharpe_bootstrap
    assert low == 0.0
    assert math.isfinite(high)


def test_wrong_tables_are_refused() -> None:
    with pytest.raises(SchemaError):
        compute_metrics(
            equity_table([1, 2]).drop("fees"), trades_table(), bars_per_year=365, seed=0
        )
