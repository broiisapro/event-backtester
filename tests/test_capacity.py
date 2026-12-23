"""How much money a strategy can hold, against answers worked out by hand."""

import math
from collections.abc import Sequence

import polars as pl
import pytest

from evbt.eval.capacity import Capacity, estimate
from evbt.schemas import EQUITY, TRADES

DAY = 86_400_000_000
VOLUME, VOLATILITY = 1_000_000.0, 0.02
SHARE = 0.1
"""Of the account, traded every day."""


def cost(order_usd: float, *, daily_volume_usd: float, daily_volatility: float, y: float) -> float:
    return y * daily_volatility * math.sqrt(order_usd / daily_volume_usd)


def account(
    before_costs: Sequence[float], *, fee: float = 0.0, slip: float = 0.0, start: float = 1000.0
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """An account with these daily returns before costs, that trades SHARE of itself a day.

    ``fee`` and ``slip`` are shares of the amount traded.
    """
    equity, trades = [start], []
    for day, gross in enumerate(before_costs, start=1):
        order = SHARE * equity[-1]
        side = "buy" if day % 2 else "sell"
        price = 100 * (1 + (slip if side == "buy" else -slip))
        ts = day * DAY
        trades.append((day, day, "A", side, order / 100, price, 100.0, order * fee, ts, ts, ts))
        equity.append(equity[-1] * (1 + gross) - order * (fee + slip))
    rows = [(day * DAY, e, 0.0, e, 0.0, 0.0, 0.0, 0.0) for day, e in enumerate(equity)]
    return _table(rows, EQUITY), _table(trades, TRADES)


def _table(rows: Sequence[tuple[object, ...]], schema: pl.Schema) -> pl.DataFrame:
    loose = {name: pl.Float64 if t.is_decimal() else t for name, t in schema.items()}
    return pl.DataFrame(rows, schema=loose, orient="row").cast(dict(schema))  # type: ignore[arg-type]


def found(equity: pl.DataFrame, trades: pl.DataFrame, *, y: float = 1.0) -> Capacity:
    return estimate(
        equity,
        trades,
        y=y,
        past=lambda symbol, ts: (VOLUME, VOLATILITY),
        impact=cost,
        bars_per_year=365,
    )


UP = [0.03, -0.01] * 200
"""On average 1 % a day."""


@pytest.mark.parametrize("extra", [0.0, 0.01], ids=["no other costs", "1 % a trade"])
def test_a_case_with_a_known_answer(extra: float) -> None:
    # The same impact every day lowers the mean and leaves the spread alone. So half the
    # Sharpe is gone when all costs together take 0.5 % a day, half of the mean:
    #   0.1 x (extra + 0.02 x sqrt(0.1 x account / 1,000,000)) = 0.005
    equity, trades = account(UP, fee=extra / 2, slip=extra / 2)
    root = (0.005 / SHARE - extra) / VOLATILITY
    result = found(equity, trades)
    assert result.account == pytest.approx(root**2 * VOLUME / SHARE, rel=0.01)
    assert result.reason is None


def test_a_stronger_impact_leaves_room_for_less() -> None:
    equity, trades = account(UP)
    one, two = (found(equity, trades, y=y).account for y in (1.0, 2.0))
    assert one is not None
    assert two == pytest.approx(one / 4, rel=1e-6)


def test_the_size_of_the_study_doesn_t_matter() -> None:
    small, large = (found(*account(UP, start=start)).account for start in (1e3, 1e7))
    assert small == pytest.approx(large, rel=1e-6)


def test_the_curve_falls_through_half_at_the_capacity() -> None:
    result = found(*account(UP, fee=0.01))
    assert result.account is not None
    assert result.gross_sharpe is not None
    accounts = [point.account for point in result.curve]
    sharpes = [point.sharpe for point in result.curve]
    assert accounts == sorted(accounts)
    assert sharpes == sorted(sharpes, reverse=True)
    here = accounts.index(result.account)
    assert sharpes[here] == pytest.approx(result.gross_sharpe / 2)
    assert 0 < here < len(accounts) - 1
    assert result.other_costs_sharpe is not None
    assert max(sharpes) < result.other_costs_sharpe < result.gross_sharpe


@pytest.mark.parametrize(
    ("made", "why"),
    [
        (account([-r for r in UP]), "made nothing before costs"),
        (account(UP, fee=0.06), "other costs alone"),
        (account([0.0] * 50), "made nothing before costs"),
        ((account(UP)[0], TRADES.to_frame()), "never traded"),
    ],
    ids=["loses", "fees eat half", "flat", "no trades"],
)
def test_no_capacity_instead_of_a_number(made: tuple[pl.DataFrame, pl.DataFrame], why: str) -> None:
    result = found(*made)
    assert result.account is None
    assert result.reason is not None
    assert why in result.reason
    assert result.curve == ()


def test_an_order_filled_in_parts_moves_the_price_as_one() -> None:
    equity, trades = account(UP)
    half = trades.with_columns(pl.col("qty") / 2, pl.col("fee") / 2).cast(dict(TRADES))  # type: ignore[arg-type]
    parts = pl.concat([half, half]).sort("ts")
    assert found(equity, parts).account == pytest.approx(found(equity, trades).account, rel=1e-6)


def test_the_market_is_asked_about_the_moment_an_order_was_sent() -> None:
    equity, trades = account(UP)
    trades = trades.with_columns(pl.col("order_ts") - DAY)
    asked = []

    def past(symbol: str, ts: int) -> tuple[float, float]:
        asked.append((symbol, ts))
        return VOLUME, VOLATILITY

    estimate(equity, trades, y=1.0, past=past, impact=cost, bars_per_year=365)
    assert asked == [("A", day * DAY) for day in range(len(UP))]


def test_an_account_that_was_wiped_out_has_no_capacity() -> None:
    equity, trades = account([0.03, -0.01, -1.5])
    assert found(equity, trades).account is None
