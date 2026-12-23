"""The risk parity strategy against portfolios worked out by hand."""

import datetime as dt
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from evbt import schemas
from evbt.config import (
    ConfigError,
    CostConfig,
    RiskParityConfig,
    RunConfig,
    WalkForwardConfig,
    load_config,
    parse_config,
)
from evbt.data.handler import BarHandler
from evbt.engine import replay, run_backtest
from evbt.execution.bar_broker import BarBroker
from evbt.ledger import CashLedger
from evbt.protocols import Context
from evbt.risk.parity import covariance, portfolio_vol, risk_shares
from evbt.runs import open_prices
from evbt.strategy.build import build_strategy
from evbt.strategy.risk_parity import RiskParity
from evbt.synth import DAY, synth_bars
from tests.support.fake_broker import FakeBroker
from tests.support.fake_ledger import FakeLedger

ROOT = Path(__file__).parent.parent


def bars(closes: dict[str, list[float | None]]) -> pl.DataFrame:
    """Daily bars from day 0 on. None is a day without a bar."""
    rows = [
        (symbol, i * DAY, (i + 1) * DAY, price, price, price, price, 1e9)
        for symbol, prices in closes.items()
        for i, price in enumerate(prices)
        if price is not None
    ]
    return pl.DataFrame(rows, schema=schemas.BARS, orient="row").sort("ts_close", "symbol")


def settings(**changes: object) -> RiskParityConfig:
    values: dict[str, object] = {
        "name": "risk_parity",
        "vol_window": 4,
        "target_vol": 0.01,
        "max_gross": 1.0,
        "rebalance_every": 1,
    }
    return RiskParityConfig.model_validate(values | changes)


def weights_by_day(table: pl.DataFrame, config: RiskParityConfig) -> list[dict[str, float]]:
    found = []

    class Noting(RiskParity):
        def on_bar(self, ctx: Context) -> None:
            found.append(self.target_weights(ctx))

    replay(BarHandler(table), FakeBroker(), FakeLedger(1000), Noting(config, bars_per_year=1))
    return found


def path(*returns: float) -> list[float | None]:
    prices: list[float | None] = [100.0]
    price = 100.0
    for value in returns:
        price *= 1 + value
        prices.append(price)
    return prices


# Returns of A: up and down by 1 %. Of B: by 3 %, in an order that has nothing to do with A.
A, B = path(0.01, 0.01, -0.01, -0.01), path(0.03, -0.03, 0.03, -0.03)


def test_two_uncorrelated_assets_by_hand() -> None:
    *early, last = weights_by_day(bars({"A": A, "B": B}), settings())
    assert early == [{"A": 0.0, "B": 0.0}] * 4, "too little history for either"
    # 1/1 to 1/3 is 0.75 to 0.25. Each has a variance of 4/3 x its move squared, so the
    # portfolio's volatility is sqrt(4/3 x 2) x 0.75 % = 1.2247 %, and the target is 1 %.
    factor = 0.01 / (math.sqrt(8 / 3) * 0.0075)
    assert last == pytest.approx({"A": 0.75 * factor, "B": 0.25 * factor})


def test_the_cap_on_all_positions_holds() -> None:
    last = weights_by_day(bars({"A": A, "B": B}), settings(target_vol=5, max_gross=0.8))[-1]
    assert last == pytest.approx({"A": 0.6, "B": 0.2})


def test_an_asset_that_starts_late_joins_when_it_has_enough_history() -> None:
    late: list[float | None] = [None, None, None]
    table = bars({"A": A + A[1:] + A[1:], "B": B + B[1:] + B[1:], "C": late + A + A[1:] + [A[1]]})
    days = weights_by_day(table, settings())
    first = next(i for i, day in enumerate(days) if day.get("C"))
    assert first == 3 + 4, "its fifth bar gives the fourth return"
    assert all(day["C"] == 0 and day["A"] > 0 and day["B"] > 0 for day in days[4:first])
    assert all(min(day.values()) > 0 for day in days[first:])


def test_a_day_without_a_bar_counts_as_no_change() -> None:
    window = settings(vol_window=12)
    whole = path(*[0.01, -0.02, 0.015, 0.005] * 4)
    gap, flat = list(whole), list(whole)
    gap[10], flat[10] = None, whole[9]
    other = path(*[0.02, 0.01, -0.01, 0.005] * 4)
    assert weights_by_day(bars({"A": gap, "B": other}), window)[-1] == pytest.approx(
        weights_by_day(bars({"A": flat, "B": other}), window)[-1]
    )


def test_an_asset_whose_prices_have_ended_gets_nothing() -> None:
    ended = path(*[0.01, -0.02] * 5) + [None] * 10
    days = weights_by_day(
        bars({"A": ended, "B": path(*[0.02, 0.01] * 10)}), settings(vol_window=10)
    )
    assert days[10]["A"] > 0
    assert days[11]["A"] > 0, "one missing day in ten is let through"
    assert all(day["A"] == 0 and day["B"] > 0 for day in days[12:])


def test_a_price_that_never_moves_has_no_risk_to_share() -> None:
    still: list[float | None] = [100.0] * 5
    last = weights_by_day(bars({"A": A, "B": still}), settings(target_vol=5))[-1]
    assert last == {"A": 1.0, "B": 0.0}


def test_equal_shares_and_the_target_on_made_up_prices() -> None:
    names = ["S1", "S2", "S3", "S4"]
    table = synth_bars(names, dt.date(2020, 1, 1), 200, seed=3)
    config = settings(vol_window=60, target_vol=0.1)
    seen = []

    class Noting(RiskParity):
        def on_bar(self, ctx: Context) -> None:
            weights = self.target_weights(ctx)
            if any(weights.values()):
                closes = [ctx.history(s, ["close"], 61)["close"].to_list() for s in names]
                cov = covariance(closes, 365)
                found = [weights[s] for s in names]
                seen.append((risk_shares(found, cov), portfolio_vol(found, cov)))

    replay(BarHandler(table), FakeBroker(), FakeLedger(1000), Noting(config, bars_per_year=365))
    assert len(seen) == 200 - 60
    for shares, vol in seen:
        assert shares == pytest.approx([0.25] * 4, abs=1e-6)
        assert vol == pytest.approx(0.1)


def test_the_account_reaches_the_target_when_volatility_is_steady() -> None:
    # Three assets with 20 %, 40 % and 60 % a year, and a common cause behind all of them.
    rng = np.random.default_rng(5)
    noise = 0.6 * rng.standard_normal((1500, 1)) + 0.8 * rng.standard_normal((1500, 3))
    prices = 100 * np.cumprod(1 + noise * np.array([0.2, 0.4, 0.6]) / math.sqrt(365), axis=0)
    table = bars({name: prices[:, i].tolist() for i, name in enumerate("ABC")})
    ledger = CashLedger(1_000_000)
    strategy = RiskParity(settings(vol_window=250, target_vol=0.1), bars_per_year=365)
    replay(BarHandler(table), BarBroker(CostConfig()), ledger, strategy)
    equity, _, _ = ledger.tables()
    returns = equity["equity"].cast(pl.Float64).pct_change()[260:].to_numpy()
    assert returns.std(ddof=1) * math.sqrt(365) == pytest.approx(0.1, rel=0.05)


EXAMPLE = ROOT / "configs/portfolio_synthetic.yaml"


def test_the_example_config_runs_and_is_long_only() -> None:
    config = load_config(EXAMPLE, RunConfig)
    assert isinstance(build_strategy(config), RiskParity)
    result = run_backtest(config, open_prices(config).handler())
    assert result.trades.height > 100
    assert (result.equity["gross_exposure"] == result.equity["net_exposure"]).all(), "no shorts"
    assert result.equity["gross_exposure"].max() > 0
    assert set(result.trades["symbol"]) == set(config.data.symbols)


def test_the_window_has_to_be_longer_than_the_list_of_assets() -> None:
    text = EXAMPLE.read_text()
    assert "vol_window: 60" in text
    with pytest.raises(ConfigError, match=r"vol_window.*more returns than assets"):
        parse_config(text.replace("vol_window: 60", "vol_window: 8"), RunConfig)


def test_the_portfolio_study_varies_only_the_window() -> None:
    study = load_config(ROOT / "configs/portfolio_rp.yaml", WalkForwardConfig)
    windows = []
    for setting in study.grid.settings():
        strategy = study.run_for(setting).strategy
        assert isinstance(strategy, RiskParityConfig)
        windows.append(strategy.vol_window)
    assert windows == [30, 60, 120]
    registered = load_config(ROOT / "configs/preregistered.yaml", WalkForwardConfig)
    assert study.windows == registered.windows
    assert study.earlier_trials == len(registered.grid.settings())
    assert study.capacity is not None
