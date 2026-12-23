"""The momentum strategy against small tables worked out by hand."""

import datetime as dt
from collections.abc import Mapping, Sequence
from pathlib import Path

import polars as pl
import pytest

from evbt import schemas
from evbt.config import (
    ConfigError,
    CustomStrategyConfig,
    FileData,
    RunConfig,
    TsmomConfig,
    load_config,
)
from evbt.engine import replay
from evbt.events import FillEvent, MarketEvent
from evbt.protocols import Context
from evbt.strategy.base import BaseStrategy
from evbt.strategy.build import build_strategy
from evbt.strategy.tsmom import TimeSeriesMomentum
from evbt.synth import DAY, synth_bars
from tests.support.fake_broker import FakeBroker
from tests.support.fake_handler import FakeHandler
from tests.support.fake_ledger import FakeLedger
from tests.support.fake_run import fake_config

ROOT = Path(__file__).parent.parent


def bars(closes: Mapping[str, Sequence[float]]) -> pl.DataFrame:
    """Daily bars that end on the same day; an asset with fewer closes starts later."""
    longest = max(map(len, closes.values()))
    rows = []
    for symbol, prices in closes.items():
        first = longest - len(prices)
        for i, price in enumerate(prices, start=first):
            rows.append((symbol, i * DAY, (i + 1) * DAY, price, price, price, price, 1e9))
    return pl.DataFrame(rows, schema=schemas.BARS, orient="row")


def settings(**changes: object) -> TsmomConfig:
    values: dict[str, object] = {
        "name": "tsmom",
        "lookback": 2,
        "skip": 1,
        "vol_window": 2,
        "target_vol": 0.1,
        "rebalance_every": 1,
    }
    return TsmomConfig.model_validate(values | changes)


def last_weights(table: pl.DataFrame, config: TsmomConfig) -> dict[str, float]:
    """The weights at the last moment of the table."""
    found: dict[str, float] = {}

    class Noting(TimeSeriesMomentum):
        def on_bar(self, ctx: Context) -> None:
            found.clear()
            found.update(self.target_weights(ctx))

    replay(FakeHandler(table), FakeBroker(), FakeLedger(1000), Noting(config, bars_per_year=1))
    return found


# A: 99 a day ago against 100 three days ago is down, so short. The last two returns are
#    -10 % and +10 %, a volatility of sqrt(0.02) = 0.141421.
# B: 54 against 50 is up, so long. Its last two returns are -10 % and +20 %, mean 5 %,
#    a volatility of sqrt(0.15^2 + 0.15^2) = 0.212132.
BY_HAND: dict[str, list[float]] = {"A": [100, 110, 99, 108.9], "B": [50, 60, 54, 64.8]}


def test_signals_and_weights_match_the_table_worked_out_by_hand() -> None:
    weights = last_weights(bars(BY_HAND), settings())
    assert weights == pytest.approx({"A": -0.353553, "B": 0.235702}, abs=1e-6)


def test_the_cap_on_all_positions_holds() -> None:
    # 0.353553 + 0.235702 = 0.589256, scaled down to 0.4.
    weights = last_weights(bars(BY_HAND), settings(max_gross=0.4))
    assert weights == pytest.approx({"A": -0.24, "B": 0.16}, abs=1e-6)


def test_without_short_positions_a_falling_asset_is_left_out() -> None:
    weights = last_weights(bars(BY_HAND), settings(allow_short=False))
    assert weights == pytest.approx({"A": 0.0, "B": 0.235702}, abs=1e-6)


def test_the_skipped_days_do_not_change_the_direction() -> None:
    crash_today: dict[str, list[float]] = {"A": [100, 110, 120, 60]}
    assert last_weights(bars(crash_today), settings())["A"] > 0
    assert last_weights(bars(crash_today), settings(skip=0))["A"] < 0


def test_an_asset_with_too_little_history_gets_nothing() -> None:
    short_history: dict[str, list[float]] = {"A": [100, 110, 99, 108.9], "B": [50, 60, 54]}
    weights = last_weights(bars(short_history), settings())
    assert weights == pytest.approx({"A": -0.353553, "B": 0.0}, abs=1e-6)


def test_a_steady_rise_is_held_long_and_a_steady_fall_short() -> None:
    # A little noise, because a price without any has no volatility to size by.
    up = [100 * 1.01**i * (1 + 0.001 * (-1) ** i) for i in range(30)]
    ledger = FakeLedger(1000)
    strategy = TimeSeriesMomentum(settings(lookback=10, vol_window=5), bars_per_year=365)
    table = bars({"UP": up, "DOWN": up[::-1]})
    replay(FakeHandler(table), FakeBroker(), ledger, strategy)
    positions = ledger.snapshot().positions
    assert positions["UP"] > 0
    assert positions["DOWN"] < 0
    assert ledger.snapshot().equity > 1000


def test_it_trades_on_every_nth_moment_starting_with_the_first() -> None:
    config = settings(lookback=1, skip=0, rebalance_every=5)
    table = synth_bars(["A"], dt.date(2020, 1, 1), 41, seed=1)
    ledger = FakeLedger(1000)
    replay(FakeHandler(table), FakeBroker(), ledger, TimeSeriesMomentum(config, bars_per_year=365))
    first = table["ts_close"][0]
    days = [(ts - first) // DAY for ts in ledger.tables()[1]["order_ts"]]
    assert days == [5, 10, 15, 20, 25, 30, 35], "on day 0 there is no history, day 40 is the last"


def test_an_order_that_fills_slowly_is_not_sent_twice() -> None:
    class SlowBroker(FakeBroker):
        """Fills nothing for ten days, then everything."""

        def on_market_event(self, event: MarketEvent) -> list[FillEvent]:
            return super().on_market_event(event) if event.ts > 14 * DAY else []

    # Every fourth day has the same direction, volatility and price: one order is enough.
    prices = [100.0, 101.0, 102.0, 101.0] * 5
    config = settings(lookback=2, skip=0, vol_window=4, rebalance_every=4)

    def most_held(broker: FakeBroker) -> float:
        ledger = FakeLedger(1000)
        strategy = TimeSeriesMomentum(config, bars_per_year=1)
        replay(FakeHandler(bars({"A": prices})), broker, ledger, strategy)
        return float(ledger.tables()[2]["position"].cast(pl.Float64).abs().max())  # type: ignore[arg-type]

    # At the end both hold the same, because the next rebalance repairs a double order.
    assert most_held(SlowBroker()) == pytest.approx(most_held(FakeBroker()), rel=0.05)


def test_a_ruined_short_is_closed_and_nothing_is_opened_after_it() -> None:
    falling = [100 * 0.99**i * (1 + 0.001 * (-1) ** i) for i in range(20)]
    # The price jumps twentyfold, then falls again: the signal keeps saying short.
    squeezed = [2000 * 0.99**i * (1 + 0.001 * (-1) ** i) for i in range(20)]
    ledger = FakeLedger(1000)
    strategy = TimeSeriesMomentum(settings(lookback=5, vol_window=5), bars_per_year=365)
    replay(FakeHandler(bars({"A": falling + squeezed})), FakeBroker(), ledger, strategy)
    equity, trades, book = ledger.tables()
    ruined = equity.filter(pl.col("equity") <= 0)["ts"][0]
    assert ruined == 21 * DAY
    assert (book.filter(pl.col("ts") <= ruined)["position"][-1]) < 0
    after = trades.filter(pl.col("order_ts") >= ruined)
    assert after["side"].to_list() == ["buy"], "one order, to close"
    assert ledger.snapshot().positions == {}
    assert equity.height == 40, "the account is still valued to the end"


class Doubler(BaseStrategy):
    def __init__(self, factor: float) -> None:
        self.factor = factor

    def on_bar(self, ctx: Context) -> None: ...


def test_settings_become_a_strategy() -> None:
    config = fake_config()
    assert isinstance(build_strategy(config), TimeSeriesMomentum)

    def custom(target: str, **params: float) -> RunConfig:
        strategy = CustomStrategyConfig(name="custom", target=target, params=dict(params))
        return config.model_copy(update={"strategy": strategy})

    made = build_strategy(custom(f"{__name__}:Doubler", factor=2.0))
    assert isinstance(made, Doubler)
    assert made.factor == 2.0
    for target in ("no_such_module:X", f"{__name__}:NoSuchClass", f"{__name__}:Doubler"):
        with pytest.raises(ConfigError, match=target):
            build_strategy(custom(target))
    with pytest.raises(ConfigError, match="on_bar"):
        build_strategy(custom("decimal:Decimal"))


def test_the_example_settings_can_be_read() -> None:
    config = load_config(ROOT / "configs" / "tsmom.yaml", RunConfig)
    assert isinstance(config.strategy, TsmomConfig)
    assert config.strategy.lookback + config.strategy.skip == 365
    assert isinstance(config.data, FileData)
    assert config.data.source == "coinmetrics"
