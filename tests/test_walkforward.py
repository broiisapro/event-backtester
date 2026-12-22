"""Settings are chosen on the train parts only, and the test parts join without a seam."""

import datetime as dt
import math
from collections.abc import Callable
from itertools import pairwise

import numpy as np
import polars as pl
import pytest

from evbt.config import (
    CostConfig,
    GridConfig,
    RunConfig,
    SynthData,
    TsmomConfig,
    WalkForwardConfig,
    WindowsConfig,
)
from evbt.data.handler import BarHandler
from evbt.engine import run_backtest
from evbt.eval.metrics import bar_returns, round_trips, sharpe_per_bar
from evbt.eval.walkforward import (
    WalkForward,
    WindowError,
    choose,
    make_windows,
    run_tests,
    walk_forward,
)
from evbt.schemas import EQUITY, TRADES, check_table
from evbt.synth import DAY, day_start, synth_bars

START = dt.date(2016, 1, 1)
DAYS = 366 + 365 + 365 + 200  # two whole years to train on at first, then 1.5 to test
SYMBOLS = ("AAA", "BBB")


def study_config(**costs: float) -> WalkForwardConfig:
    return WalkForwardConfig(
        run=RunConfig(
            seed=3,
            data=SynthData(kind="synth", symbols=SYMBOLS, start=START, days=DAYS),
            costs=CostConfig.model_validate(costs or {"fee_bps": 10.0}),
            strategy=TsmomConfig(name="tsmom", lookback=30, vol_window=20),
        ),
        grid=GridConfig({"lookback": (10, 40, 90), "skip": (0, 5)}),
        windows=WindowsConfig(train_years=2),
    )


def prices() -> pl.DataFrame:
    return synth_bars(SYMBOLS, START, DAYS, 3, trend=1.0)


def handlers(bars: pl.DataFrame) -> Callable[[], BarHandler]:
    return lambda: BarHandler(bars)


@pytest.fixture(scope="module")
def study() -> WalkForward:
    return walk_forward(study_config(), handlers(prices()))


# Windows


def test_windows_cover_every_test_day_once() -> None:
    config = WindowsConfig(train_years=3)
    first, last = day_start(dt.date(2016, 1, 1)), day_start(dt.date(2023, 5, 10))
    windows = make_windows(config, first, last)
    assert [w.test_start for w in windows] == [
        day_start(dt.date(year, 1, 1)) for year in (2019, 2020, 2021, 2022, 2023)
    ]
    assert [w.train_start for w in windows] == [
        day_start(dt.date(year, 1, 1)) for year in (2016, 2017, 2018, 2019, 2020)
    ]
    for before, after in pairwise(windows):
        assert before.test_end == after.test_start
    assert windows[-1].test_end == last


def test_windows_can_start_on_a_leap_day() -> None:
    windows = make_windows(
        WindowsConfig(train_years=1),
        day_start(dt.date(2016, 2, 29)),
        day_start(dt.date(2021, 3, 1)),
    )
    for before, after in pairwise(windows):
        assert before.test_end == after.test_start
    assert windows[0].test_start == day_start(dt.date(2017, 3, 1))
    assert windows[2].test_end == day_start(dt.date(2020, 2, 29))


def test_declared_start_and_end_are_kept() -> None:
    config = WindowsConfig(train_years=1, start=dt.date(2017, 1, 1), end=dt.date(2019, 1, 1))
    windows = make_windows(config, day_start(START), day_start(dt.date(2022, 1, 1)))
    assert len(windows) == 1
    assert windows[0].train_start == day_start(dt.date(2017, 1, 1))
    assert windows[0].test_end == day_start(dt.date(2019, 1, 1))


def test_too_few_prices_are_refused() -> None:
    with pytest.raises(WindowError, match="3 years"):
        make_windows(WindowsConfig(), day_start(START), day_start(dt.date(2018, 12, 31)))


# Choosing


def test_the_first_of_equal_settings_wins() -> None:
    assert choose([0.1, 0.3, 0.3, None]) == 1
    assert choose([None, -0.2]) == 1
    assert choose([None, None]) == 0


def test_noise_in_the_test_part_changes_no_choice(study: WalkForward) -> None:
    bars = prices()
    boundary = study.windows[0].test_start
    noise = np.random.default_rng(9).uniform(0.2, 5.0, size=bars.height)
    noisy = bars.with_columns(
        pl.when(pl.col("ts_open") >= boundary).then(pl.col(c) * noise).otherwise(pl.col(c)).alias(c)
        for c in ("open", "high", "low", "close")
    )
    other = walk_forward(study_config(), handlers(noisy))
    first = pl.col("window") == 1
    assert other.train.filter(first).equals(study.train.filter(first))
    assert other.chosen[0] == study.chosen[0]
    # The noise did reach the test part, so the check above can fail.
    assert not other.joined.equity.equals(study.joined.equity)


def test_the_best_setting_on_the_train_part_is_the_one_tested(study: WalkForward) -> None:
    for i, setting in enumerate(study.chosen, start=1):
        rows = study.train.filter(pl.col("window") == i)
        best = rows["sharpe_per_bar"].max()
        assert rows.height == 6
        won = rows.filter(pl.col("sharpe_per_bar") == best)["setting"][0]
        assert won == study.summary["setting"][i - 1]
        assert f'"lookback": {setting["lookback"]}' in won


def test_every_setting_runs_over_the_whole_test_period(study: WalkForward) -> None:
    assert study.trials["setting"].to_list() == study.train["setting"].to_list()[:6]
    assert study.trials["sharpe_per_bar"].is_finite().all()
    assert study.trials["sharpe_per_bar"].n_unique() == 6
    config = study_config()
    for setting, sharpe in zip(config.grid.settings(), study.trials["sharpe_per_bar"], strict=True):
        whole = run_backtest(
            config.run_for(setting),
            BarHandler(prices()),
            start=study.windows[0].test_start,
            end=study.windows[-1].test_end,
        )
        assert sharpe == sharpe_per_bar(bar_returns(whole.equity))


# Joining


def test_joined_curve_has_every_test_day_once(study: WalkForward) -> None:
    check_table(study.joined.equity, EQUITY)
    check_table(study.joined.trades, TRADES)
    first, last = study.windows[0].test_start, study.windows[-1].test_end
    assert study.joined.equity["ts"].to_list() == list(range(first + DAY, last + DAY, DAY))


def test_joined_curve_compounds_to_the_product_of_its_parts(study: WalkForward) -> None:
    parts = study.summary["test_return"].to_list()
    assert len(parts) == 2
    joined = float(np.prod(1 + bar_returns(study.joined.equity)))
    assert joined == pytest.approx(math.prod(1 + part for part in parts), rel=1e-12)
    assert all(part != 0 for part in parts)


def test_closing_a_window_is_paid_for_on_the_next_day(study: WalkForward) -> None:
    boundary = study.windows[0].test_end
    equity = study.joined.equity
    day = equity.filter(pl.col("ts") == boundary + DAY)
    before = equity.filter(pl.col("ts") == boundary)
    assert before["gross_exposure"].item() > 0
    assert day["gross_exposure"].item() == 0
    assert day["traded_notional"].item() > 0
    fee, traded = float(day["fees"].item()), float(day["traded_notional"].item())
    assert fee == pytest.approx(traded * 0.001, rel=1e-6)
    # Sold at the next open: worked out here from the prices and the units held.
    bars = prices().filter(pl.col("ts_open") == boundary)
    opens = dict(zip(bars["symbol"], bars["open"], strict=True))
    closes = dict(
        prices().filter(pl.col("ts_close") == boundary).select("symbol", "close").iter_rows()
    )
    held = study.joined.trades.filter(pl.col("ts") <= boundary).select(
        "symbol", pl.when(pl.col("side") == "buy").then("qty").otherwise(-pl.col("qty"))
    )
    gain = sum(float(q) * (opens[s] - closes[s]) for s, q in held.iter_rows())
    expected = float(before["equity"].item()) + gain - fee
    assert float(day["equity"].item()) == pytest.approx(expected, rel=1e-9)


def test_later_prices_change_nothing_up_to_a_windows_first_day(study: WalkForward) -> None:
    first_day = study.windows[1].test_start + DAY
    bars = prices()
    noise = np.random.default_rng(9).uniform(0.2, 5.0, size=bars.height)
    noisy = bars.with_columns(
        pl.when(pl.col("ts_open") >= first_day).then(pl.col(c) * noise).otherwise(c).alias(c)
        for c in ("open", "high", "low", "close")
    )
    other = walk_forward(study_config(), handlers(noisy)).joined.equity
    known = pl.col("ts") <= first_day
    assert other.filter(known).equals(study.joined.equity.filter(known))
    assert not other.equals(study.joined.equity)


@pytest.mark.parametrize("slow", [{"delay_bars": 1}, {"max_participation": 0.001}])
def test_a_study_that_may_take_days_to_close_is_refused(slow: dict[str, float]) -> None:
    # The next window would start with money that is only known days later.
    config = study_config(fee_bps=10.0, **slow)
    with pytest.raises(ValueError, match=next(iter(slow))):
        walk_forward(config, handlers(prices()))


def test_all_fees_of_the_parts_are_in_the_joined_curve(study: WalkForward) -> None:
    assert study.joined.equity["fees"].sum() == study.joined.trades["fee"].sum()


def test_every_window_but_the_last_ends_with_nothing_held(study: WalkForward) -> None:
    trips = round_trips(study.joined.trades)
    boundary = study.windows[0].test_end
    assert trips.filter(pl.col("closed") == boundary).height == len(SYMBOLS)


def test_an_asset_that_stops_trading_doesnt_stretch_a_window() -> None:
    bars = prices()
    config = study_config()
    windows = make_windows(config.windows, day_start(START), day_start(START) + DAYS * DAY)
    stops = windows[0].test_end - 3 * DAY
    bars = bars.filter((pl.col("symbol") == "AAA") | (pl.col("ts_close") <= stops))
    setting = config.grid.settings()[0]
    joined = run_tests(config.run_for, windows, [setting] * 2, handlers(bars))
    days = joined.equity["ts"].to_list()
    assert days == list(range(windows[0].test_start + DAY, windows[1].test_end + DAY, DAY))
    # The unsold position keeps the first run reading to the last bar. Its days of
    # nothing are not part of the window, or they'd water down its Sharpe.
    assert joined.parts[0][0]["ts"].max() == windows[0].test_end + DAY


def test_a_declared_end_is_followed_only_by_the_closing_day() -> None:
    config = study_config()
    end = START + dt.timedelta(days=DAYS - 60)
    windows = make_windows(
        WindowsConfig(train_years=2, end=end), day_start(START), day_start(START) + DAYS * DAY
    )
    setting = config.grid.settings()[0]
    joined = run_tests(config.run_for, windows, [setting] * 2, handlers(prices()))
    assert joined.equity["ts"].max() == day_start(end) + DAY
    assert joined.equity["gross_exposure"][-1] == 0
    assert joined.equity["fees"].sum() == joined.trades["fee"].sum()


def test_a_ruined_account_stops() -> None:
    # Prices that jump twentyfold ruin whoever is short.
    bars = prices()
    config = study_config()
    windows = make_windows(config.windows, day_start(START), day_start(START) + DAYS * DAY)
    jump = windows[0].test_start + 200 * DAY
    falling = np.exp(-np.arange(DAYS) * 0.002) * np.where(np.arange(DAYS) % 2, 1.01, 1.0) * 100
    opens = pl.Series(np.repeat(falling, 2))
    bars = bars.with_columns(open=opens, high=opens, low=opens, close=opens).with_columns(
        pl.when(pl.col("ts_open") >= jump).then(pl.col(c) * 20).otherwise(pl.col(c)).alias(c)
        for c in ("open", "high", "low", "close")
    )
    setting = config.grid.settings()[0]
    joined = run_tests(config.run_for, windows, [setting] * 2, handlers(bars))
    assert len(joined.parts) == 1
    assert joined.equity["equity"].min() <= 0  # type: ignore[operator]
    assert np.prod(1 + bar_returns(joined.equity)) == 0


def test_the_same_study_twice_is_identical(study: WalkForward) -> None:
    again = walk_forward(study_config(), handlers(prices()))
    assert again.joined.equity.equals(study.joined.equity)
    assert again.joined.trades.equals(study.joined.trades)
    assert again.train.equals(study.train)
    assert again.trials.equals(study.trials)
    assert again.summary.equals(study.summary)
