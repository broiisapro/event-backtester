"""Made-up prices: the same seed gives the same prices, and they look like prices."""

import datetime as dt
import io

import numpy as np
import polars as pl
import pytest

from evbt.schemas import BARS
from evbt.synth import DAY, day_start, synth_bars

START = dt.date(2016, 1, 1)


def as_bytes(table: pl.DataFrame) -> bytes:
    buffer = io.BytesIO()
    table.write_parquet(buffer)
    return buffer.getvalue()


def test_the_same_seed_gives_identical_bytes_and_another_does_not() -> None:
    first = as_bytes(synth_bars(["A", "B"], START, 300, seed=1))
    assert as_bytes(synth_bars(["A", "B"], START, 300, seed=1)) == first
    assert as_bytes(synth_bars(["A", "B"], START, 300, seed=2)) != first


def test_bars_are_well_formed() -> None:
    bars = synth_bars(["B", "A"], START, 1000, seed=3, trend=0.5)
    assert bars.schema == BARS
    assert bars.height == 2000
    assert bars.equals(bars.sort("ts_close", "symbol"))
    assert bars["ts_open"][0] == day_start(START)
    assert (bars["ts_close"] - bars["ts_open"] == DAY).all()
    assert (bars["low"] <= bars.select(pl.min_horizontal("open", "close")).to_series()).all()
    assert (bars["high"] >= bars.select(pl.max_horizontal("open", "close")).to_series()).all()
    assert (bars["low"] > 0).all()
    assert (bars["volume"] > 0).all()


def test_midnight_is_in_utc() -> None:
    assert day_start(dt.date(1970, 1, 2)) == DAY
    assert day_start(START) == 1_451_606_400_000_000


def test_an_asset_does_not_depend_on_the_others_or_on_what_is_left_out() -> None:
    alone = synth_bars(["A"], START, 200, seed=5)
    both = synth_bars(["B", "A"], START, 200, seed=5)
    assert both.filter(symbol="A").equals(alone)
    longer = synth_bars(["A"], START, 300, seed=5)
    assert longer.head(200).equals(alone)
    holes = synth_bars(["A"], START, 200, seed=5, late_start_days={"A": 50}, missing_share=0.2)
    assert holes.join(alone, on=alone.columns, how="semi").equals(holes)


def test_assets_can_start_late_and_have_missing_days() -> None:
    bars = synth_bars(
        ["A", "B"], START, 1000, seed=5, late_start_days={"B": 100}, missing_share=0.1
    )
    a, b = bars.filter(symbol="A"), bars.filter(symbol="B")
    assert a["ts_open"][0] == day_start(START)
    assert b["ts_open"][0] == day_start(START) + 100 * DAY
    assert 850 < a.height < 950
    assert 750 < b.height < 860


def test_there_are_calm_and_wild_periods() -> None:
    bars = synth_bars(["A"], START, 3000, seed=8)
    returns = np.diff(np.log(bars["close"].to_numpy()))
    yearly = np.array([part.std() for part in np.array_split(returns, 150)]) * np.sqrt(365)
    assert yearly.min() < 0.5
    assert yearly.max() > 1.0


def test_a_trend_makes_months_follow_each_other() -> None:
    def monthly_correlation(trend: float) -> float:
        found = []
        for seed in range(5):
            close = synth_bars(["A"], START, 3000, seed=seed, trend=trend)["close"].to_numpy()
            monthly = np.diff(np.log(close[::30]))
            found.append(np.corrcoef(monthly[1:], monthly[:-1])[0, 1])
        return float(np.mean(found))

    assert monthly_correlation(5.0) > monthly_correlation(0.0) + 0.2


def test_wrong_symbols_are_refused() -> None:
    with pytest.raises(ValueError, match="twice"):
        synth_bars(["A", "A"], START, 10, seed=1)
    with pytest.raises(ValueError, match="C"):
        synth_bars(["A"], START, 10, seed=1, late_start_days={"C": 1})
