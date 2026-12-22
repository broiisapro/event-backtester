"""What trading costs do to the same decisions."""

import polars as pl
import pytest

from evbt.config import CostConfig, FixedSlippage, RangeSlippage
from evbt.eval.costs import at_cost, cost_table, total_bps
from evbt.eval.metrics import compute_metrics
from evbt.eval.walkforward import walk_forward
from tests.test_walkforward import handlers, prices, study_config


def test_cost_table() -> None:
    config = study_config(half_spread_bps=2.0, fee_bps=8.0)
    study = walk_forward(config, handlers(prices()))
    table = cost_table(config, study, handlers(prices()))
    assert table["bps"].to_list() == [0, 5, 10, 20, 50]
    assert table["headline"].to_list() == [False, False, True, False, False]

    # More cost never gives a better result.
    for column in ("sharpe", "cagr", "total_return"):
        values = table[column].to_list()
        assert values == sorted(values, reverse=True)
        assert len(set(values)) == len(values)

    # The row at the study's own cost is the study itself, to the last digit.
    metrics = compute_metrics(study.joined.equity, study.joined.trades, bars_per_year=365, seed=3)
    row = table.row(by_predicate=pl.col("headline"), named=True)
    assert row["sharpe"] == metrics.sharpe
    assert (row["sharpe_low"], row["sharpe_high"]) == metrics.sharpe_bootstrap
    assert row["cagr"] == metrics.cagr
    assert row["max_drawdown"] == metrics.max_drawdown


def test_scaled_costs_keep_their_proportions() -> None:
    costs = CostConfig(
        half_spread_bps=2.0, slippage=FixedSlippage(kind="fixed", bps=3.0), fee_bps=5.0
    )
    scaled = at_cost(costs, 20.0)
    assert (scaled.half_spread_bps, scaled.fee_bps) == (4.0, 10.0)
    assert scaled.slippage == FixedSlippage(kind="fixed", bps=6.0)
    assert total_bps(at_cost(costs, 0.0)) == 0
    assert at_cost(costs, 10.0) == costs


def test_a_study_without_costs_varies_the_fee() -> None:
    assert at_cost(CostConfig(), 5.0) == CostConfig(fee_bps=5.0)


@pytest.mark.parametrize(
    "costs", [CostConfig(slippage=RangeSlippage(kind="range", k=0.1)), CostConfig(fee_fixed=1.0)]
)
def test_costs_without_one_number_are_refused(costs: CostConfig) -> None:
    with pytest.raises(ValueError, match="cost table"):
        total_bps(costs)
