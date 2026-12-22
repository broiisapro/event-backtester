"""The same study at other trading costs.

The settings are the ones chosen on the train parts at the study's own costs, and they
stay the same in every row. The table therefore says what costs do to one fixed set of
decisions, not what a study at other costs would have chosen.
"""

import math
from collections.abc import Mapping

import polars as pl

from evbt.config import CostConfig, FixedSlippage, RunConfig, WalkForwardConfig
from evbt.eval.metrics import compute_metrics
from evbt.eval.walkforward import HandlerFactory, WalkForward, run_tests

COSTS = pl.Schema(
    {
        "bps": pl.Float64,
        "headline": pl.Boolean,
        "sharpe": pl.Float64,
        "sharpe_low": pl.Float64,
        "sharpe_high": pl.Float64,
        "cagr": pl.Float64,
        "total_return": pl.Float64,
        "max_drawdown": pl.Float64,
    }
)
"""One row per cost level, in the order of the config. ``bps`` is per side. The interval is
the bootstrap one."""


def total_bps(costs: CostConfig) -> float:
    """Spread, slippage and fee of one side together, in basis points.

    ``ValueError`` if that depends on the bar or on the size of the order, because then
    there is no single number to vary.
    """
    if not isinstance(costs.slippage, FixedSlippage):
        raise ValueError("the cost table needs fixed slippage, not one that follows the bar")
    if costs.fee_fixed:
        raise ValueError("the cost table can't vary a fixed fee per fill: set fee_fixed to 0")
    return math.fsum((costs.half_spread_bps, costs.slippage.bps, costs.fee_bps))


def at_cost(costs: CostConfig, bps: float) -> CostConfig:
    """The same costs, scaled to add up to ``bps`` per side.

    Spread, slippage and fee keep their proportions. If all are zero, it's all fee.
    """
    now = total_bps(costs)
    if bps == now:
        return costs
    if now == 0:
        return costs.model_copy(update={"fee_bps": bps})
    assert isinstance(costs.slippage, FixedSlippage)
    share = bps / now
    return costs.model_copy(
        update={
            "half_spread_bps": costs.half_spread_bps * share,
            "slippage": FixedSlippage(kind="fixed", bps=costs.slippage.bps * share),
            "fee_bps": costs.fee_bps * share,
        }
    )


def cost_table(
    config: WalkForwardConfig, study: WalkForward, make_handler: HandlerFactory
) -> pl.DataFrame:
    """Run the test parts again at every cost level, with the settings already chosen."""
    headline = total_bps(config.run.costs)
    rows = []
    for bps in config.cost_levels_bps:

        def config_for(
            setting: Mapping[str, bool | int | float | str], bps: float = bps
        ) -> RunConfig:
            run = config.run_for(setting)
            return run.model_copy(update={"costs": at_cost(run.costs, bps)})

        joined = run_tests(config_for, study.windows, study.chosen, make_handler)
        metrics = compute_metrics(
            joined.equity,
            joined.trades,
            bars_per_year=config.run.bars_per_year,
            seed=config.run.seed,
        )
        low, high = metrics.sharpe_bootstrap or (None, None)
        rows.append(
            (
                bps,
                bps == headline,
                metrics.sharpe,
                low,
                high,
                metrics.cagr,
                metrics.total_return,
                metrics.max_drawdown,
            )
        )
    return pl.DataFrame(rows, schema=COSTS, orient="row")
