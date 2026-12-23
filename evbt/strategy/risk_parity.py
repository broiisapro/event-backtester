"""Risk parity: hold every asset, each for the same share of the portfolio's risk."""

import polars as pl

from evbt.config import RiskParityConfig
from evbt.protocols import Context
from evbt.risk.parity import covariance, risk_parity_weights, scale_to_vol
from evbt.strategy.base import TargetWeights


class RiskParity(TargetWeights):
    """Long only. Every ``rebalance_every`` moments, trade to equal shares of the risk.

    The covariances come from the last ``vol_window`` returns, up to the bar that has just
    finished. An asset gets weight 0 until it has that much history, and again once more
    than a tenth of its bars in that time are missing, as when its prices have ended. A
    single missing bar counts as no change. The others share the risk among themselves,
    and the whole portfolio is then scaled to ``target_vol``.
    """

    def __init__(self, config: RiskParityConfig, *, bars_per_year: float) -> None:
        super().__init__(config.rebalance_every)
        self._config = config
        self._bars_per_year = bars_per_year

    def target_weights(self, ctx: Context) -> dict[str, float]:
        """The share of equity to hold in every asset of the universe, zero or more."""
        c = self._config
        weights = dict.fromkeys(ctx.universe(), 0.0)
        closes = self._closes(ctx)
        if closes:
            cov = covariance(list(closes.values()), self._bars_per_year)
            sizes = scale_to_vol(
                risk_parity_weights(cov), cov, target_vol=c.target_vol, max_gross=c.max_gross
            )
            weights.update(zip(closes, sizes, strict=True))
        return weights

    def _closes(self, ctx: Context) -> dict[str, list[float]]:
        """Closes at the same ``vol_window + 1`` moments, for each asset that can take part."""
        needed = self._config.vol_window + 1
        tables = {s: ctx.history(s, ["ts_close", "close"], needed) for s in ctx.universe()}
        moments = pl.concat([table.select("ts_close") for table in tables.values()])
        moments = moments.unique().sort("ts_close").tail(needed)
        found = {}
        for symbol, table in tables.items():
            missing = moments.join(table, on="ts_close", how="anti").height
            if table.height < needed or missing > needed // 10:
                continue
            row = moments.join_asof(table, on="ts_close")["close"].to_list()
            if min(row) < max(row):  # a price that never moves has no risk to share
                found[symbol] = row
        return found
