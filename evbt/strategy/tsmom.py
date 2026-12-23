"""Time-series momentum: hold what has risen, sell what has fallen, sized by volatility."""

from evbt.config import TsmomConfig
from evbt.protocols import Context
from evbt.risk.vol_target import realized_vol, vol_target_weights
from evbt.strategy.base import TargetWeights


class TimeSeriesMomentum(TargetWeights):
    """Every ``rebalance_every`` moments, trade each asset to its target weight.

    The signal is the sign of the return from ``lookback + skip`` bars ago to ``skip``
    bars ago. The size comes from ``vol_target_weights``. Both use closes up to and
    including the bar that has just finished; the orders fill at the next open, so none
    of it is the future. An asset with too little history for either gets weight 0, and
    its share stays in cash.
    """

    def __init__(self, config: TsmomConfig, *, bars_per_year: float) -> None:
        super().__init__(config.rebalance_every)
        self._config = config
        self._bars_per_year = bars_per_year

    def target_weights(self, ctx: Context) -> dict[str, float]:
        """The share of equity to hold in every asset of the universe, negative for short."""
        c = self._config
        needed = max(c.lookback + c.skip, c.vol_window) + 1
        signals: dict[str, float] = {}
        vols: dict[str, float | None] = {}
        for symbol in ctx.universe():
            closes = ctx.history(symbol, ["close"], needed)["close"].to_list()
            if len(closes) < needed:
                signals[symbol], vols[symbol] = 0.0, None
                continue
            new, old = closes[-1 - c.skip], closes[-1 - c.skip - c.lookback]
            signal = float((new > old) - (new < old))
            signals[symbol] = signal if c.allow_short else max(signal, 0.0)
            vols[symbol] = realized_vol(closes[-1 - c.vol_window :], self._bars_per_year)
        return vol_target_weights(signals, vols, target_vol=c.target_vol, max_gross=c.max_gross)
