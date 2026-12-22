"""Time-series momentum: hold what has risen, sell what has fallen, sized by volatility."""

from decimal import Decimal

from evbt.config import TsmomConfig
from evbt.events import FillEvent, round_qty
from evbt.protocols import Context
from evbt.risk.vol_target import realized_vol, vol_target_weights
from evbt.strategy.base import BaseStrategy


class TimeSeriesMomentum(BaseStrategy):
    """Every ``rebalance_every`` moments, trade each asset to its target weight.

    The signal is the sign of the return from ``lookback + skip`` bars ago to ``skip``
    bars ago. The size comes from ``vol_target_weights``. Both use closes up to and
    including the bar that has just finished; the orders fill at the next open, so none
    of it is the future. An asset with too little history for either gets weight 0, and
    its share stays in cash.
    """

    def __init__(self, config: TsmomConfig, *, bars_per_year: float) -> None:
        self._config = config
        self._bars_per_year = bars_per_year
        self._moment = 0
        # Units ordered and not yet filled, negative for sales. Without this, an order
        # that fills slowly would be sent again at the next rebalance.
        self._on_the_way: dict[str, Decimal] = {}

    def on_fill(self, ctx: Context, fill: FillEvent) -> None:
        self._note(fill.symbol, -fill.qty if fill.side == "buy" else fill.qty)

    def on_bar(self, ctx: Context) -> None:
        due = self._moment % self._config.rebalance_every == 0
        self._moment += 1
        if due:
            for symbol, weight in self.target_weights(ctx).items():
                ctx.signal(symbol, weight)
                self._trade_to(ctx, symbol, weight)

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

    def _trade_to(self, ctx: Context, symbol: str, weight: float) -> None:
        close = ctx.history(symbol, ["close"], 1)["close"].item()
        held = ctx.positions.get(symbol, 0.0) + float(self._on_the_way.get(symbol, 0))
        units = weight * ctx.equity / close - held
        if (qty := round_qty(abs(units))) > 0:
            ctx.submit_order(symbol, "buy" if units > 0 else "sell", qty)
            self._note(symbol, qty if units > 0 else -qty)

    def _note(self, symbol: str, units: float) -> None:
        self._on_the_way[symbol] = self._on_the_way.get(symbol, Decimal(0)) + Decimal(
            repr(float(units))
        )
