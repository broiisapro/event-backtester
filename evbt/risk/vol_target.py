"""Position sizes that aim for the same volatility in every asset."""

import math
from collections.abc import Mapping, Sequence
from itertools import pairwise
from statistics import stdev


def realized_vol(closes: Sequence[float], bars_per_year: float) -> float:
    """Yearly volatility of the bar-to-bar returns: their sample standard deviation, scaled.

    Takes at least three closes, oldest first.
    """
    returns = [new / old - 1 for old, new in pairwise(closes)]
    return stdev(returns) * math.sqrt(bars_per_year)


def vol_target_weights(
    signals: Mapping[str, float],
    vols: Mapping[str, float | None],
    *,
    target_vol: float,
    max_gross: float,
) -> dict[str, float]:
    """Each asset's share of equity: ``signal * target_vol / vol``, divided by the asset count.

    Every asset in ``signals`` counts, including those that end up with nothing, so a
    new asset doesn't make the others larger. An asset without a volatility, or with a
    volatility of zero, gets 0. If the absolute weights add up to more than
    ``max_gross``, all are scaled down by the same factor.
    """
    weights = {}
    for symbol, signal in signals.items():
        vol = vols[symbol]
        weights[symbol] = signal * target_vol / vol / len(signals) if vol else 0.0
    gross = math.fsum(abs(weight) for weight in weights.values())
    if gross > max_gross:
        weights = {symbol: weight * max_gross / gross for symbol, weight in weights.items()}
    return weights
