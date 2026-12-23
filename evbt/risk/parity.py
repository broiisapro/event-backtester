"""Sizes for a portfolio as a whole: equal shares of its risk, and a target volatility.

Assets are in the same order everywhere: in the prices, the covariances and the weights.
The sums are exact ones, so the results don't depend on a library for matrices.
"""

import math
from collections.abc import Sequence
from itertools import pairwise
from statistics import fmean

type _Matrix = Sequence[Sequence[float]]

_CLOSE_ENOUGH = 1e-9
_MOST_STEPS = 200
# Sizes stay near 1 unless assets cancel out. Then they grow without end.
_TOO_LARGE = 1e6


def covariance(closes: _Matrix, bars_per_year: float) -> list[list[float]]:
    """Yearly sample covariances of the bar-to-bar returns, from one row of closes per asset.

    Takes at least three closes each, oldest first, all at the same times.
    """
    moves = []
    for row in closes:
        returns = [new / old - 1 for old, new in pairwise(row)]
        mean = fmean(returns)
        moves.append([value - mean for value in returns])
    return [[math.sumprod(a, b) / (len(a) - 1) * bars_per_year for b in moves] for a in moves]


def portfolio_vol(weights: Sequence[float], cov: _Matrix) -> float:
    """The volatility of a portfolio with these weights."""
    variance = math.sumprod(weights, [math.sumprod(row, weights) for row in cov])
    return math.sqrt(max(variance, 0.0))


def risk_shares(weights: Sequence[float], cov: _Matrix) -> list[float]:
    """How much of the portfolio's variance each asset is responsible for. They add up to 1."""
    parts = [w * math.sumprod(row, weights) for w, row in zip(weights, cov, strict=True)]
    total = math.fsum(parts)
    return [part / total for part in parts]


def risk_parity_weights(cov: _Matrix) -> list[float]:
    """Weights above zero that add up to 1 and give every asset the same share of the risk.

    There is exactly one such portfolio. Before scaling, its sizes are where
    ``variance / 2 - sum(log(size))`` is smallest, and Newton's method finds that point from
    any start if the first steps are shortened. Volatilities are taken out first, so only
    correlations are left to solve for.

    ``ValueError`` if an asset has no volatility, or if assets cancel out completely.
    """
    n = len(cov)
    vols = [math.sqrt(cov[i][i]) for i in range(n)]
    if not all(vols):
        raise ValueError("an asset with a volatility of zero has no share of the risk")
    corr = [[cov[i][j] / (vols[i] * vols[j]) for j in range(n)] for i in range(n)]
    sizes = [1.0] * n
    for _ in range(_MOST_STEPS):
        slope = [math.sumprod(row, sizes) - 1 / size for row, size in zip(corr, sizes, strict=True)]
        # Each size times its slope is how far that asset's risk is from its share.
        if max(abs(a * b) for a, b in zip(sizes, slope, strict=True)) < _CLOSE_ENOUGH:
            weights = [size / vol for size, vol in zip(sizes, vols, strict=True)]
            total = math.fsum(weights)
            return [weight / total for weight in weights]
        curve = [[corr[i][j] + (i == j) / sizes[i] ** 2 for j in range(n)] for i in range(n)]
        step = _solve(curve, slope)
        length = math.sqrt(max(math.sumprod(slope, step), 0.0))
        # Shortened like this, a step never takes a size to zero or below.
        part = 1.0 if length < 0.25 else 1 / (1 + length)
        sizes = [size - part * change for size, change in zip(sizes, step, strict=True)]
        if max(sizes) > _TOO_LARGE:
            break
    raise ValueError("no equal shares of the risk: some of the assets cancel out")


def _solve(matrix: list[list[float]], right: Sequence[float]) -> list[float]:
    """``x`` with ``matrix @ x = right``, for a symmetric matrix with a positive diagonal."""
    n = len(right)
    rows = [[*row, value] for row, value in zip(matrix, right, strict=True)]
    for i in range(n):
        for below in range(i + 1, n):
            factor = rows[below][i] / rows[i][i]
            for k in range(i, n + 1):
                rows[below][k] -= factor * rows[i][k]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (rows[i][n] - math.sumprod(rows[i][i + 1 : n], x[i + 1 :])) / rows[i][i]
    return x


def scale_to_vol(
    weights: Sequence[float], cov: _Matrix, *, target_vol: float, max_gross: float
) -> list[float]:
    """The same portfolio, larger or smaller, so that its volatility is ``target_vol``.

    The absolute weights never add up to more than ``max_gross``, even if the volatility
    then stays below the target.
    """
    vol = portfolio_vol(weights, cov)
    gross = math.fsum(map(abs, weights))
    if gross == 0:
        return list(weights)
    factor = max_gross / gross if vol == 0 else min(target_vol / vol, max_gross / gross)
    return [weight * factor for weight in weights]
