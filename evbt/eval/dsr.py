"""The deflated Sharpe ratio of Bailey and López de Prado (2014).

Try enough settings and one of them looks good by luck. The deflated Sharpe ratio
is the probability that the true Sharpe of the chosen one is above zero, given how
many settings were tried, how far their results were spread, how long the sample is
and how far its returns are from a normal curve.

Source: "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest
Overfitting and Non-Normality", Journal of Portfolio Management 40(5), equation 2.

Two inputs are easy to get wrong, and both make a result look better than it is:
every Sharpe here is **per bar**, never per year, and the kurtosis is the plain one,
3 for a normal curve, never the excess.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri


@dataclass(frozen=True, kw_only=True)
class DeflatedSharpe:
    """``probability`` that the true Sharpe is above zero, and what went into it.

    ``threshold`` is the per-bar Sharpe the best of ``n_trials`` worthless settings
    would be expected to show.
    """

    probability: float
    threshold: float
    sharpe: float
    n_returns: int
    skew: float
    kurtosis: float
    n_trials: int
    trials_variance: float


def expected_max_sharpe(n_trials: int, trials_variance: float) -> float:
    """The best per-bar Sharpe to expect from ``n_trials`` settings that are all worthless.

    ``trials_variance`` is the variance of the trials' per-bar Sharpes. With a single
    trial nothing was chosen, so the answer is 0; the formula itself has no value there.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be at least 1, got {n_trials}")
    if not (math.isfinite(trials_variance) and trials_variance >= 0):
        raise ValueError(
            f"trials_variance must be a finite number, zero or more, got {trials_variance}"
        )
    if n_trials == 1:
        return 0.0
    gamma = float(np.euler_gamma)
    best = (1 - gamma) * ndtri(1 - 1 / n_trials) + gamma * ndtri(1 - 1 / (n_trials * math.e))
    return math.sqrt(trials_variance) * float(best)


def deflated_sharpe(
    sharpe: float,
    *,
    n_returns: int,
    skew: float,
    kurtosis: float,
    n_trials: int,
    trials_variance: float,
) -> DeflatedSharpe:
    """The deflated Sharpe ratio from its parts.

    ``sharpe`` and ``trials_variance`` are per bar. ``kurtosis`` is 3 for a normal
    curve. ``n_trials`` counts every setting that was tried, not only the good ones.
    """
    if not all(math.isfinite(value) for value in (sharpe, skew, kurtosis)):
        raise ValueError(
            f"sharpe, skew and kurtosis must be finite, got {sharpe}, {skew} and {kurtosis}"
        )
    if n_returns < 2:
        raise ValueError(f"n_returns must be at least 2, got {n_returns}")
    # No set of numbers has a kurtosis below 1 + skew². The excess often does.
    lowest = 1 + skew**2
    if kurtosis < lowest - 1e-9 * lowest:
        raise ValueError(
            f"a kurtosis of {kurtosis} is impossible with a skewness of {skew}: "
            f"it is at least {lowest}. Was the excess kurtosis passed? Add 3 to it."
        )
    threshold = expected_max_sharpe(n_trials, trials_variance)
    spread = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2
    if spread <= 0:
        raise ValueError(
            f"the Sharpe of {sharpe} has no standard error with "
            f"a skewness of {skew} and a kurtosis of {kurtosis}"
        )
    score = (sharpe - threshold) * math.sqrt(n_returns - 1) / math.sqrt(spread)
    return DeflatedSharpe(
        probability=float(ndtr(score)),
        threshold=threshold,
        sharpe=float(sharpe),
        n_returns=n_returns,
        skew=float(skew),
        kurtosis=float(kurtosis),
        n_trials=n_trials,
        trials_variance=float(trials_variance),
    )


def deflated_sharpe_from_returns(
    returns: Sequence[float] | NDArray[np.float64],
    trial_sharpes: Sequence[float] | NDArray[np.float64],
    *,
    earlier_trials: int = 0,
) -> DeflatedSharpe:
    """The deflated Sharpe ratio of the per-bar ``returns`` of the chosen strategy.

    ``trial_sharpes`` holds the per-bar Sharpe of every setting that was tried, the
    chosen one included. ``earlier_trials`` counts settings tried in earlier studies
    on the same question, whose Sharpes aren't at hand.
    """
    values = np.asarray(returns, dtype=np.float64)
    trials = np.asarray(trial_sharpes, dtype=np.float64)
    if values.size < 2:
        raise ValueError(f"a Sharpe needs at least 2 returns, got {values.size}")
    if trials.size == 0:
        raise ValueError("no trials: pass the Sharpe of every setting that was tried")
    if earlier_trials < 0:
        raise ValueError(f"earlier_trials can't be negative, got {earlier_trials}")
    if trials.size == 1 and earlier_trials > 0:
        raise ValueError("the spread of the trials is unknown from the Sharpe of only one")
    if not (np.isfinite(values).all() and np.isfinite(trials).all()):
        raise ValueError("returns and trial Sharpes must be finite")
    if np.ptp(values) == 0:
        raise ValueError("the returns never change, so they have no Sharpe")

    centred = values - values.mean()
    variance = float(np.mean(centred**2))
    return deflated_sharpe(
        float(values.mean() / values.std(ddof=1)),
        n_returns=values.size,
        skew=float(np.mean(centred**3)) / variance**1.5,
        kurtosis=float(np.mean(centred**4)) / variance**2,
        n_trials=trials.size + earlier_trials,
        trials_variance=float(trials.var(ddof=1)) if trials.size > 1 else 0.0,
    )
