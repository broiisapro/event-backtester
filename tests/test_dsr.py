"""The deflated Sharpe ratio, checked against the example its authors published.

Source: Bailey and López de Prado, "The Deflated Sharpe Ratio: Correcting for
Selection Bias, Backtest Overfitting and Non-Normality", Journal of Portfolio
Management 40(5), 2014. The section "A numerical example" (pages 9 and 10 of the
authors' copy, https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf) has a
yearly Sharpe of 2.5, a variance of 1/2 across the trials' yearly Sharpes, 5 years
of 250 daily returns, skewness -3 and kurtosis 10.
"""

import math

import numpy as np
import pytest

from evbt.eval.dsr import deflated_sharpe, deflated_sharpe_from_returns, expected_max_sharpe

DAYS = 250
SHARPE = 2.5 / math.sqrt(DAYS)
VARIANCE = 0.5 / DAYS


def test_dsr_matches_published_example() -> None:
    result = deflated_sharpe(
        SHARPE, n_returns=1250, skew=-3, kurtosis=10, n_trials=100, trials_variance=VARIANCE
    )
    assert round(result.threshold, 4) == 0.1132
    assert round(result.probability, 4) == 0.9004

    fewer_trials = deflated_sharpe(
        SHARPE, n_returns=1250, skew=-3, kurtosis=10, n_trials=46, trials_variance=VARIANCE
    )
    assert round(fewer_trials.probability, 4) == 0.9505

    normal_returns = deflated_sharpe(
        SHARPE, n_returns=1250, skew=0, kurtosis=3, n_trials=88, trials_variance=VARIANCE
    )
    assert round(normal_returns.probability, 4) == 0.9505


@pytest.mark.parametrize(("skew", "excess"), [(-3, 7), (0, 0)])
def test_excess_kurtosis_is_refused(skew: float, excess: float) -> None:
    # The published example and a normal curve, each with 3 taken off by mistake.
    with pytest.raises(ValueError, match="excess kurtosis"):
        deflated_sharpe(
            SHARPE,
            n_returns=1250,
            skew=skew,
            kurtosis=excess,
            n_trials=100,
            trials_variance=VARIANCE,
        )


def test_yearly_sharpe_does_not_give_the_published_value() -> None:
    result = deflated_sharpe(
        2.5, n_returns=1250, skew=-3, kurtosis=10, n_trials=100, trials_variance=VARIANCE
    )
    assert round(result.probability, 4) != 0.9004
    assert result.probability > 0.9999


def test_threshold_is_the_expected_best_of_n_worthless_trials() -> None:
    # Independent of the formula: draw 100 Sharpes around zero, keep the best, repeat.
    draws = np.random.default_rng(7).normal(0.0, math.sqrt(VARIANCE), size=(50_000, 100))
    assert expected_max_sharpe(100, VARIANCE) == pytest.approx(draws.max(axis=1).mean(), rel=0.02)


def test_more_trials_lower_the_result() -> None:
    values = [
        deflated_sharpe(
            SHARPE, n_returns=1250, skew=-3, kurtosis=10, n_trials=n, trials_variance=VARIANCE
        ).probability
        for n in (1, 2, 3, 12, 100, 1000)
    ]
    assert values == sorted(values, reverse=True)
    assert len(set(values)) == len(values)


def test_one_trial_needs_no_deflation() -> None:
    assert expected_max_sharpe(1, 0.0) == 0.0


def test_from_returns_works_out_the_moments_itself() -> None:
    returns = np.random.default_rng(3).standard_t(5, size=900) * 0.01 + 0.0005
    trials = [0.01, 0.05, -0.02, 0.03]
    centred = returns - returns.mean()
    spread = math.sqrt((centred**2).mean())
    expected = deflated_sharpe(
        returns.mean() / returns.std(ddof=1),
        n_returns=900,
        skew=(centred**3).mean() / spread**3,
        kurtosis=(centred**4).mean() / spread**4,
        n_trials=4,
        trials_variance=np.var(trials, ddof=1),
    )
    result = deflated_sharpe_from_returns(returns, trials)
    assert result.probability == pytest.approx(expected.probability, abs=1e-12)
    assert result.threshold == pytest.approx(expected.threshold, abs=1e-12)
    assert result.n_trials == 4


def test_earlier_studies_count_as_trials() -> None:
    returns = np.random.default_rng(3).normal(0.0005, 0.01, size=900)
    trials = [0.01, 0.05, -0.02, 0.03]
    alone = deflated_sharpe_from_returns(returns, trials)
    with_earlier = deflated_sharpe_from_returns(returns, trials, earlier_trials=12)
    assert with_earlier.n_trials == 16
    assert with_earlier.probability < alone.probability


@pytest.mark.parametrize(
    ("returns", "trials", "message"),
    [
        ([], [0.1, 0.2], "at least 2 returns"),
        ([0.01], [0.1, 0.2], "at least 2 returns"),
        ([0.0, 0.0, 0.0], [0.1, 0.2], "never change"),
        ([0.01, 0.01, 0.01], [0.1, 0.2], "never change"),
        ([0.01, float("nan"), 0.02], [0.1, 0.2], "finite"),
        ([0.01, 0.03, 0.02], [], "no trials"),
        ([0.01, 0.03, 0.02], [0.1, float("nan")], "finite"),
    ],
)
def test_returns_that_have_no_answer_are_refused(
    returns: list[float], trials: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        deflated_sharpe_from_returns(returns, trials)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"n_trials": 0}, "n_trials"),
        ({"n_returns": 1}, "n_returns"),
        ({"trials_variance": -0.1}, "trials_variance"),
        ({"trials_variance": float("nan")}, "trials_variance"),
        ({"sharpe": float("inf")}, "finite"),
    ],
)
def test_impossible_inputs_are_refused(change: dict[str, float], message: str) -> None:
    inputs = {
        "sharpe": SHARPE,
        "n_returns": 1250,
        "skew": -3,
        "kurtosis": 10,
        "n_trials": 100,
        "trials_variance": VARIANCE,
    }
    with pytest.raises(ValueError, match=message):
        deflated_sharpe(**{**inputs, **change})  # type: ignore[arg-type]
