"""Equal shares of the risk, against formulas and numbers worked out by hand."""

import math
import random
from collections.abc import Sequence

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evbt.risk.parity import (
    covariance,
    portfolio_vol,
    risk_parity_weights,
    risk_shares,
    scale_to_vol,
)

type Matrix = list[list[float]]


def cov_of(vols: Sequence[float], corr: Sequence[Sequence[float]]) -> Matrix:
    return [[a * b * corr[i][j] for j, b in enumerate(vols)] for i, a in enumerate(vols)]


@st.composite
def covariances(draw: st.DrawFn) -> Matrix:
    """What a few common causes and a cause of its own give each asset."""
    n = draw(st.integers(1, 8))
    size = st.floats(-1, 1)
    causes = [draw(st.lists(size, min_size=3, max_size=3)) for _ in range(n)]
    own = draw(st.lists(st.floats(0.05, 1), min_size=n, max_size=n))
    scale = draw(st.lists(st.floats(0.01, 3), min_size=n, max_size=n))
    return [
        [
            scale[i] * scale[j] * (math.sumprod(causes[i], causes[j]) + (own[i] if i == j else 0))
            for j in range(n)
        ]
        for i in range(n)
    ]


def test_the_covariance_is_the_sample_covariance_for_a_year() -> None:
    # Returns of A: 0.1, -0.1, mean 0. Of B: 0.2, 0, mean 0.1. Divided by 2 - 1.
    a, b = [100, 110, 99], [10, 12, 12]
    assert covariance([a, b], 10) == [
        pytest.approx([0.2, 0.2]),
        pytest.approx([0.2, 0.2]),
    ]


def test_two_uncorrelated_assets_match_the_formula() -> None:
    # Weights go with 1 / volatility: 1/0.1 to 1/0.4 is 4 to 1.
    weights = risk_parity_weights(cov_of([0.1, 0.4], [[1, 0], [0, 1]]))
    assert weights == pytest.approx([0.8, 0.2], abs=1e-9)


@pytest.mark.parametrize("corr", [-0.999999, -0.9, 0.5, 0.99])
def test_for_two_assets_the_correlation_does_not_matter(corr: float) -> None:
    weights = risk_parity_weights(cov_of([0.1, 0.4], [[1, corr], [corr, 1]]))
    assert weights == pytest.approx([0.8, 0.2], abs=1e-9)


def test_two_twins_get_less_than_a_loner() -> None:
    # Equal volatility; A and B move as one. With w for A and B and v for C, equal shares
    # mean w * 2w = v * v, so v = sqrt(2) * w and w = 1 / (2 + sqrt(2)).
    weights = risk_parity_weights(cov_of([0.2] * 3, [[1, 1, 0], [1, 1, 0], [0, 0, 1]]))
    twin = 1 / (2 + math.sqrt(2))
    assert weights == pytest.approx([twin, twin, math.sqrt(2) * twin], abs=1e-9)


@given(covariances())
def test_every_asset_carries_the_same_share_of_the_risk(cov: Matrix) -> None:
    weights = risk_parity_weights(cov)
    assert all(weight > 0 for weight in weights)
    assert math.fsum(weights) == pytest.approx(1)
    assert risk_shares(weights, cov) == pytest.approx([1 / len(cov)] * len(cov), abs=1e-6)


def test_risk_shares_by_hand() -> None:
    # Variance: 0.5² x 0.04 + 0.5² x 0.01 = 0.0125, of which the first is 0.01.
    assert risk_shares([0.5, 0.5], [[0.04, 0], [0, 0.01]]) == pytest.approx([0.8, 0.2])


@pytest.mark.parametrize(
    ("cov", "message"),
    [
        ([[0.04, 0.0], [0.0, 0.0]], "volatility of zero"),
        ([[0.04, -0.04], [-0.04, 0.04]], "cancel out"),
    ],
)
def test_without_risk_there_is_nothing_to_share(cov: Matrix, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        risk_parity_weights(cov)


def test_the_portfolio_is_scaled_to_the_volatility_asked_for() -> None:
    cov = cov_of([0.2, 0.2], [[1, 0], [0, 1]])
    # Half each: sqrt(2 x 0.25 x 0.04) = 0.1414.
    assert portfolio_vol([0.5, 0.5], cov) == pytest.approx(0.2 / math.sqrt(2))
    scaled = scale_to_vol([0.5, 0.5], cov, target_vol=0.1, max_gross=1)
    assert portfolio_vol(scaled, cov) == pytest.approx(0.1)
    assert scaled[0] == scaled[1]


def test_the_cap_comes_before_the_volatility() -> None:
    cov = cov_of([0.2, 0.2], [[1, 0], [0, 1]])
    assert scale_to_vol([0.5, 0.5], cov, target_vol=0.9, max_gross=1.5) == pytest.approx([0.75] * 2)
    assert scale_to_vol([-0.5, 0.5], cov, target_vol=0.9, max_gross=1) == pytest.approx([-0.5, 0.5])
    assert scale_to_vol([0.0, 0.0], cov, target_vol=0.9, max_gross=1) == [0, 0]


def test_the_search_does_not_overshoot() -> None:
    """Eight assets with two common causes, for which full Newton steps end below zero."""
    rng = random.Random(38)
    causes = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(8)]
    cov = [
        [math.sumprod(a, b) + 0.001 * (i == j) for j, b in enumerate(causes)]
        for i, a in enumerate(causes)
    ]
    weights = risk_parity_weights(cov)
    assert min(weights) > 0
    assert risk_shares(weights, cov) == pytest.approx([1 / 8] * 8, abs=1e-6)
