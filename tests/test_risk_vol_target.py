"""Position sizes against numbers worked out by hand."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evbt.risk.vol_target import realized_vol, vol_target_weights


def test_volatility_is_the_sample_deviation_of_returns_for_a_year() -> None:
    # Returns -10 % and +10 %: mean 0, variance (0.01 + 0.01) / (2 - 1) = 0.02.
    assert realized_vol([110, 99, 108.9], 1) == pytest.approx(math.sqrt(0.02))
    assert realized_vol([110, 99, 108.9], 365) == pytest.approx(math.sqrt(0.02 * 365))


def test_weights_by_hand() -> None:
    # A: -1 x 0.1 / 0.2 / 2 = -0.25. B: 1 x 0.1 / 0.4 / 2 = 0.125.
    weights = vol_target_weights(
        {"A": -1.0, "B": 1.0}, {"A": 0.2, "B": 0.4}, target_vol=0.1, max_gross=1.0
    )
    assert weights == pytest.approx({"A": -0.25, "B": 0.125})


def test_the_cap_scales_everything_by_the_same_factor() -> None:
    # The absolute weights add up to 0.375, so a cap of 0.15 is a factor of 0.4.
    weights = vol_target_weights(
        {"A": -1.0, "B": 1.0}, {"A": 0.2, "B": 0.4}, target_vol=0.1, max_gross=0.15
    )
    assert weights == pytest.approx({"A": -0.1, "B": 0.05})


def test_an_asset_without_a_volatility_gets_nothing_and_leaves_its_share_in_cash() -> None:
    weights = vol_target_weights(
        {"A": 1.0, "B": 0.0, "C": 1.0},
        {"A": 0.2, "B": None, "C": 0.0},
        target_vol=0.1,
        max_gross=1.0,
    )
    assert weights == pytest.approx({"A": 0.1 / 0.2 / 3, "B": 0.0, "C": 0.0})
    assert vol_target_weights({}, {}, target_vol=0.1, max_gross=1.0) == {}


@given(
    st.lists(st.tuples(st.sampled_from([-1.0, 0.0, 1.0]), st.floats(1e-4, 5)), max_size=12),
    st.floats(0.1, 3),
)
def test_the_cap_always_holds_and_directions_stay(
    assets: list[tuple[float, float]], max_gross: float
) -> None:
    signals = {f"S{i}": signal for i, (signal, _) in enumerate(assets)}
    vols = {f"S{i}": vol for i, (_, vol) in enumerate(assets)}
    weights = vol_target_weights(signals, vols, target_vol=0.2, max_gross=max_gross)
    assert sum(map(abs, weights.values())) <= max_gross * (1 + 1e-12)
    assert all(weights[s] * signals[s] >= 0 for s in signals)
