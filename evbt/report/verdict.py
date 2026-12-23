"""What the numbers of a study allow anyone to say.

The rule is fixed here, before any result is known, and the wording follows from it. A
strategy survives only if all of these hold for its out-of-sample returns after costs:

- the 95 % interval of the Sharpe ratio is above zero, by Lo's formula;
- it is above zero by the block bootstrap too;
- the deflated Sharpe ratio is above 0.95.

If one fails, it doesn't survive. "Can't tell" is only for a study that has no such
numbers, because it is too short or never traded. A weak result isn't an unclear one.
"""

from dataclasses import dataclass
from typing import Literal

from evbt.eval.dsr import DeflatedSharpe
from evbt.eval.metrics import MIN_RETURNS_FOR_INTERVAL, Interval, Metrics

DSR_NEEDED = 0.95
SUSPICIOUS_SHARPE = 2.0


@dataclass(frozen=True, kw_only=True)
class Check:
    passed: bool
    text: str


@dataclass(frozen=True, kw_only=True)
class Verdict:
    kind: Literal["survives", "fails", "unclear"]
    title: str
    text: str
    checks: tuple[Check, ...] = ()
    warning: str | None = None


def decide(
    metrics: Metrics,
    deflated: DeflatedSharpe | None,
    *,
    cost: str,
    earlier_trials: int = 0,
    earlier_known: bool = False,
) -> Verdict:
    """The verdict. ``cost`` says what trading cost, for example ``10 bps per side``.

    ``earlier_trials`` is how many of the trials are from earlier studies, and
    ``earlier_known`` whether their Sharpe ratios are part of the spread.
    """
    if metrics.went_broke:
        return Verdict(
            kind="fails",
            title="The strategy doesn\u2019t survive",
            text=f"It lost all of its money out of sample, at {cost}.",
        )
    if (
        metrics.sharpe is None
        or metrics.sharpe_lo is None
        or metrics.sharpe_bootstrap is None
        or deflated is None
    ):
        return Verdict(
            kind="unclear", title="This study can\u2019t tell", text=_why_unclear(metrics)
        )

    checks = (
        _interval_check("Lo\u2019s formula", metrics.sharpe_lo),
        _interval_check("the block bootstrap", metrics.sharpe_bootstrap),
        Check(
            passed=deflated.probability > DSR_NEEDED,
            text=(
                f"The deflated Sharpe ratio is {_apart(deflated.probability, DSR_NEEDED)}, "
                f"{'above' if deflated.probability > DSR_NEEDED else 'not above'} "
                f"{DSR_NEEDED}. It counts {_settings(deflated.n_trials)}."
                + _earlier(earlier_trials, earlier_known)
            ),
        ),
    )
    survives = all(check.passed for check in checks)
    earned = f"Out of sample its Sharpe ratio is {signed(metrics.sharpe)} a year at {cost}"
    if survives:
        text = f"{earned}, and all three checks set beforehand hold."
    elif metrics.sharpe <= 0:
        text = f"{earned}. It didn't make up for its risk, let alone show skill."
    else:
        failed = ("", "one of the three", "two of the three", "none of the three")
        missing = sum(not check.passed for check in checks)
        holds = "holds" if missing == 3 else "fails" if missing == 1 else "fail"
        text = (
            f"{earned}, but {failed[missing]} checks set beforehand {holds}. "
            "A result like this is too likely to be luck."
        )
    return Verdict(
        kind="survives" if survives else "fails",
        title="The strategy survives" if survives else "The strategy doesn\u2019t survive",
        text=text,
        checks=checks,
        warning=(
            f"A Sharpe ratio above {SUSPICIOUS_SHARPE:g} after costs is more often a mistake "
            "in the test than a discovery. Look for the mistake first."
            if metrics.sharpe > SUSPICIOUS_SHARPE
            else None
        ),
    )


def signed(value: float, digits: int = 2) -> str:
    """A number with a real minus sign, and no minus on a zero."""
    text = f"{value:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", "\u2212")


def _interval_check(method: str, interval: Interval) -> Check:
    low, high = interval
    if low > 0:
        place = "all above zero"
    elif high < 0:
        place = "all below zero"
    else:
        place = "which includes zero"
    return Check(
        passed=low > 0,
        text=(
            f"By {method}, the 95 % interval of the Sharpe ratio runs from "
            f"{_apart(low, 0)} to {_apart(high, 0)}, {place}."
        ),
    )


def _apart(value: float, limit: float) -> str:
    """Two decimals, or as many as it takes to see which side of the limit it is on."""
    for digits in range(2, 7):
        if float(f"{value:.{digits}f}") != limit:
            return signed(value, digits)
    return signed(value, 6)


def _settings(n: int) -> str:
    return "the one setting tried" if n == 1 else f"all {n} settings tried"


def _earlier(n: int, known: bool) -> str:
    """The formula also needs the spread between the trials, not only their number."""
    if not n:
        return ""
    if known:
        return f" Of these, {n} {'is' if n == 1 else 'are'} from earlier studies."
    return (
        f" Of these, {n} {'is' if n == 1 else 'are'} from earlier studies and only raise the "
        "count. If the results of all of them were further apart than those of this study, "
        "the ratio is really lower."
    )


def _why_unclear(metrics: Metrics) -> str:
    if metrics.n_returns < MIN_RETURNS_FOR_INTERVAL:
        return (
            f"It has {metrics.n_returns} out-of-sample returns, and no interval worth the "
            f"name comes from fewer than {MIN_RETURNS_FOR_INTERVAL}."
        )
    if metrics.sharpe is None:
        return "The account never moved out of sample, so there is nothing to judge."
    return "The spread between the settings tried isn't known, so luck can't be ruled out."
