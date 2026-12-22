"""Assets join the universe when their prices begin, never before."""

import polars as pl

from evbt import schemas
from evbt.data.handler import BarHandler

DAY = 86_400_000_000


def test_asset_not_in_universe_before_first_bar() -> None:
    rows = [("OLD", 0), ("OLD", 1), ("OLD", 2), ("NEW", 2)]
    handler = BarHandler(
        pl.DataFrame(
            [
                (symbol, day * DAY, (day + 1) * DAY, 10.0, 11.0, 9.0, 10.0, 1.0)
                for symbol, day in rows
            ],
            schema=schemas.BARS,
            orient="row",
        )
    )
    assert handler.symbols() == ("NEW", "OLD")

    for _ in range(2):
        handler.next_event()
        now = handler.now
        assert now is not None
        assert handler.universe(now) == ("OLD",)
        assert handler.history("NEW", ["close"], 5, now).is_empty()

    handler.next_event()
    assert handler.now == 3 * DAY
    assert handler.universe(3 * DAY) == ("NEW", "OLD")
    # Asking about an earlier moment still leaves out what hadn't started by then.
    assert handler.universe(2 * DAY) == ("OLD",)
