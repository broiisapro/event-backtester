"""Order-book runs are compared on the same footing, with numbers worked out by hand."""

from decimal import Decimal
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from evbt.cli import build_app
from evbt.config import L2RunConfig, load_config
from evbt.eval.compare import CompareError, Middles, compare, fill_quality, replay, to_markdown
from evbt.events import Instrument, TradePrint
from evbt.runs import run_to_folder
from evbt.schemas import TRADES
from evbt.synth import synth_book
from tests.test_data_l2 import DAY, EXCHANGE, MIDNIGHT, as_row, save

CONFIGS = Path(__file__).parent.parent / "configs"
SECOND = 1_000_000


def config(fills: dict[str, object], **changes: object) -> L2RunConfig:
    base = load_config(CONFIGS / "obi_naive.yaml", L2RunConfig).model_dump()
    base["data"]["seconds"] = 600
    base["execution"]["fills"] = fills
    return L2RunConfig.model_validate(base | changes)


NAIVE = {"kind": "naive"}
QUEUES = [{"kind": "queue", "cancels_ahead": share} for share in (0, "proportional", 1)]


@pytest.fixture(scope="module")
def folders(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    base = tmp_path_factory.mktemp("runs")
    made = []
    for i, fills in enumerate([NAIVE, *QUEUES]):
        made.append(base / str(i))
        run_to_folder(config(fills), made[-1])
    return made


def fills(*rows: tuple[int, str, float, float, float, int]) -> pl.DataFrame:
    """Trades from (order_id, side, qty, price, middle, ts)."""
    return pl.DataFrame(
        [
            (i, order, "A", side, qty, price, middle, 0.0, 0, ts, ts)
            for i, (order, side, qty, price, middle, ts) in enumerate(rows, start=1)
        ],
        schema={name: (pl.Float64 if t.is_decimal() else t) for name, t in TRADES.items()},
        orient="row",
    ).cast(dict(TRADES))  # type: ignore[arg-type]


# The numbers


def test_the_move_after_a_fill_is_worked_out_by_side() -> None:
    # The middle is 100, falls to 99 after 1 s and rises to 102 after 10 s.
    middles = {
        "A": Middles(
            np.array([0, SECOND, 10 * SECOND, 100 * SECOND]), np.array([100.0, 99.0, 102.0, 102.0])
        )
    }
    trades = fills((1, "buy", 1.0, 99.5, 100.0, 0))
    found = fill_quality(trades, {1: 1.0}, middles, horizons_s=(1, 10))
    assert found.kept_bps == pytest.approx(50)
    assert [move.bps for move in found.moves] == pytest.approx([-100, 200])
    sold = fill_quality(
        fills((1, "sell", 1.0, 100.5, 100.0, 0)), {1: 1.0}, middles, horizons_s=(1, 10)
    )
    assert sold.kept_bps == pytest.approx(50)
    assert [move.bps for move in sold.moves] == pytest.approx([100, -200])


def test_larger_fills_weigh_more() -> None:
    middles = {"A": Middles(np.array([0, SECOND, 9 * SECOND]), np.array([100.0, 101.0, 101.0]))}
    trades = fills((1, "buy", 3.0, 100.0, 100.0, 0), (2, "sell", 1.0, 100.0, 100.0, 0))
    found = fill_quality(trades, {1: 3.0, 2: 1.0}, middles, horizons_s=(1,))
    assert found.moves[0].bps == pytest.approx((3 * 100 - 100) / 4)


def test_a_fill_too_close_to_the_end_has_no_later_price() -> None:
    middles = {"A": Middles(np.array([0, 5 * SECOND]), np.array([100.0, 101.0]))}
    trades = fills((1, "buy", 1.0, 100.0, 100.0, 0), (2, "buy", 1.0, 101.0, 101.0, 5 * SECOND))
    moves = fill_quality(trades, {1: 1.0, 2: 1.0}, middles, horizons_s=(1, 5, 6)).moves
    assert [move.fills for move in moves] == [1, 1, 0]
    assert moves[0].bps == pytest.approx(0)
    assert moves[2].bps is None


def test_orders_that_never_filled_count() -> None:
    middles = {"A": Middles(np.array([0]), np.array([100.0]))}
    trades = fills((1, "buy", 0.5, 100.0, 100.0, 0), (1, "buy", 0.5, 100.0, 100.0, 0))
    found = fill_quality(trades, {1: 2.0, 2: 1.0, 3: 1.0}, middles)
    assert (found.orders, found.orders_filled) == (3, 1)
    assert found.share_filled == pytest.approx(0.25)


def test_a_run_without_fills_has_no_averages() -> None:
    found = fill_quality(TRADES.to_frame(), {1: 1.0}, {})
    assert found.share_filled == 0
    assert found.kept_bps is None
    assert all(move.bps is None for move in found.moves)


# Replaying


def test_a_replay_is_the_run(folders: list[Path]) -> None:
    again = replay(config(NAIVE))
    assert again.trades.equals(pl.read_parquet(folders[0] / "trades.parquet"))
    assert set(again.trades["order_id"]) <= set(again.sent)
    # The middle just before a fill is the one the broker wrote down, or the book had not
    # changed since: never one from later.
    middles = again.middles["SYN-A"]
    before = np.searchsorted(middles.ts, again.trades["ts"].to_numpy(), side="left") - 1
    written = again.trades["ref_price"].cast(pl.Float64).to_numpy()
    assert np.allclose(middles.price[before], written)


def test_a_folder_changed_afterwards_is_noticed(folders: list[Path], tmp_path: Path) -> None:
    for file in folders[0].iterdir():
        (tmp_path / file.name).write_bytes(file.read_bytes())
    trades = pl.read_parquet(tmp_path / "trades.parquet")
    trades.head(5).write_parquet(tmp_path / "trades.parquet")
    with pytest.raises(CompareError, match="gives other trades"):
        compare([tmp_path, folders[1]])


# Comparing


@pytest.mark.parametrize(
    ("changes", "named"),
    [({"seed": 8}, "seed"), ({"execution": {"delay_us": 0}}, "execution.delay_us")],
)
def test_runs_that_differ_in_more_than_the_fills_are_refused(
    folders: list[Path], tmp_path: Path, changes: dict[str, object], named: str
) -> None:
    run_to_folder(config(QUEUES[0], **changes), tmp_path / "other")
    with pytest.raises(CompareError, match=named):
        compare([folders[0], tmp_path / "other"])


def test_a_run_on_bars_is_refused(folders: list[Path], tmp_path: Path) -> None:
    code, output = evbt("run", CONFIGS / "tsmom_synthetic.yaml", "--out", tmp_path / "bars")
    assert code == 0, output
    with pytest.raises(CompareError, match="order book"):
        compare([folders[0], tmp_path / "bars"])


def test_waiting_in_a_queue_fills_fewer_orders(folders: list[Path]) -> None:
    naive, behind, _, ahead = compare(folders)
    assert naive.quality.share_filled > ahead.quality.share_filled
    assert ahead.quality.share_filled >= behind.quality.share_filled
    assert len({row.name for row in (naive, behind, ahead)}) == 3


def evbt(*arguments: str | Path) -> tuple[int, str]:
    result = CliRunner().invoke(build_app(), [str(argument) for argument in arguments])
    return result.exit_code, result.output


def test_the_command_prints_the_table(folders: list[Path]) -> None:
    code, output = evbt("compare", *folders)
    assert code == 0, output
    assert to_markdown(compare(folders)) in output
    for words in ("Orders sent", "Share filled", "Gain", "after 10 s"):
        assert words in output


def recorded_runs(base: Path) -> tuple[Path, list[Path], list[str], list[str]]:
    """Two runs on made-up messages, in files as a recording has them, and the rows."""
    instrument = Instrument(symbol="BTCUSD", tick_size=Decimal("0.01"), lot_size=Decimal("1E-8"))
    book: list[str] = []
    trades: list[str] = []
    for event in synth_book(instrument, MIDNIGHT, 600, 7):
        (trades if isinstance(event, TradePrint) else book).extend(as_row(event, instrument))
    data = base / "data"
    save(data, book, trades, hours=1)
    recorded = {"kind": "tardis", "exchange": EXCHANGE, "symbol": "BTCUSD", "date": DAY}
    runs = []
    for i, how in enumerate([NAIVE, QUEUES[0]]):
        settings = config(how).model_dump() | {"data": recorded}
        runs.append(base / str(i))
        run_to_folder(L2RunConfig.model_validate(settings), runs[-1], data=data)
    return data, runs, book, trades


def test_recorded_books_are_compared_with_their_data_folder(tmp_path: Path) -> None:
    data, runs, _, _ = recorded_runs(tmp_path)
    code, output = evbt("compare", *runs, "--data", data)
    assert code == 0, output
    naive, queued = compare(runs, data=data)
    assert naive.quality.share_filled > queued.quality.share_filled > 0
    code, output = evbt("compare", *runs)
    assert code == 2
    assert "data folder" in output


def test_recorded_data_that_changed_after_the_last_fill_is_refused(tmp_path: Path) -> None:
    _, runs, book, trades = recorded_runs(tmp_path)
    last_fill = max(pl.read_parquet(run / "trades.parquet")["exec_ts"].max() for run in runs)  # type: ignore[type-var]
    times = [int(row.split(",")[3]) for row in book]
    assert times[-1] > last_fill  # type: ignore[operator]
    # The last book row again, a little later and with another size: no fill can change.
    cells = book[-1].split(",")
    cells[2] = cells[3] = str(times[-1] + 1)
    cells[-1] = str(Decimal(cells[-1]) + 1)
    changed = tmp_path / "changed"
    save(changed, [*book, ",".join(cells)], trades, hours=1)
    code, output = evbt("compare", *runs, "--data", changed)
    assert code == 2, output
    assert "other data" in output
    assert "| Gain" not in output


def test_another_equity_with_the_same_trades_is_noticed(
    folders: list[Path], tmp_path: Path
) -> None:
    for file in folders[0].iterdir():
        (tmp_path / file.name).write_bytes(file.read_bytes())
    equity = pl.read_parquet(tmp_path / "equity.parquet")
    equity.head(equity.height - 1).write_parquet(tmp_path / "equity.parquet")
    with pytest.raises(CompareError, match="other equity"):
        compare([tmp_path, folders[1]])


def test_runs_on_either_core_are_compared(folders: list[Path], tmp_path: Path) -> None:
    # Only the manifest says cpp, so this needs no compiled part. That both cores write the
    # same tables is tested elsewhere.
    for file in folders[1].iterdir():
        (tmp_path / file.name).write_bytes(file.read_bytes())
    manifest = (tmp_path / "manifest.json").read_text(encoding="utf-8")
    assert manifest.count('"core": "python"') == 1
    (tmp_path / "manifest.json").write_text(
        manifest.replace('"core": "python"', '"core": "cpp"'), encoding="utf-8"
    )
    assert compare([folders[0], tmp_path]) == compare(folders[:2])


def test_the_folder_of_a_study_is_refused_in_one_line(folders: list[Path], tmp_path: Path) -> None:
    root = CONFIGS.parent
    code, output = evbt(
        "walkforward", root / "scripts" / "phase1_study.yaml", "--out", tmp_path / "study"
    )
    assert code == 0, output
    code, output = evbt("compare", folders[0], tmp_path / "study")
    assert code == 2
    assert "isn't a run on an order book" in output
    assert len(output.strip().splitlines()) == 1


def test_the_published_table_is_what_the_command_prints(tmp_path: Path) -> None:
    page = CONFIGS.parent / "docs" / "results" / "order-book-made-up.md"
    base = load_config(CONFIGS / "obi_queue.yaml", L2RunConfig).model_dump()
    runs = []
    for i, how in enumerate([NAIVE, *QUEUES]):
        base["execution"]["fills"] = how
        runs.append(tmp_path / str(i))
        run_to_folder(L2RunConfig.model_validate(base), runs[-1])
    assert to_markdown(compare(runs)) in page.read_text(encoding="utf-8")


def test_the_command_says_what_is_wrong(folders: list[Path], tmp_path: Path) -> None:
    assert evbt("compare", folders[0])[0] == 2
    code, output = evbt("compare", folders[0], tmp_path / "none")
    assert code == 2
    assert "manifest.json" in output
