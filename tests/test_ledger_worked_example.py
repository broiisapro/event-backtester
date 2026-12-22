"""One short trade from a real run, worked out again from the bars alone.

Nothing here imports the broker or the ledger: only the files that ``evbt run`` wrote, the
prices, and the settings of ``configs/tsmom_synthetic.yaml`` written out as numbers.
"""

import datetime as dt
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from evbt.cli import build_app
from evbt.config import RunConfig, load_config
from evbt.runs import open_prices
from evbt.synth import day_start

ROOT = Path(__file__).parent.parent
CONFIG = ROOT / "configs" / "tsmom_synthetic.yaml"
SYMBOL = "SYN-G"
SOLD, BOUGHT = day_start(dt.date(2015, 7, 17)), day_start(dt.date(2015, 7, 24))


def test_a_short_trade_matches_the_sums_on_the_execution_page(tmp_path: Path) -> None:
    result = CliRunner().invoke(build_app(), ["run", str(CONFIG), "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    trades = pl.read_parquet(tmp_path / "trades.parquet").filter(symbol=SYMBOL)
    booked = pl.read_parquet(tmp_path / "ledger.parquet").filter(symbol=SYMBOL, kind="fill")
    bars = open_prices(load_config(CONFIG, RunConfig)).bars.filter(symbol=SYMBOL)

    sale = trades.row(by_predicate=pl.col("exec_ts") == SOLD, named=True)
    purchase = trades.row(by_predicate=pl.col("exec_ts") == BOUGHT, named=True)
    assert (sale["side"], purchase["side"]) == ("sell", "buy")
    assert purchase["fill_id"] == trades.filter(pl.col("fill_id") > sale["fill_id"])["fill_id"][0]

    # What was held before the sale, from the trades alone. The sale closes that first.
    earlier = trades.filter(pl.col("fill_id") < sale["fill_id"])
    held = sum(
        float(q) if s == "buy" else -float(q) for s, q in earlier.select("side", "qty").rows()
    )
    sold, bought = float(sale["qty"]), float(purchase["qty"])
    short = sold - held
    assert 0 < held < sold
    assert short < bought

    # The price: the open, worse by 2 bps and by a fiftieth of the bar's range.
    first = bars.row(by_predicate=pl.col("ts_open") == SOLD, named=True)
    second = bars.row(by_predicate=pl.col("ts_open") == BOUGHT, named=True)
    sale_price = first["open"] - 0.0002 * first["open"] - 0.02 * (first["high"] - first["low"])
    purchase_price = (
        second["open"] + 0.0002 * second["open"] + 0.02 * (second["high"] - second["low"])
    )
    # The fee: 8 bps of what changed hands. The gain: sold high, bought back lower.
    sale_fee, purchase_fee = 0.0008 * sold * sale_price, 0.0008 * bought * purchase_price
    gain = short * (sale_price - purchase_price)

    assert float(sale["price"]) == pytest.approx(sale_price, rel=0, abs=1e-9)
    assert float(purchase["price"]) == pytest.approx(purchase_price, rel=0, abs=1e-9)
    assert float(sale["fee"]) == pytest.approx(sale_fee, rel=0, abs=1e-9)
    assert float(purchase["fee"]) == pytest.approx(purchase_fee, rel=0, abs=1e-9)
    after_sale = booked.row(by_predicate=pl.col("ts") == sale["ts"], named=True)
    after_purchase = booked.row(by_predicate=pl.col("ts") == purchase["ts"], named=True)
    assert float(after_sale["position"]) == pytest.approx(-short, rel=0, abs=1e-9)
    assert float(after_sale["avg_cost"]) == pytest.approx(sale_price, rel=0, abs=1e-9)
    assert float(after_purchase["realized_pnl"]) == pytest.approx(gain, rel=0, abs=1e-9)
    assert gain > 0

    shown = [
        *(f"{bar[name]:.4f}" for bar in (first, second) for name in ("open", "high", "low")),
        *(f"{units:.8f}" for units in (held, sold, short, bought)),
        *(f"{price:.4f}" for price in (sale_price, purchase_price)),
        *(f"{amount:.2f}" for amount in (sale_fee, purchase_fee, gain)),
    ]
    page = (ROOT / "docs" / "execution.md").read_text(encoding="utf-8")
    assert [number for number in shown if number not in page] == []
