"""A small run with the fakes, for tests that need a result before the engine is ready."""

import datetime as dt
from itertools import count

from evbt.config import CostConfig, RunConfig, SynthData, TsmomConfig, config_hash
from evbt.engine import OpenOrder, RunResult
from evbt.events import FillEvent, MarketEvent, OrderEvent, Side, round_qty
from evbt.protocols import DataHandler
from evbt.synth import synth_bars
from tests.support.fake_broker import FakeBroker
from tests.support.fake_handler import FakeHandler
from tests.support.fake_ledger import FakeLedger


def fake_config(
    *,
    seed: int = 0,
    days: int = 400,
    symbols: tuple[str, ...] = ("AAA", "BBB", "CCC"),
    lookback: int = 30,
    fee_bps: float = 10.0,
) -> RunConfig:
    return RunConfig(
        seed=seed,
        data=SynthData(kind="synth", symbols=symbols, start=dt.date(2016, 1, 1), days=days),
        costs=CostConfig(fee_bps=fee_bps),
        strategy=TsmomConfig(name="tsmom", lookback=lookback),
    )


def fake_handler_for(config: RunConfig) -> FakeHandler:
    """A fresh handler over the config's made-up prices."""
    data = config.data
    assert isinstance(data, SynthData)
    return FakeHandler(
        synth_bars(
            data.symbols,
            data.start,
            data.days,
            config.seed,
            late_start_days=data.late_start_days,
            missing_share=data.missing_share,
            trend=data.trend,
        )
    )


def fake_run(config: RunConfig | None = None) -> RunResult:
    """A believable result over made-up prices. The same config gives the same result."""
    config = config or fake_config()
    return fake_run_backtest(config, fake_handler_for(config))


def fake_run_backtest(
    config: RunConfig,
    handler: DataHandler,
    *,
    start: int | None = None,
    end: int | None = None,
) -> RunResult:
    """Stands in for ``evbt.engine.run_backtest``, with the same bounds. It can't close out.

    It holds an equal share of every asset, long if its price rose over ``lookback`` bars
    and short if it fell. Of the costs, only ``fee_bps`` counts.
    """
    strategy = config.strategy
    assert isinstance(strategy, TsmomConfig)
    if handler.now is not None:
        raise ValueError("the handler has already handed out a bar")
    broker, ledger = FakeBroker(config.costs.fee_bps), FakeLedger(config.initial_cash)
    prices: dict[str, float] = {}
    orders: dict[int, OrderEvent] = {}
    order_ids = count(1)
    moments = 0
    while (ts := handler.peek_ts()) is not None and (end is None or ts <= end):
        events: list[MarketEvent] = []
        while handler.peek_ts() == ts and (event := handler.next_event()) is not None:
            events.append(event)
        prices |= {event.bar.symbol: event.bar.close for event in events}
        events = [event for event in events if start is None or event.bar.ts_open >= start]
        if not events:
            continue
        fills: list[FillEvent] = []
        for event in events:
            fills += broker.on_market_event(event)
        for fill in fills:
            ledger.apply_fill(fill)
            del orders[fill.order_id]
        ledger.mark(ts, prices)
        if moments % strategy.rebalance_every == 0:
            for symbol, units in _wanted_trades(handler, ledger, ts, strategy.lookback).items():
                side: Side = "buy" if units > 0 else "sell"
                order_id = next(order_ids)
                order = OrderEvent(
                    ts=ts,
                    order_id=order_id,
                    symbol=symbol,
                    side=side,
                    qty=round_qty(abs(units)),
                    kind="market",
                )
                broker.submit(order)
                orders[order_id] = order
        moments += 1
    equity, trades, book = ledger.tables()
    return RunResult(
        equity=equity,
        trades=trades,
        ledger=book,
        config_hash=config_hash(config),
        open_orders=tuple(OpenOrder(order=o, remaining=o.qty) for _, o in sorted(orders.items())),
    )


def _wanted_trades(
    handler: DataHandler, ledger: FakeLedger, ts: int, lookback: int
) -> dict[str, float]:
    account = ledger.snapshot()
    universe = handler.universe(ts)
    trades = {}
    for symbol in universe:
        closes = handler.history(symbol, ["close"], lookback + 1, ts)["close"]
        if closes.len() <= lookback:
            continue
        direction = 1 if closes[-1] > closes[0] else -1
        wanted = direction * float(account.equity) / len(universe) / closes[-1]
        units = wanted - float(account.positions.get(symbol, 0))
        if round_qty(abs(units)) > 0:
            trades[symbol] = units
    return trades
