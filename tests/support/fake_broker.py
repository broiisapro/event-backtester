"""A broker that fills everything at the next open."""

from evbt.events import FillEvent, MarketEvent, OrderEvent


class FakeBroker:
    """Fills each market order in full at its symbol's next open.

    No spread, slippage, delay or size limit, only a fee. It refuses limit orders.
    """

    def __init__(self, fee_bps: float = 0.0) -> None:
        self._fee_bps = fee_bps
        self._waiting: dict[int, OrderEvent] = {}
        self._seen: set[int] = set()
        self._fills = 0

    def submit(self, order: OrderEvent) -> None:
        if order.kind != "market":
            raise NotImplementedError("the fake broker takes market orders only")
        if order.order_id in self._seen:
            raise ValueError(f"order id {order.order_id} was used before")
        self._seen.add(order.order_id)
        self._waiting[order.order_id] = order

    def cancel(self, order_id: int) -> bool:
        return self._waiting.pop(order_id, None) is not None

    def on_market_event(self, event: MarketEvent) -> list[FillEvent]:
        bar = event.bar
        fills = []
        for order in sorted(self._waiting.values(), key=lambda o: o.order_id):
            if order.symbol != bar.symbol:
                continue
            del self._waiting[order.order_id]
            self._fills += 1
            fills.append(
                FillEvent(
                    ts=event.ts,
                    fill_id=self._fills,
                    order_id=order.order_id,
                    symbol=order.symbol,
                    side=order.side,
                    qty=order.qty,
                    price=bar.open,
                    fee=order.qty * bar.open * self._fee_bps / 10_000,
                    ref_price=bar.open,
                    order_ts=order.ts,
                    exec_ts=bar.ts_open,
                )
            )
        return fills
