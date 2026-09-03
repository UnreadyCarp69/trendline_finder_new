"""Local paper broker: fills market orders at the last known price, keeps bracket legs as resting orders.

Used for `--dry-run` and tests. No network, no persistence beyond the process.
"""
from __future__ import annotations

import itertools
from datetime import datetime, timezone

import pandas as pd

from .base import Account, Asset, Broker, BrokerError, Clock, Order, Position


class PaperBroker(Broker):
    name = "paper"

    def __init__(self, equity: float = 100_000.0, always_open: bool = True):
        self.cash = float(equity)
        self.always_open = always_open
        self.positions: dict[str, Position] = {}
        self.orders: list[Order] = []
        self.prices: dict[str, float] = {}
        self.fills: list[dict] = []
        self._ids = itertools.count(1)

    # ---- helpers ----------------------------------------------------------------------------------
    def set_price(self, symbol: str, price: float) -> None:
        self.prices[symbol.upper()] = float(price)
        self._mark(symbol.upper())

    def _mark(self, symbol: str) -> None:
        pos = self.positions.get(symbol)
        if pos is None:
            return
        price = self.prices.get(symbol, pos.avg_entry)
        pos.current_price = price
        pos.market_value = pos.qty * price
        pos.unrealized_pl = (price - pos.avg_entry) * pos.qty

    def _new_order(self, symbol, side, qty, order_type, status, **kw) -> Order:
        order = Order(id=f"paper-{next(self._ids)}", symbol=symbol, side=side, qty=float(qty), type=order_type,
                      status=status, **kw)
        self.orders.append(order)
        return order

    def _fill(self, symbol: str, side: str, qty: float, price: float, reason: str = "market") -> None:
        signed = qty if side == "buy" else -qty
        pos = self.positions.get(symbol)
        if pos is None or pos.qty == 0:
            self.positions[symbol] = Position(symbol=symbol, qty=signed, avg_entry=price)
        elif (pos.qty > 0) == (signed > 0):
            total = pos.qty + signed
            pos.avg_entry = (pos.avg_entry * pos.qty + price * signed) / total
            pos.qty = total
        else:
            closing = min(abs(signed), abs(pos.qty))
            realized = (price - pos.avg_entry) * closing * (1 if pos.qty > 0 else -1)
            self.cash += realized
            pos.qty += signed
            if abs(pos.qty) < 1e-9:
                del self.positions[symbol]
            elif (pos.qty > 0) != (pos.qty - signed > 0):
                pos.avg_entry = price
        self.fills.append({"symbol": symbol, "side": side, "qty": qty, "price": price, "reason": reason,
                           "time": datetime.now(timezone.utc)})
        self._mark(symbol)

    # ---- Broker API -------------------------------------------------------------------------------
    def get_account(self) -> Account:
        for symbol in self.positions:
            self._mark(symbol)
        unrealized = sum(p.unrealized_pl for p in self.positions.values())
        equity = self.cash + unrealized
        return Account(equity=equity, cash=self.cash, buying_power=equity, daytrade_count=0, pattern_day_trader=False)

    def get_clock(self) -> Clock:
        now = datetime.now(timezone.utc)
        if self.always_open:
            return Clock(is_open=True, timestamp=now)
        et = pd.Timestamp(now).tz_convert("America/New_York")
        is_open = et.weekday() < 5 and (9, 30) <= (et.hour, et.minute) < (16, 0)
        return Clock(is_open=is_open, timestamp=now)

    def get_positions(self) -> list[Position]:
        for symbol in self.positions:
            self._mark(symbol)
        return [p for p in self.positions.values() if abs(p.qty) > 1e-9]

    def list_orders(self, symbol: str | None = None, status: str = "open") -> list[Order]:
        out = []
        for order in self.orders:
            if symbol and order.symbol != symbol.upper():
                continue
            if status == "open" and order.status not in ("new", "accepted", "held"):
                continue
            if status == "closed" and order.status in ("new", "accepted", "held"):
                continue
            out.append(order)
        return out

    def submit_order(self, symbol, side, qty, order_type="market", limit_price=None, stop_price=None, tif="day",
                     order_class=None, take_profit=None, stop_loss=None, extended_hours=False) -> Order:
        symbol = symbol.upper()
        if qty <= 0:
            raise BrokerError("qty must be positive")
        price = self.prices.get(symbol)
        if order_type == "market":
            if price is None:
                raise BrokerError(f"no price known for {symbol}; call set_price() first")
            order = self._new_order(symbol, side, qty, order_type, "filled", order_class=order_class or "simple",
                                    filled_avg_price=price, filled_qty=float(qty))
            self._fill(symbol, side, qty, price)
        elif order_type == "limit":
            order = self._new_order(symbol, side, qty, order_type, "new", limit_price=limit_price,
                                    order_class=order_class or "simple")
        elif order_type in ("stop", "stop_limit"):
            order = self._new_order(symbol, side, qty, order_type, "new", stop_price=stop_price,
                                    limit_price=limit_price, order_class=order_class or "simple")
        else:
            raise BrokerError(f"unsupported order type {order_type}")

        if order_class in ("bracket", "oto"):
            exit_side = "sell" if side == "buy" else "buy"
            if stop_loss is not None:
                order.legs.append(self._new_order(symbol, exit_side, qty, "stop", "held", stop_price=float(stop_loss),
                                                  order_class=order_class))
            if take_profit is not None and order_class == "bracket":
                order.legs.append(self._new_order(symbol, exit_side, qty, "limit", "held", limit_price=float(take_profit),
                                                  order_class=order_class))
        return order

    def replace_order(self, order_id, qty=None, limit_price=None, stop_price=None) -> Order:
        for order in self.orders:
            if order.id == order_id:
                if order.status in ("filled", "canceled"):
                    raise BrokerError(f"order {order_id} is {order.status}")
                if qty is not None:
                    order.qty = float(qty)
                if limit_price is not None:
                    order.limit_price = float(limit_price)
                if stop_price is not None:
                    order.stop_price = float(stop_price)
                return order
        raise BrokerError(f"order {order_id} not found")

    def cancel_order(self, order_id) -> None:
        for order in self.orders:
            if order.id == order_id and order.status not in ("filled", "canceled"):
                order.status = "canceled"
                for leg in order.legs:
                    if leg.status not in ("filled", "canceled"):
                        leg.status = "canceled"

    def cancel_orders(self, symbol=None) -> int:
        count = 0
        for order in self.orders:
            if symbol and order.symbol != symbol.upper():
                continue
            if order.status not in ("filled", "canceled"):
                order.status = "canceled"
                count += 1
        return count

    def close_position(self, symbol) -> Order | None:
        symbol = symbol.upper()
        pos = self.positions.get(symbol)
        if pos is None or abs(pos.qty) < 1e-9:
            return None
        self.cancel_orders(symbol)
        side = "sell" if pos.qty > 0 else "buy"
        return self.submit_order(symbol, side, abs(pos.qty), "market")

    def get_asset(self, symbol) -> Asset:
        return Asset(symbol=symbol.upper(), tradable=True, shortable=True, fractionable=True, easy_to_borrow=True)

    def get_last_price(self, symbol) -> float | None:
        return self.prices.get(symbol.upper())

    def get_bars(self, symbol, interval, start=None, end=None, limit=None) -> pd.DataFrame:
        raise BrokerError("PaperBroker has no market data; use a DataLoader with yfinance/csv/synthetic")

    def process_bar(self, symbol: str, high: float, low: float, close: float) -> list[Order]:
        """Trigger resting stop / limit legs against a new bar, then mark to the close."""
        symbol = symbol.upper()
        filled = []
        for order in list(self.orders):
            if order.symbol != symbol or order.status not in ("new", "accepted", "held"):
                continue
            hit = False
            price = None
            if order.type == "stop" and order.stop_price is not None:
                if order.side == "sell" and low <= order.stop_price:
                    hit, price = True, order.stop_price
                elif order.side == "buy" and high >= order.stop_price:
                    hit, price = True, order.stop_price
            elif order.type == "limit" and order.limit_price is not None:
                if order.side == "sell" and high >= order.limit_price:
                    hit, price = True, order.limit_price
                elif order.side == "buy" and low <= order.limit_price:
                    hit, price = True, order.limit_price
            if hit:
                pos = self.positions.get(symbol)
                qty = min(order.qty, abs(pos.qty)) if pos else 0.0
                order.status = "filled"
                order.filled_avg_price = price
                order.filled_qty = qty
                if qty > 0:
                    self._fill(symbol, order.side, qty, price, reason=order.type)
                filled.append(order)
                # a filled bracket leg cancels its sibling
                for other in self.orders:
                    if other is not order and other.symbol == symbol and other.order_class in ("bracket", "oto") \
                            and other.status in ("new", "accepted", "held") and other.type in ("stop", "limit"):
                        other.status = "canceled"
        self.set_price(symbol, close)
        return filled
