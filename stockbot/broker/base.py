"""Broker interface shared by the Alpaca client and the local paper broker."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd


class BrokerError(RuntimeError):
    pass


@dataclass
class Account:
    equity: float
    cash: float
    buying_power: float
    daytrade_count: int = 0
    pattern_day_trader: bool = False
    currency: str = "USD"
    raw: dict = field(default_factory=dict)


@dataclass
class Clock:
    is_open: bool
    timestamp: datetime | None = None
    next_open: datetime | None = None
    next_close: datetime | None = None


@dataclass
class Position:
    symbol: str
    qty: float                # positive = long, negative = short
    avg_entry: float
    market_value: float = 0.0
    unrealized_pl: float = 0.0
    current_price: float = 0.0
    raw: dict = field(default_factory=dict)

    @property
    def side(self) -> str:
        return "long" if self.qty >= 0 else "short"


@dataclass
class Order:
    id: str
    symbol: str
    side: str
    qty: float
    type: str
    status: str
    order_class: str = "simple"
    limit_price: float | None = None
    stop_price: float | None = None
    filled_avg_price: float | None = None
    filled_qty: float = 0.0
    legs: list = field(default_factory=list)
    raw: dict = field(default_factory=dict)


@dataclass
class Asset:
    symbol: str
    tradable: bool = True
    shortable: bool = False
    fractionable: bool = False
    easy_to_borrow: bool = False
    raw: dict = field(default_factory=dict)


class Broker:
    """Minimal broker surface the bot needs. Quantities are in shares; prices in USD."""

    name = "base"

    def get_account(self) -> Account:  # pragma: no cover - interface
        raise NotImplementedError

    def get_clock(self) -> Clock:  # pragma: no cover - interface
        raise NotImplementedError

    def get_positions(self) -> list[Position]:  # pragma: no cover - interface
        raise NotImplementedError

    def get_position(self, symbol: str) -> Position | None:
        for pos in self.get_positions():
            if pos.symbol == symbol.upper():
                return pos
        return None

    def list_orders(self, symbol: str | None = None, status: str = "open") -> list[Order]:  # pragma: no cover
        raise NotImplementedError

    def submit_order(self, symbol: str, side: str, qty: float, order_type: str = "market", limit_price: float | None = None,
                     stop_price: float | None = None, tif: str = "day", order_class: str | None = None,
                     take_profit: float | None = None, stop_loss: float | None = None, extended_hours: bool = False) -> Order:  # pragma: no cover
        raise NotImplementedError

    def submit_bracket(self, symbol: str, side: str, qty: float, stop_price: float, take_profit: float | None = None,
                       entry_type: str = "market", limit_price: float | None = None, tif: str = "gtc") -> Order:
        order_class = "bracket" if take_profit else "oto"
        return self.submit_order(symbol, side, qty, entry_type, limit_price=limit_price, tif=tif,
                                 order_class=order_class, take_profit=take_profit, stop_loss=stop_price)

    def replace_order(self, order_id: str, qty: float | None = None, limit_price: float | None = None,
                      stop_price: float | None = None) -> Order:  # pragma: no cover
        raise NotImplementedError

    def cancel_order(self, order_id: str) -> None:  # pragma: no cover
        raise NotImplementedError

    def cancel_orders(self, symbol: str | None = None) -> int:  # pragma: no cover
        raise NotImplementedError

    def close_position(self, symbol: str) -> Order | None:  # pragma: no cover
        raise NotImplementedError

    def get_asset(self, symbol: str) -> Asset:
        return Asset(symbol=symbol.upper())

    def get_bars(self, symbol: str, interval: str, start=None, end=None, limit: int | None = None) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError

    def get_last_price(self, symbol: str) -> float | None:  # pragma: no cover
        raise NotImplementedError

    def open_stop_order(self, symbol: str) -> Order | None:
        """The resting stop-loss order protecting a position, if any (bracket legs included)."""
        symbol = symbol.upper()
        for order in self.list_orders(symbol=symbol, status="open"):
            candidates = [order] + list(order.legs)
            for cand in candidates:
                if cand.symbol == symbol and cand.type in ("stop", "stop_limit") and cand.status not in ("filled", "canceled"):
                    return cand
        return None
