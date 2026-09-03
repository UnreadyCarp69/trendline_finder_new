"""Alpaca Trading + Market Data REST client (paper by default) using plain `requests`.

Docs: https://docs.alpaca.markets/reference  - only the endpoints the bot needs are wrapped.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from ..config import ET
from ..data import ALPACA_INTERVALS, BARS_PER_DAY, normalize_interval, normalize_ohlcv
from .base import Account, Asset, Broker, BrokerError, Clock, Order, Position

PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL = "https://api.alpaca.markets"
DATA_URL = "https://data.alpaca.markets"


def _f(value, default=None):
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _dt(value) -> datetime | None:
    if not value:
        return None
    return pd.Timestamp(value).to_pydatetime()


class AlpacaBroker(Broker):
    name = "alpaca"

    def __init__(self, api_key: str, secret_key: str, paper: bool = True, data_feed: str = "iex",
                 session: requests.Session | None = None, timeout: float = 15.0, max_retries: int = 3):
        if not api_key or not secret_key:
            raise BrokerError("Alpaca API key and secret are required (ALPACA_API_KEY / ALPACA_SECRET_KEY)")
        self.paper = paper
        self.base_url = PAPER_URL if paper else LIVE_URL
        self.data_url = DATA_URL
        self.data_feed = data_feed
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.session.headers.update({"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret_key,
                                     "Accept": "application/json", "Content-Type": "application/json"})

    # ---- transport --------------------------------------------------------------------------------
    def _request(self, method: str, path: str, params: dict | None = None, json: dict | None = None,
                 base: str | None = None, allow_404: bool = False):
        url = (base or self.base_url) + path
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.request(method, url, params=params, json=json, timeout=self.timeout)
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(min(2 ** attempt, 8))
                continue
            if resp.status_code == 404 and allow_404:
                return None
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                time.sleep(min(2 ** attempt, 8))
                continue
            if resp.status_code >= 400:
                try:
                    detail = resp.json()
                except ValueError:
                    detail = resp.text
                raise BrokerError(f"Alpaca {method} {path} -> {resp.status_code}: {detail}")
            if resp.status_code == 204 or not resp.content:
                return None
            return resp.json()
        raise BrokerError(f"Alpaca {method} {path} failed after retries: {last_error}")

    # ---- parsing ----------------------------------------------------------------------------------
    @staticmethod
    def _order(data: dict) -> Order:
        return Order(id=data.get("id", ""), symbol=data.get("symbol", ""), side=data.get("side", ""),
                     qty=_f(data.get("qty"), 0.0) or _f(data.get("notional"), 0.0) or 0.0,
                     type=data.get("type", data.get("order_type", "")), status=data.get("status", ""),
                     order_class=data.get("order_class") or "simple", limit_price=_f(data.get("limit_price")),
                     stop_price=_f(data.get("stop_price")), filled_avg_price=_f(data.get("filled_avg_price")),
                     filled_qty=_f(data.get("filled_qty"), 0.0) or 0.0,
                     legs=[AlpacaBroker._order(leg) for leg in (data.get("legs") or [])], raw=data)

    @staticmethod
    def _position(data: dict) -> Position:
        qty = _f(data.get("qty"), 0.0) or 0.0
        if data.get("side") == "short" and qty > 0:
            qty = -qty
        return Position(symbol=data.get("symbol", ""), qty=qty, avg_entry=_f(data.get("avg_entry_price"), 0.0) or 0.0,
                        market_value=_f(data.get("market_value"), 0.0) or 0.0,
                        unrealized_pl=_f(data.get("unrealized_pl"), 0.0) or 0.0,
                        current_price=_f(data.get("current_price"), 0.0) or 0.0, raw=data)

    # ---- account / clock --------------------------------------------------------------------------
    def get_account(self) -> Account:
        data = self._request("GET", "/v2/account")
        return Account(equity=_f(data.get("equity"), 0.0), cash=_f(data.get("cash"), 0.0),
                       buying_power=_f(data.get("buying_power"), 0.0), daytrade_count=int(data.get("daytrade_count") or 0),
                       pattern_day_trader=bool(data.get("pattern_day_trader")), currency=data.get("currency", "USD"), raw=data)

    def get_clock(self) -> Clock:
        data = self._request("GET", "/v2/clock")
        return Clock(is_open=bool(data.get("is_open")), timestamp=_dt(data.get("timestamp")),
                     next_open=_dt(data.get("next_open")), next_close=_dt(data.get("next_close")))

    # ---- positions --------------------------------------------------------------------------------
    def get_positions(self) -> list[Position]:
        data = self._request("GET", "/v2/positions") or []
        return [self._position(p) for p in data]

    def get_position(self, symbol: str) -> Position | None:
        data = self._request("GET", f"/v2/positions/{symbol.upper()}", allow_404=True)
        return self._position(data) if data else None

    def close_position(self, symbol: str) -> Order | None:
        data = self._request("DELETE", f"/v2/positions/{symbol.upper()}", params={"cancel_orders": "true"}, allow_404=True)
        return self._order(data) if data else None

    def close_all_positions(self) -> list[Order]:
        data = self._request("DELETE", "/v2/positions", params={"cancel_orders": "true"}) or []
        return [self._order(item.get("body", item)) for item in data if isinstance(item, dict)]

    # ---- orders -----------------------------------------------------------------------------------
    def list_orders(self, symbol: str | None = None, status: str = "open", limit: int = 200) -> list[Order]:
        params = {"status": status, "limit": limit, "nested": "true", "direction": "desc"}
        if symbol:
            params["symbols"] = symbol.upper()
        data = self._request("GET", "/v2/orders", params=params) or []
        return [self._order(o) for o in data]

    def submit_order(self, symbol, side, qty, order_type="market", limit_price=None, stop_price=None, tif="day",
                     order_class=None, take_profit=None, stop_loss=None, extended_hours=False) -> Order:
        body: dict = {"symbol": symbol.upper(), "side": side, "type": order_type, "time_in_force": tif,
                      "extended_hours": bool(extended_hours)}
        if float(qty).is_integer():
            body["qty"] = str(int(qty))
        else:
            body["qty"] = f"{qty:.4f}".rstrip("0").rstrip(".")
        if limit_price is not None:
            body["limit_price"] = str(limit_price)
        if stop_price is not None:
            body["stop_price"] = str(stop_price)
        if order_class:
            body["order_class"] = order_class
            if stop_loss is not None:
                body["stop_loss"] = {"stop_price": str(stop_loss)}
            if take_profit is not None:
                body["take_profit"] = {"limit_price": str(take_profit)}
        data = self._request("POST", "/v2/orders", json=body)
        return self._order(data)

    def replace_order(self, order_id, qty=None, limit_price=None, stop_price=None) -> Order:
        body = {}
        if qty is not None:
            body["qty"] = str(int(qty)) if float(qty).is_integer() else str(qty)
        if limit_price is not None:
            body["limit_price"] = str(limit_price)
        if stop_price is not None:
            body["stop_price"] = str(stop_price)
        data = self._request("PATCH", f"/v2/orders/{order_id}", json=body)
        return self._order(data)

    def cancel_order(self, order_id) -> None:
        self._request("DELETE", f"/v2/orders/{order_id}", allow_404=True)

    def cancel_orders(self, symbol=None) -> int:
        if symbol is None:
            data = self._request("DELETE", "/v2/orders") or []
            return len(data)
        count = 0
        for order in self.list_orders(symbol=symbol, status="open"):
            self.cancel_order(order.id)
            count += 1
        return count

    # ---- assets / data ----------------------------------------------------------------------------
    def get_asset(self, symbol) -> Asset:
        data = self._request("GET", f"/v2/assets/{symbol.upper()}", allow_404=True)
        if not data:
            return Asset(symbol=symbol.upper(), tradable=False)
        return Asset(symbol=symbol.upper(), tradable=bool(data.get("tradable")), shortable=bool(data.get("shortable")),
                     fractionable=bool(data.get("fractionable")), easy_to_borrow=bool(data.get("easy_to_borrow")), raw=data)

    def get_last_price(self, symbol) -> float | None:
        data = self._request("GET", f"/v2/stocks/{symbol.upper()}/trades/latest", params={"feed": self.data_feed},
                             base=self.data_url, allow_404=True)
        if not data:
            return None
        trade = data.get("trade") or {}
        return _f(trade.get("p"))

    def get_bars(self, symbol, interval, start=None, end=None, limit=None) -> pd.DataFrame:
        iv = normalize_interval(interval)
        timeframe = ALPACA_INTERVALS[iv]
        now = datetime.now(timezone.utc)
        if start is None:
            bars = limit or 1000
            days = int(bars / BARS_PER_DAY[iv] * 1.6) + 5
            start = now - timedelta(days=days)
        start_ts = pd.Timestamp(start)
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize("UTC")
        params = {"timeframe": timeframe, "start": start_ts.isoformat().replace("+00:00", "Z"), "limit": 10000,
                  "adjustment": "split", "feed": self.data_feed, "sort": "asc"}
        if end is not None:
            end_ts = pd.Timestamp(end)
            if end_ts.tzinfo is None:
                end_ts = end_ts.tz_localize("UTC")
            params["end"] = end_ts.isoformat().replace("+00:00", "Z")
        rows: list[dict] = []
        token = None
        while True:
            if token:
                params["page_token"] = token
            data = self._request("GET", f"/v2/stocks/{symbol.upper()}/bars", params=params, base=self.data_url) or {}
            rows.extend(data.get("bars") or [])
            token = data.get("next_page_token")
            if not token:
                break
        if not rows:
            raise BrokerError(f"Alpaca returned no bars for {symbol} {timeframe}")
        df = pd.DataFrame(rows)[["t", "o", "h", "l", "c", "v"]]
        df.columns = ["time", "open", "high", "low", "close", "volume"]
        df = normalize_ohlcv(df)
        if iv == "1d":
            # Alpaca stamps daily bars at 04:00 UTC; normalise to the ET session date for alignment
            df.index = df.index.normalize()
        if limit:
            df = df.iloc[-int(limit):]
        return df
