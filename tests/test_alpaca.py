import json

import pytest
import requests

from stockbot.broker.alpaca import AlpacaBroker, PAPER_URL, DATA_URL
from stockbot.broker.base import BrokerError


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload
        self.content = json.dumps(payload).encode() if payload is not None else b""
        self.text = self.content.decode()

    def json(self):
        return self._payload


class FakeSession(requests.Session):
    def __init__(self, routes):
        super().__init__()
        self.routes = routes
        self.calls = []

    def request(self, method, url, params=None, json=None, timeout=None, **kw):  # noqa: A002
        self.calls.append((method, url, params, json))
        handler = self.routes.get((method, url))
        if handler is None:
            return FakeResponse(404, {"message": "not found"})
        status, payload = handler(params, json) if callable(handler) else handler
        return FakeResponse(status, payload)


def make_broker(routes):
    session = FakeSession(routes)
    return AlpacaBroker("key", "secret", paper=True, session=session, max_retries=0), session


def test_account_and_clock_parsing():
    broker, _ = make_broker({
        ("GET", PAPER_URL + "/v2/account"): (200, {"equity": "10500.5", "cash": "9000", "buying_power": "18000",
                                                   "daytrade_count": 2, "pattern_day_trader": False}),
        ("GET", PAPER_URL + "/v2/clock"): (200, {"is_open": True, "timestamp": "2026-09-03T14:00:00Z",
                                                 "next_open": "2026-09-04T13:30:00Z", "next_close": "2026-09-03T20:00:00Z"}),
    })
    acct = broker.get_account()
    assert acct.equity == 10500.5 and acct.daytrade_count == 2
    assert broker.get_clock().is_open is True


def test_submit_bracket_body():
    broker, session = make_broker({
        ("POST", PAPER_URL + "/v2/orders"): lambda p, body: (200, {"id": "o1", "symbol": body["symbol"], "side": body["side"],
                                                                 "qty": body["qty"], "type": body["type"], "status": "accepted",
                                                                 "order_class": body["order_class"], "legs": [
                                                                     {"id": "l1", "symbol": "AAPL", "side": "sell", "qty": "10", "type": "stop", "status": "held", "stop_price": "195"}]}),
    })
    order = broker.submit_bracket("aapl", "buy", 10, 195.0, 210.0)
    method, url, params, body = session.calls[-1]
    assert body == {"symbol": "AAPL", "side": "buy", "type": "market", "time_in_force": "gtc", "extended_hours": False,
                    "qty": "10", "order_class": "bracket", "stop_loss": {"stop_price": "195.0"},
                    "take_profit": {"limit_price": "210.0"}}
    assert order.id == "o1" and order.legs[0].stop_price == 195.0
    assert broker.open_stop_order.__name__  # inherited helper exists


def test_oto_when_no_target_and_error_raises():
    broker, session = make_broker({
        ("POST", PAPER_URL + "/v2/orders"): (422, {"message": "insufficient buying power"}),
    })
    with pytest.raises(BrokerError, match="insufficient buying power"):
        broker.submit_bracket("AAPL", "buy", 10, 195.0)
    assert session.calls[-1][3]["order_class"] == "oto"


def test_get_bars_parses_and_paginates():
    pages = {
        None: {"bars": [{"t": "2026-09-01T04:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100}], "next_page_token": "p2"},
        "p2": {"bars": [{"t": "2026-09-02T04:00:00Z", "o": 1.5, "h": 2.5, "l": 1, "c": 2, "v": 200}], "next_page_token": None},
    }
    broker, session = make_broker({
        ("GET", DATA_URL + "/v2/stocks/AAPL/bars"): lambda p, b: (200, pages[p.get("page_token")]),
    })
    df = broker.get_bars("AAPL", "1d", start="2026-09-01")
    assert list(df.columns) == ["open", "high", "low", "close", "volume"] and len(df) == 2
    assert df["close"].tolist() == [1.5, 2.0]
    assert session.calls[0][2]["timeframe"] == "1Day" and session.calls[0][2]["feed"] == "iex"


def test_position_404_returns_none_and_close_position():
    broker, _ = make_broker({
        ("DELETE", PAPER_URL + "/v2/positions/AAPL"): (200, {"id": "c1", "symbol": "AAPL", "side": "sell", "qty": "10", "type": "market", "status": "accepted"}),
    })
    assert broker.get_position("AAPL") is None
    assert broker.close_position("AAPL").id == "c1"
