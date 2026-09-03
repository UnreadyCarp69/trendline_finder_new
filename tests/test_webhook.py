import pytest

from stockbot.alerts import Notifier
from stockbot.broker.paper import PaperBroker
from stockbot.config import RiskConfig
from stockbot.execution import OrderEngine
from stockbot.webhook import create_app, parse_alert


@pytest.fixture
def client():
    broker = PaperBroker(equity=50_000)
    broker.set_price("NVDA", 120.0)
    engine = OrderEngine(broker, RiskConfig(risk_per_trade_pct=1.0, max_position_pct=50.0, allow_shorts=True), Notifier())
    app = create_app(engine, "s3cret")
    app.config["TESTING"] = True
    return app.test_client(), broker


def test_health(client):
    c, _ = client
    assert c.get("/health").get_json()["status"] == "ok"


def test_passphrase_required(client):
    c, _ = client
    assert c.post("/webhook", json={"ticker": "NVDA"}).status_code == 401
    assert c.post("/webhook", json={"ticker": "NVDA", "passphrase": "nope"}).status_code == 403


def test_entry_exit_breakeven_flow(client):
    c, broker = client
    r = c.post("/webhook", json={"passphrase": "s3cret", "ticker": "NASDAQ:NVDA", "action": "buy", "message": "entry",
                                 "price": 120.0, "stop": 116.0, "target": 130.0})
    assert r.status_code == 200, r.get_json()
    assert broker.get_position("NVDA").qty == 125.0     # $500 risk / $4
    r = c.post("/webhook", json={"passphrase": "s3cret", "ticker": "NVDA", "message": "long breakeven"})
    assert r.status_code == 200
    broker.set_price("NVDA", 125.0)
    r = c.post("/webhook", json={"passphrase": "s3cret", "ticker": "NVDA", "message": "exit"})
    assert r.status_code == 200 and broker.get_position("NVDA") is None


def test_reference_bot_field_names(client):
    c, broker = client
    payload = {"ticker": "NVDA", "exchange": "NASDAQ", "action": "sell", "type": "limit", "price": 120.0,
               "message": "entry", "short SL": 124.0, "short TP": 110.0, "passphrase": "s3cret", "subaccount": "Testing"}
    r = c.post("/tradingview-to-webhook-order", json=payload)
    assert r.status_code == 200, r.get_json()
    assert broker.get_position("NVDA").qty < 0
    alert = parse_alert(payload)
    assert alert["side"] == "short" and alert["stop"] == 124.0 and alert["target"] == 110.0


def test_entry_without_stop_rejected(client):
    c, _ = client
    r = c.post("/webhook", json={"passphrase": "s3cret", "ticker": "NVDA", "action": "buy", "price": 120.0})
    assert r.status_code == 400
