import pytest

from stockbot.alerts import Notifier
from stockbot.broker.paper import PaperBroker
from stockbot.config import RiskConfig
from stockbot.execution import OrderEngine


def make_engine(**risk):
    broker = PaperBroker(equity=100_000)
    broker.set_price("AAPL", 200.0)
    broker.set_price("MSFT", 400.0)
    cfg = RiskConfig(**{"risk_per_trade_pct": 1.0, "max_position_pct": 50.0, **risk})
    return OrderEngine(broker, cfg, Notifier(), paper=True), broker


def test_enter_long_places_bracket_and_sizes_by_risk():
    engine, broker = make_engine()
    res = engine.enter("AAPL", "long", 200.0, 195.0, 210.0, strategy="test")
    assert res["success"], res
    assert res["qty"] == 200.0                   # $1,000 risk / $5 stop distance
    pos = broker.get_position("AAPL")
    assert pos.qty == 200.0 and pos.avg_entry == 200.0
    stop = broker.open_stop_order("AAPL")
    assert stop is not None and stop.stop_price == 195.0 and stop.side == "sell"
    limits = [o for o in broker.list_orders("AAPL") if o.type == "limit"]
    assert limits and limits[0].limit_price == 210.0
    assert engine.notifier.sent and "ENTRY AAPL LONG" in engine.notifier.sent[-1]


def test_duplicate_entry_skipped_and_reverse_closes_first():
    engine, broker = make_engine(allow_shorts=True)
    assert engine.enter("AAPL", "long", 200.0, 195.0)["success"]
    dup = engine.enter("AAPL", "long", 200.0, 195.0)
    assert not dup["success"] and "already" in dup["message"]
    rev = engine.enter("AAPL", "short", 200.0, 205.0)
    assert rev["success"] and broker.get_position("AAPL").qty < 0


def test_shorts_blocked_by_default_and_bad_stop_rejected():
    engine, _ = make_engine()
    assert not engine.enter("AAPL", "short", 200.0, 205.0)["success"]
    bad = engine.enter("AAPL", "long", 200.0, 205.0)
    assert not bad["success"] and "wrong side" in bad["message"]


def test_exit_closes_position_and_cancels_orders():
    engine, broker = make_engine()
    engine.enter("AAPL", "long", 200.0, 195.0, 210.0)
    res = engine.exit("AAPL", reason="signal")
    assert res["success"] and broker.get_position("AAPL") is None
    assert broker.list_orders("AAPL", status="open") == []
    assert "AAPL" not in engine.trade_state
    again = engine.exit("AAPL")
    assert again["success"] and "no open position" in again["message"]


def test_max_positions_and_daily_loss_guard():
    engine, broker = make_engine(max_open_positions=1)
    assert engine.enter("AAPL", "long", 200.0, 195.0)["success"]
    blocked = engine.enter("MSFT", "long", 400.0, 390.0)
    assert not blocked["success"] and "max open positions" in blocked["message"]

    engine, broker = make_engine(max_daily_loss_pct=2.0)
    engine.day_start_equity = 100_000.0
    broker.cash = 97_000.0
    res = engine.enter("AAPL", "long", 200.0, 195.0)
    assert not res["success"] and "daily loss" in res["message"]


def test_pdt_guard():
    engine, broker = make_engine()
    broker.cash = 10_000.0
    acct = broker.get_account()
    broker.get_account = lambda: type(acct)(equity=10_000, cash=10_000, buying_power=10_000, daytrade_count=3)
    res = engine.enter("AAPL", "long", 200.0, 199.0)
    assert not res["success"] and "PDT" in res["message"]


def test_breakeven_and_trailing_management():
    engine, broker = make_engine()
    engine.enter("AAPL", "long", 200.0, 195.0, 220.0)
    # not yet 1R in profit -> nothing happens
    assert engine.manage("AAPL", 203.0, atr=2.0, breakeven_r=1.0, trail_mult=0.0) is None
    res = engine.manage("AAPL", 206.0, atr=2.0, breakeven_r=1.0, trail_mult=0.0)
    assert res["success"] and res["changed"] and broker.open_stop_order("AAPL").stop_price == 200.0
    res = engine.manage("AAPL", 212.0, atr=2.0, breakeven_r=1.0, trail_mult=3.0)
    assert res["changed"] and broker.open_stop_order("AAPL").stop_price == 206.0
    # trailing never lowers the stop
    res = engine.manage("AAPL", 205.0, atr=2.0, breakeven_r=0.0, trail_mult=3.0)
    assert res["changed"] is False and broker.open_stop_order("AAPL").stop_price == 206.0


def test_position_too_small_when_stop_is_wide():
    engine, _ = make_engine(risk_per_trade_pct=0.01)   # $10 of risk cannot buy one share with a $20 stop
    res = engine.enter("AAPL", "long", 200.0, 180.0)
    assert not res["success"] and "too small" in res["message"]


def test_paper_broker_processes_bracket_legs():
    engine, broker = make_engine()
    engine.enter("AAPL", "long", 200.0, 195.0, 210.0)
    filled = broker.process_bar("AAPL", high=211.0, low=199.0, close=210.5)
    assert filled and filled[0].type == "limit"
    assert broker.get_position("AAPL") is None
    assert broker.get_account().equity == pytest.approx(100_000 + 200 * 10.0)
    assert all(o.status != "held" for o in broker.orders)
