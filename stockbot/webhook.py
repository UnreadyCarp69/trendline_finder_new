"""TradingView -> stock order webhook (Flask).

Point a TradingView alert at POST /webhook with a JSON message such as:

    {"passphrase": "change-me", "ticker": "{{ticker}}", "action": "buy", "message": "entry",
     "price": {{close}}, "stop": {{plot("Long SL")}}, "target": {{plot("Long TP")}}}

The reference bot's field names ("long SL", "long TP", "short SL", "short TP") are accepted too.
`message` may be "entry", "exit" or anything ending in "breakeven".
"""
from __future__ import annotations

import logging

from flask import Flask, jsonify, request

log = logging.getLogger("stockbot.webhook")


def _num(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_alert(data: dict) -> dict:
    """Normalise a TradingView payload into engine arguments."""
    ticker = str(data.get("ticker") or data.get("symbol") or "").upper()
    # TradingView tickers can look like "NASDAQ:AAPL"
    if ":" in ticker:
        ticker = ticker.split(":", 1)[1]
    action = str(data.get("action") or "").lower()
    message = str(data.get("message") or "entry").lower()
    side = "long" if action in ("buy", "long") else ("short" if action in ("sell", "short") else None)
    stop = _num(data.get("stop"))
    target = _num(data.get("target"))
    if stop is None:
        stop = _num(data.get("long SL")) if side == "long" else _num(data.get("short SL"))
    if target is None:
        target = _num(data.get("long TP")) if side == "long" else _num(data.get("short TP"))
    if action in ("exit", "close", "flat"):
        message = "exit"
    return {"ticker": ticker, "side": side, "message": message, "price": _num(data.get("price")), "stop": stop,
            "target": target, "strategy": str(data.get("strategy") or data.get("subaccount") or "tradingview")}


def create_app(engine, passphrase: str | None, paper: bool = True) -> Flask:
    app = Flask("stockbot-webhook")
    app.config["ENGINE"] = engine

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "paper": paper, "broker": getattr(engine.broker, "name", "unknown")})

    def handle():
        data = request.get_json(force=True, silent=True) or {}
        if not passphrase:
            return jsonify({"success": False, "message": "server has no WEBHOOK_PASSPHRASE configured"}), 500
        if "passphrase" not in data:
            return jsonify({"success": False, "message": "no passphrase entered"}), 401
        if str(data["passphrase"]) != str(passphrase):
            return jsonify({"success": False, "message": "invalid passphrase"}), 403
        alert = parse_alert(data)
        if not alert["ticker"]:
            return jsonify({"success": False, "message": "ticker is required"}), 400
        log.info("webhook alert: %s", alert)
        try:
            if alert["message"] == "entry":
                if alert["side"] is None:
                    return jsonify({"success": False, "message": "action must be buy or sell for an entry"}), 400
                if alert["price"] is None or alert["stop"] is None:
                    return jsonify({"success": False, "message": "price and stop are required for an entry"}), 400
                result = engine.enter(alert["ticker"], alert["side"], alert["price"], alert["stop"], alert["target"],
                                      strategy=alert["strategy"], note="via TradingView webhook")
            elif alert["message"] == "exit":
                result = engine.exit(alert["ticker"], reason="tradingview exit")
            elif alert["message"].endswith("breakeven"):
                result = engine.breakeven(alert["ticker"])
            else:
                result = {"success": True, "message": f"ignored message '{alert['message']}'", "symbol": alert["ticker"]}
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("webhook handling failed")
            return jsonify({"success": False, "message": str(exc)}), 500
        return jsonify(result), (200 if result.get("success") else 422)

    app.add_url_rule("/webhook", "webhook", handle, methods=["POST"])
    app.add_url_rule("/tradingview-to-webhook-order", "webhook_legacy", handle, methods=["POST"])
    return app
