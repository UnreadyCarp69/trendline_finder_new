"""Order engine: turns a signal (symbol, side, price, stop, target) into broker orders with risk checks.

Mirrors the reference exchange bot's flow - close any opposite position, size by risk % / stop
distance, place the entry with a protective stop (and optional take-profit) attached - with the
stock-specific guards added: no leverage, long-only by default, max positions, daily loss limit,
pattern-day-trader protection and shortability checks.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from .alerts import Notifier, trade_alert
from .broker.base import Broker, BrokerError
from .config import RiskConfig
from .risk import position_size, round_price

log = logging.getLogger("stockbot.execution")
PDT_EQUITY_THRESHOLD = 25_000.0


class OrderEngine:
    def __init__(self, broker: Broker, risk: RiskConfig, notifier: Notifier | None = None, paper: bool = True):
        self.broker = broker
        self.risk = risk
        self.notifier = notifier or Notifier()
        self.paper = paper
        self.day_start_equity: float | None = None
        self.trade_state: dict[str, dict] = {}

    # ---- helpers ----------------------------------------------------------------------------------
    def _result(self, success: bool, action: str, symbol: str, message: str, **extra) -> dict:
        out = {"success": success, "action": action, "symbol": symbol, "message": message}
        out.update(extra)
        (log.info if success else log.warning)("%s %s: %s", action.upper(), symbol, message)
        return out

    def _alert(self, text: str) -> None:
        try:
            self.notifier.send(text)
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("alert failed: %s", exc)

    def account(self):
        return self.broker.get_account()

    def daily_loss_exceeded(self, equity: float) -> bool:
        if self.day_start_equity is None or self.risk.max_daily_loss_pct <= 0:
            return False
        loss_pct = (self.day_start_equity - equity) / self.day_start_equity * 100.0
        return loss_pct >= self.risk.max_daily_loss_pct

    def _drawdown_pct(self, equity: float) -> float:
        peak = max(self.day_start_equity or equity, equity)
        return (peak - equity) / peak * 100.0 if peak > 0 else 0.0

    # ---- actions ----------------------------------------------------------------------------------
    def enter(self, symbol: str, side: str, price: float, stop_price: float, target_price: float | None = None,
              strategy: str = "", interval: str = "1d", note: str = "") -> dict:
        symbol = symbol.upper()
        side = side.lower()
        if side not in ("long", "short"):
            return self._result(False, "entry", symbol, f"unknown side '{side}'")
        if side == "short" and not self.risk.allow_shorts:
            return self._result(False, "entry", symbol, "shorts are disabled (risk.allow_shorts=false)")
        if price is None or price <= 0 or stop_price is None:
            return self._result(False, "entry", symbol, "price and stop are required")
        stop_distance = abs(price - stop_price)
        if stop_distance <= 0 or (side == "long" and stop_price >= price) or (side == "short" and stop_price <= price):
            return self._result(False, "entry", symbol, f"stop {stop_price} is on the wrong side of price {price}")

        try:
            asset = self.broker.get_asset(symbol)
        except BrokerError as exc:
            return self._result(False, "entry", symbol, f"asset lookup failed: {exc}")
        if not asset.tradable:
            return self._result(False, "entry", symbol, "asset is not tradable")
        if side == "short" and not asset.shortable:
            return self._result(False, "entry", symbol, "asset is not shortable")

        # existing exposure
        position = self.broker.get_position(symbol)
        if position is not None and abs(position.qty) > 0:
            if position.side == side:
                return self._result(False, "entry", symbol, f"already {side} {abs(position.qty):g} shares - skipping")
            self.exit(symbol, reason="reverse")

        account = self.broker.get_account()
        equity = account.equity
        if self.day_start_equity is None:
            self.day_start_equity = equity
        if self.daily_loss_exceeded(equity):
            msg = f"daily loss limit hit ({self.risk.max_daily_loss_pct}%), no new trades today"
            self._alert(trade_alert("skip", symbol, side, 0, price, note=msg, paper=self.paper))
            return self._result(False, "entry", symbol, msg)
        open_positions = [p for p in self.broker.get_positions() if abs(p.qty) > 0 and p.symbol != symbol]
        if len(open_positions) >= self.risk.max_open_positions:
            return self._result(False, "entry", symbol, f"max open positions reached ({self.risk.max_open_positions})")
        if self.risk.pdt_guard and equity < PDT_EQUITY_THRESHOLD and account.daytrade_count >= 3:
            return self._result(False, "entry", symbol,
                                f"PDT guard: equity ${equity:,.0f} < $25k and {account.daytrade_count} day trades already")

        fractional = self.risk.fractional_shares and asset.fractionable and target_price is None
        risk = self.risk if fractional == self.risk.fractional_shares else RiskConfig(**{**self.risk.to_dict(), "fractional_shares": fractional})
        qty = position_size(equity, price, stop_distance, risk, buying_power=account.buying_power,
                            drawdown_pct=self._drawdown_pct(equity))
        if qty <= 0:
            msg = (f"position too small: equity ${equity:,.0f}, risk {self.risk.risk_per_trade_pct}% = "
                   f"${equity * self.risk.risk_per_trade_pct / 100:,.0f}, stop distance {stop_distance:.2f}")
            return self._result(False, "entry", symbol, msg)

        broker_side = "buy" if side == "long" else "sell"
        stop_px = round_price(stop_price)
        target_px = round_price(target_price) if target_price else None
        try:
            order = self.broker.submit_bracket(symbol, broker_side, qty, stop_px, target_px, entry_type="market")
        except BrokerError as exc:
            self._alert(trade_alert("error", symbol, side, qty, price, note=str(exc)[:300], paper=self.paper))
            return self._result(False, "entry", symbol, f"order rejected: {exc}")

        self.trade_state[symbol] = {"side": side, "entry": price, "initial_stop": stop_px, "stop": stop_px,
                                    "target": target_px, "qty": qty, "strategy": strategy, "interval": interval,
                                    "order_id": order.id, "opened": datetime.now(timezone.utc).isoformat()}
        self._alert(trade_alert("entry", symbol, side, qty, price, stop_px, target_px, strategy, note, paper=self.paper))
        return self._result(True, "entry", symbol, f"{broker_side} {qty:g} @ ~{price:.2f} stop {stop_px} target {target_px}",
                            qty=qty, order_id=order.id, stop=stop_px, target=target_px)

    def exit(self, symbol: str, reason: str = "signal") -> dict:
        symbol = symbol.upper()
        try:
            self.broker.cancel_orders(symbol)
            position = self.broker.get_position(symbol)
            if position is None or abs(position.qty) == 0:
                self.trade_state.pop(symbol, None)
                return self._result(True, "exit", symbol, "no open position (orders cancelled)")
            order = self.broker.close_position(symbol)
        except BrokerError as exc:
            return self._result(False, "exit", symbol, f"close failed: {exc}")
        state = self.trade_state.pop(symbol, {})
        price = position.current_price or state.get("entry") or 0.0
        self._alert(trade_alert("exit", symbol, position.side, abs(position.qty), price,
                                strategy=state.get("strategy", ""), note=f"reason: {reason}", paper=self.paper))
        return self._result(True, "exit", symbol, f"closed {abs(position.qty):g} shares ({reason})",
                            qty=abs(position.qty), order_id=getattr(order, "id", None))

    def move_stop(self, symbol: str, new_stop: float, kind: str = "trail") -> dict:
        symbol = symbol.upper()
        position = self.broker.get_position(symbol)
        if position is None or abs(position.qty) == 0:
            return self._result(False, kind, symbol, "no open position")
        stop_order = self.broker.open_stop_order(symbol)
        if stop_order is None:
            return self._result(False, kind, symbol, "no resting stop order found")
        new_stop = round_price(new_stop)
        current = stop_order.stop_price or 0.0
        better = new_stop > current if position.side == "long" else new_stop < current
        if not better:
            return self._result(True, kind, symbol, f"stop {current} already at/beyond {new_stop}", changed=False)
        try:
            self.broker.replace_order(stop_order.id, stop_price=new_stop)
        except BrokerError as exc:
            return self._result(False, kind, symbol, f"replace failed: {exc}")
        state = self.trade_state.setdefault(symbol, {"side": position.side, "entry": position.avg_entry,
                                                     "initial_stop": current})
        state["stop"] = new_stop
        self._alert(trade_alert(kind, symbol, position.side, abs(position.qty), position.current_price or position.avg_entry,
                                stop=new_stop, strategy=state.get("strategy", ""), paper=self.paper))
        return self._result(True, kind, symbol, f"stop moved {current} -> {new_stop}", changed=True, stop=new_stop)

    def breakeven(self, symbol: str) -> dict:
        position = self.broker.get_position(symbol.upper())
        if position is None:
            return self._result(False, "breakeven", symbol.upper(), "no open position")
        return self.move_stop(symbol, position.avg_entry, kind="breakeven")

    def manage(self, symbol: str, last_price: float, atr: float | None = None, breakeven_r: float = 0.0,
               trail_mult: float = 0.0) -> dict | None:
        """Apply breakeven / trailing-stop rules to an open position. Returns the action taken, if any."""
        symbol = symbol.upper()
        state = self.trade_state.get(symbol)
        position = self.broker.get_position(symbol)
        if position is None or abs(position.qty) == 0:
            self.trade_state.pop(symbol, None)
            return None
        if state is None:
            stop_order = self.broker.open_stop_order(symbol)
            state = {"side": position.side, "entry": position.avg_entry,
                     "initial_stop": stop_order.stop_price if stop_order else None, "stop": stop_order.stop_price if stop_order else None}
            self.trade_state[symbol] = state
        entry = state.get("entry") or position.avg_entry
        sign = 1 if position.side == "long" else -1
        risk_per_share = abs(entry - state["initial_stop"]) if state.get("initial_stop") else None
        candidates = []
        if breakeven_r > 0 and risk_per_share:
            if sign * (last_price - entry) >= breakeven_r * risk_per_share:
                candidates.append(("breakeven", entry))
        if trail_mult > 0 and atr:
            candidates.append(("trail", last_price - sign * trail_mult * atr))
        if not candidates:
            return None
        best = max(candidates, key=lambda c: sign * c[1])
        return self.move_stop(symbol, best[1], kind=best[0])

    def sync_state(self) -> None:
        """Forget bookkeeping for symbols the broker no longer holds (stopped out overnight, etc.)."""
        held = {p.symbol for p in self.broker.get_positions() if abs(p.qty) > 0}
        for symbol in list(self.trade_state):
            if symbol not in held:
                self.trade_state.pop(symbol, None)
