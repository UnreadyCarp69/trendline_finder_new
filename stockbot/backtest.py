"""Event-driven, bar-by-bar backtester with realistic fills.

* signals on bar t are acted on at the open of bar t+1 (or at the close of t with fill="close")
* every fill pays slippage (bps) and commission; stops are market exits, targets are limit fills
* gaps through a stop / target fill at the open, not at the stop price
* optional partial take-profit tiers, breakeven move, ATR trailing stop, time stop and loss cooldown
* position size = risk % of *current* equity / stop distance, capped by max position and leverage
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import ExecutionConfig, RiskConfig
from .data import bars_per_year
from .metrics import compute_metrics, format_metrics, verdict
from .risk import position_size, stop_and_target


@dataclass
class Fill:
    time: Any
    price: float
    shares: float
    reason: str


@dataclass
class Trade:
    symbol: str
    side: str
    entry_time: Any
    entry_price: float
    shares: float
    stop: float
    target: float | None
    signal_time: Any = None
    initial_stop: float = 0.0
    risk_per_share: float = 0.0
    open_shares: float = 0.0
    fees: float = 0.0
    bars: int = 0
    mfe_r: float = 0.0
    mae_r: float = 0.0
    exits: list = field(default_factory=list)
    tiers: list = field(default_factory=list)

    @property
    def sign(self) -> int:
        return 1 if self.side == "long" else -1

    @property
    def is_closed(self) -> bool:
        return self.open_shares <= 1e-9

    @property
    def exit_time(self):
        return self.exits[-1].time if self.exits else None

    @property
    def exit_price(self) -> float:
        if not self.exits:
            return float("nan")
        total = sum(f.shares for f in self.exits)
        return sum(f.price * f.shares for f in self.exits) / total if total else float("nan")

    @property
    def reason(self) -> str:
        return self.exits[-1].reason if self.exits else "open"

    @property
    def gross_pnl(self) -> float:
        return sum(self.sign * (f.price - self.entry_price) * f.shares for f in self.exits)

    @property
    def pnl(self) -> float:
        return self.gross_pnl - self.fees

    @property
    def r(self) -> float:
        denom = self.risk_per_share * self.shares
        return self.pnl / denom if denom else 0.0

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol, "side": self.side, "signal_time": self.signal_time,
            "entry_time": self.entry_time, "entry_price": round(self.entry_price, 4), "shares": self.shares,
            "initial_stop": round(self.initial_stop, 4), "stop": round(self.stop, 4), "target": round(self.target, 4) if self.target else None,
            "exit_time": self.exit_time, "exit_price": round(self.exit_price, 4) if self.exits else None,
            "pnl": round(self.pnl, 2), "r": round(self.r, 3), "bars": self.bars, "reason": self.reason,
            "fees": round(self.fees, 2), "mfe_r": round(self.mfe_r, 2), "mae_r": round(self.mae_r, 2),
        }


@dataclass
class BacktestResult:
    symbol: str
    strategy: str
    params: dict
    interval: str
    initial_capital: float
    trades: list
    equity: pd.Series
    signals: pd.DataFrame
    execution: ExecutionConfig
    risk: RiskConfig
    _metrics: dict | None = None

    @property
    def metrics(self) -> dict:
        if self._metrics is None:
            self._metrics = compute_metrics(self.trades, self.equity, self.initial_capital, bars_per_year(self.interval))
        return self._metrics

    def verdict(self, robustness: dict | None = None) -> tuple[str, list[str]]:
        return verdict(self.metrics, robustness)

    def trades_df(self) -> pd.DataFrame:
        return pd.DataFrame([t.to_dict() for t in self.trades])

    def summary(self) -> str:
        title = f"{self.symbol} {self.interval} - {self.strategy} {self.params}"
        label, reasons = self.verdict()
        text = format_metrics(self.metrics, title)
        return text + f"\nVerdict: {label} ({'; '.join(reasons)})"

    def to_dict(self) -> dict:
        label, reasons = self.verdict()
        return {"symbol": self.symbol, "strategy": self.strategy, "params": self.params, "interval": self.interval,
                "metrics": self.metrics, "verdict": label, "verdict_reasons": reasons,
                "trades": [t.to_dict() for t in self.trades]}


def run_backtest(df: pd.DataFrame, strategy, execution: ExecutionConfig | None = None, risk: RiskConfig | None = None,
                 initial_capital: float = 10_000.0, symbol: str = "", interval: str = "1d",
                 regime: pd.Series | None = None) -> BacktestResult:
    execution = execution or ExecutionConfig()
    risk = risk or RiskConfig()
    sig = strategy.signals(df, regime)
    idx = sig.index
    n = len(sig)
    o = sig["open"].to_numpy(dtype=float)
    h = sig["high"].to_numpy(dtype=float)
    l = sig["low"].to_numpy(dtype=float)
    c = sig["close"].to_numpy(dtype=float)
    atr_arr = sig["atr"].to_numpy(dtype=float)
    long_entry = sig["long_entry"].to_numpy(dtype=bool)
    short_entry = sig["short_entry"].to_numpy(dtype=bool) & bool(risk.allow_shorts)
    long_exit = sig["long_exit"].to_numpy(dtype=bool)
    short_exit = sig["short_exit"].to_numpy(dtype=bool)
    stop_dist = sig["stop_distance"].to_numpy(dtype=float)
    tgt_dist = sig["target_distance"].to_numpy(dtype=float)

    slip = execution.slippage_bps / 10_000.0
    fill_at_close = execution.fill == "close"
    trail_mult = float(execution.trail_mult or 0.0)
    breakeven_r = float(execution.breakeven_r or 0.0)
    max_bars = int(execution.max_bars or 0)
    cooldown = int(execution.cooldown_bars or 0)
    tiers_cfg = [(float(r), float(f)) for r, f in (execution.tp_tiers or [])]

    def fees_for(price: float, shares: float) -> float:
        return execution.commission_per_share * shares + execution.commission_pct / 100.0 * price * shares

    realized = float(initial_capital)
    peak = realized
    equity = np.empty(n, dtype=float)
    trades: list[Trade] = []
    pos: Trade | None = None
    pending: dict | None = None
    pending_exit = False
    cooldown_until = -1

    def open_position(t: int, price_ref: float, time_ref, order: dict) -> Trade | None:
        nonlocal realized
        side = order["side"]
        sign = 1 if side == "long" else -1
        price = price_ref * (1.0 + sign * slip)
        dd_pct = (peak - realized) / peak * 100.0 if peak > 0 else 0.0
        atr_pct = (order["atr"] / price * 100.0) if order.get("atr") and price else None
        shares = position_size(realized, price, order["stop_dist"], risk, drawdown_pct=dd_pct, atr_pct=atr_pct)
        if shares <= 0:
            return None
        stop, target = stop_and_target(price, order["stop_dist"], order["target_dist"], side)
        fee = fees_for(price, shares)
        realized -= fee
        trade = Trade(symbol=symbol, side=side, entry_time=time_ref, entry_price=price, shares=shares, stop=stop,
                      target=target, signal_time=order["signal_time"], initial_stop=stop,
                      risk_per_share=order["stop_dist"], open_shares=shares, fees=fee)
        trade.tiers = [[price + sign * r_mult * order["stop_dist"], frac * shares, False] for r_mult, frac in tiers_cfg]
        return trade

    def close_shares(trade: Trade, t: int, price: float, shares: float, reason: str, market: bool) -> None:
        nonlocal realized
        shares = min(shares, trade.open_shares)
        if shares <= 0:
            return
        if market:
            price = price * (1.0 - trade.sign * slip)
        fee = fees_for(price, shares)
        trade.fees += fee
        realized += trade.sign * (price - trade.entry_price) * shares - fee
        trade.open_shares -= shares
        trade.exits.append(Fill(time=idx[t], price=price, shares=shares, reason=reason))

    for t in range(n):
        # 1) fill the entry queued on the previous bar at this bar's open
        if pending is not None and pos is None and not fill_at_close:
            pos = open_position(t, o[t], idx[t], pending)
            pending = None

        # 2) manage the open position on this bar
        if pos is not None:
            sign = pos.sign
            if pending_exit:
                close_shares(pos, t, o[t], pos.open_shares, "signal", market=True)
                pending_exit = False
            else:
                def stop_hit() -> bool:
                    if sign == 1:
                        if o[t] < pos.stop:
                            close_shares(pos, t, o[t], pos.open_shares, "stop_gap", market=True); return True
                        if l[t] <= pos.stop:
                            close_shares(pos, t, pos.stop, pos.open_shares, "stop", market=True); return True
                    else:
                        if o[t] > pos.stop:
                            close_shares(pos, t, o[t], pos.open_shares, "stop_gap", market=True); return True
                        if h[t] >= pos.stop:
                            close_shares(pos, t, pos.stop, pos.open_shares, "stop", market=True); return True
                    return False

                def tiers_hit() -> None:
                    for tier in pos.tiers:
                        price_lvl, shares_lvl, done = tier
                        if done or pos.open_shares <= 0:
                            continue
                        if sign == 1 and h[t] >= price_lvl:
                            close_shares(pos, t, max(price_lvl, o[t]), shares_lvl, "tp_tier", market=False); tier[2] = True
                        elif sign == -1 and l[t] <= price_lvl:
                            close_shares(pos, t, min(price_lvl, o[t]), shares_lvl, "tp_tier", market=False); tier[2] = True

                def target_hit() -> bool:
                    if pos.target is None:
                        return False
                    if sign == 1 and h[t] >= pos.target:
                        close_shares(pos, t, max(pos.target, o[t]), pos.open_shares, "target", market=False); return True
                    if sign == -1 and l[t] <= pos.target:
                        close_shares(pos, t, min(pos.target, o[t]), pos.open_shares, "target", market=False); return True
                    return False

                if execution.stop_first:
                    if not stop_hit():
                        tiers_hit()
                        target_hit()
                else:
                    tiers_hit()
                    if not target_hit():
                        stop_hit()
                if not pos.is_closed and max_bars and pos.bars + 1 >= max_bars:
                    close_shares(pos, t, c[t], pos.open_shares, "time", market=True)

            if not pos.is_closed:
                pos.bars += 1
                if pos.risk_per_share > 0:
                    fav = (h[t] - pos.entry_price) if sign == 1 else (pos.entry_price - l[t])
                    adv = (pos.entry_price - l[t]) if sign == 1 else (h[t] - pos.entry_price)
                    pos.mfe_r = max(pos.mfe_r, fav / pos.risk_per_share)
                    pos.mae_r = max(pos.mae_r, adv / pos.risk_per_share)
                if breakeven_r > 0:
                    trigger = pos.entry_price + sign * breakeven_r * pos.risk_per_share
                    reached = h[t] >= trigger if sign == 1 else l[t] <= trigger
                    if reached:
                        pos.stop = max(pos.stop, pos.entry_price) if sign == 1 else min(pos.stop, pos.entry_price)
                if trail_mult > 0 and np.isfinite(atr_arr[t]):
                    trail = c[t] - sign * trail_mult * atr_arr[t]
                    pos.stop = max(pos.stop, trail) if sign == 1 else min(pos.stop, trail)
            else:
                trades.append(pos)
                if pos.pnl < 0 and cooldown > 0:
                    cooldown_until = t + cooldown
                pos = None

        # 3) mark to market
        unrealized = 0.0 if pos is None else pos.sign * (c[t] - pos.entry_price) * pos.open_shares
        equity[t] = realized + unrealized
        peak = max(peak, equity[t])

        # 4) read this bar's signal for the next bar
        if pos is not None:
            if (pos.side == "long" and long_exit[t]) or (pos.side == "short" and short_exit[t]):
                pending_exit = True
        elif pending is None and t >= cooldown_until:
            order = None
            if long_entry[t]:
                order = {"side": "long"}
            elif short_entry[t]:
                order = {"side": "short"}
            if order is not None and np.isfinite(stop_dist[t]) and stop_dist[t] > 0:
                order.update({"stop_dist": float(stop_dist[t]),
                              "target_dist": float(tgt_dist[t]) if np.isfinite(tgt_dist[t]) else None,
                              "signal_time": idx[t], "atr": float(atr_arr[t]) if np.isfinite(atr_arr[t]) else None})
                if fill_at_close:
                    pos = open_position(t, c[t], idx[t], order)
                    if pos is not None:
                        equity[t] = realized + 0.0
                elif t < n - 1:
                    pending = order

    if pos is not None:
        close_shares(pos, n - 1, c[n - 1], pos.open_shares, "end", market=True)
        trades.append(pos)
        equity[n - 1] = realized

    equity_series = pd.Series(equity, index=idx, name="equity")
    return BacktestResult(symbol=symbol, strategy=strategy.name, params=dict(strategy.p), interval=interval,
                          initial_capital=initial_capital, trades=trades, equity=equity_series, signals=sig,
                          execution=execution, risk=risk)
