"""Live / paper trading loop: one bot per symbol, signals on completed bars, orders through the engine.

Daily bots run once per trading day at `daily_run_at` (default 16:05 ET) on the just-closed bar, so
orders queue for the next open - the same fill assumption the backtester uses. Intraday bots run
after every completed bar while the market is open.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import ET, PortfolioConfig
from .data import DataLoader, drop_incomplete_bar, interval_to_timedelta
from .execution import OrderEngine
from .regime import align_regime, market_regime
from .strategies import get_strategy

log = logging.getLogger("stockbot.live")


class LiveTrader:
    def __init__(self, cfg: PortfolioConfig, engine: OrderEngine, loader: DataLoader, state_path: str | Path | None = None):
        self.cfg = cfg
        self.engine = engine
        self.loader = loader
        self.state_path = Path(state_path or cfg.state_file)
        self.state = {"day": None, "day_start_equity": None, "last_bar": {}, "trade_state": {}}
        self.load_state()

    # ---- state ------------------------------------------------------------------------------------
    def load_state(self) -> None:
        if self.state_path.exists():
            try:
                self.state.update(json.loads(self.state_path.read_text()))
                self.engine.trade_state = dict(self.state.get("trade_state") or {})
                self.engine.day_start_equity = self.state.get("day_start_equity")
            except (OSError, ValueError) as exc:
                log.warning("could not read state file %s: %s", self.state_path, exc)

    def save_state(self) -> None:
        self.state["trade_state"] = self.engine.trade_state
        self.state["day_start_equity"] = self.engine.day_start_equity
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(self.state, indent=2, default=str))
        except OSError as exc:
            log.warning("could not write state file %s: %s", self.state_path, exc)

    # ---- scheduling -------------------------------------------------------------------------------
    @staticmethod
    def now() -> pd.Timestamp:
        return pd.Timestamp.now(tz=ET)

    def _new_day(self, now: pd.Timestamp) -> None:
        day = now.strftime("%Y-%m-%d")
        if self.state.get("day") != day:
            self.state["day"] = day
            try:
                account = self.engine.account()
                self.engine.day_start_equity = account.equity
                self.state["day_start_equity"] = account.equity
                log.info("new trading day %s, equity %.2f", day, account.equity)
            except Exception as exc:  # pragma: no cover - network
                log.warning("could not read account at day start: %s", exc)
            self.engine.sync_state()

    def _run_time(self, bot) -> tuple[int, int]:
        text = bot.run_at or self.cfg.daily_run_at
        hour, minute = text.split(":")
        return int(hour), int(minute)

    def is_due(self, bot, now: pd.Timestamp, market_open: bool) -> bool:
        last = self.state["last_bar"].get(bot.name)
        if bot.interval in ("1d", "1wk"):
            hour, minute = self._run_time(bot)
            if (now.hour, now.minute) < (hour, minute) or now.weekday() >= 5:
                return False
            return last is None or pd.Timestamp(last).tz_convert(ET).normalize() < now.normalize()
        if not market_open:
            return False
        step = interval_to_timedelta(bot.interval)
        if last is None:
            return True
        return now - pd.Timestamp(last).tz_convert(ET) >= 2 * step

    # ---- processing -------------------------------------------------------------------------------
    def regime_for(self, bot, index: pd.Index, now: pd.Timestamp):
        if not self.cfg.regime_for(bot) or not self.cfg.benchmark:
            return None
        try:
            bench = self.loader.get(self.cfg.benchmark, "1d", lookback_bars=max(self.cfg.lookback_bars, 260))
            bench = drop_incomplete_bar(bench, "1d", now)
        except Exception as exc:
            log.warning("regime benchmark %s unavailable (%s) - trading without the filter", self.cfg.benchmark, exc)
            return None
        intraday = bot.interval not in ("1d", "1wk")
        return align_regime(market_regime(bench)["risk_on"], index, intraday=intraday)

    def process_bot(self, bot, now: pd.Timestamp | None = None, force: bool = False) -> dict:
        now = now or self.now()
        df = self.loader.get(bot.symbol, bot.interval, lookback_bars=self.cfg.lookback_bars)
        df = drop_incomplete_bar(df, bot.interval, now)
        if df.empty:
            return {"bot": bot.name, "action": "skip", "message": "no data"}
        last_bar = df.index[-1]
        prev = self.state["last_bar"].get(bot.name)
        if prev is not None and pd.Timestamp(prev) >= last_bar:
            return {"bot": bot.name, "action": "skip", "message": f"bar {last_bar} already processed"}

        strategy = get_strategy(bot.strategy, **bot.params)
        regime = self.regime_for(bot, df.index, now)
        sig = strategy.latest(df, regime)
        execution = self.cfg.execution_for(bot)
        broker = self.engine.broker
        if hasattr(broker, "set_price"):
            broker.set_price(bot.symbol, sig["close"])
        position = broker.get_position(bot.symbol)
        result: dict = {"bot": bot.name, "bar": str(last_bar), "close": sig["close"], "signal": sig, "action": "none"}

        if position is not None and abs(position.qty) > 0:
            exit_signal = (position.side == "long" and sig["long_exit"]) or (position.side == "short" and sig["short_exit"])
            if exit_signal:
                result.update(action="exit", result=self.engine.exit(bot.symbol, reason=f"{bot.strategy} exit signal"))
            else:
                managed = self.engine.manage(bot.symbol, sig["close"], sig["atr"], execution.breakeven_r, execution.trail_mult)
                if managed:
                    result.update(action=managed.get("action", "manage"), result=managed)
        else:
            side = "long" if sig["long_entry"] else ("short" if sig["short_entry"] else None)
            if side and sig["stop_distance"]:
                sign = 1 if side == "long" else -1
                stop = sig["close"] - sign * sig["stop_distance"]
                target = sig["close"] + sign * sig["target_distance"] if sig["target_distance"] else None
                result.update(action="entry", result=self.engine.enter(
                    bot.symbol, side, sig["close"], stop, target, strategy=bot.strategy, interval=bot.interval,
                    note=f"signal bar {last_bar:%Y-%m-%d %H:%M}"))
        self.state["last_bar"][bot.name] = last_bar.isoformat()
        log.info("%s bar %s close %.2f -> %s", bot.name, last_bar, sig["close"], result["action"])
        return result

    def run_once(self, force: bool = False, now: pd.Timestamp | None = None) -> list[dict]:
        now = now or self.now()
        self._new_day(now)
        try:
            clock = self.engine.broker.get_clock()
            market_open = clock.is_open
        except Exception as exc:  # pragma: no cover - network
            log.warning("clock unavailable: %s", exc)
            market_open = False
        results = []
        for bot in self.cfg.enabled_bots:
            if not force and not self.is_due(bot, now, market_open):
                continue
            try:
                results.append(self.process_bot(bot, now, force=force))
            except Exception as exc:
                log.exception("bot %s failed", bot.name)
                results.append({"bot": bot.name, "action": "error", "message": str(exc)})
                self.engine.notifier.send(f"[ERROR] {bot.name}: {exc}")
        self.save_state()
        return results

    def run(self, poll_seconds: int = 60, once: bool = False) -> None:
        log.info("live trader started: %d bots, broker=%s", len(self.cfg.enabled_bots), self.engine.broker.name)
        self.engine.notifier.send(f"stockbot started with {len(self.cfg.enabled_bots)} bots on {self.engine.broker.name}")
        if once:
            for r in self.run_once(force=True):
                detail = r.get("result", {}).get("message") or r.get("message", "")
                log.info("%-32s %-22s close %-9s %-7s %s", r.get("bot"), r.get("bar", ""),
                         f"{r['close']:.2f}" if "close" in r else "-", r.get("action"), detail)
            return
        while True:
            try:
                self.run_once()
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                log.exception("run_once failed: %s", exc)
            time.sleep(poll_seconds)
