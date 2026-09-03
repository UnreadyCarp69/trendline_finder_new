"""Configuration: environment credentials, risk limits, execution rules and the portfolio of bots."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

ET = "America/New_York"


def env(name: str, default: Any = None) -> Any:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value


def env_bool(name: str, default: bool = False) -> bool:
    value = env(name)
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def env_float(name: str, default: float) -> float:
    value = env(name)
    return default if value is None else float(value)


def _from_dict(cls, data: dict | None):
    data = dict(data or {})
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**data)


@dataclass
class RiskConfig:
    """Position sizing and portfolio-level risk limits (the 'position optimizer' layer)."""

    risk_per_trade_pct: float = 1.0        # % of equity lost if the stop is hit
    max_position_pct: float = 25.0         # max notional of one position as % of equity
    max_open_positions: int = 5
    max_daily_loss_pct: float = 3.0        # stop opening trades after losing this much in a day
    allow_shorts: bool = False             # stocks: long-only by default
    fractional_shares: bool = False        # bracket orders need whole shares on Alpaca
    max_leverage: float = 1.0              # 1.0 = cash account behaviour, no margin
    sizing_model: str = "fixed_risk"       # fixed_risk | kelly | vol_target
    kelly_fraction: float = 0.25           # fraction of full Kelly when sizing_model == "kelly"
    vol_target_pct: float = 1.0            # target daily % move of the position when vol_target
    dd_throttle_pct: float = 10.0          # when drawdown exceeds this, scale risk down
    dd_throttle_factor: float = 0.5
    pdt_guard: bool = True                 # avoid day-trade round trips under $25k equity

    @classmethod
    def from_dict(cls, data: dict | None) -> "RiskConfig":
        return _from_dict(cls, data)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExecutionConfig:
    """How entries and exits are executed and managed, shared by backtester and live trader."""

    fill: str = "next_open"                # next_open | close
    entry_type: str = "market"             # market | limit
    slippage_bps: float = 5.0              # per side, applied to market fills
    commission_per_share: float = 0.0
    commission_pct: float = 0.0            # % of notional per side
    stop_first: bool = True                # if stop and target hit in one bar, assume stop
    tp_tiers: list = field(default_factory=list)   # [[r_multiple, close_fraction], ...]
    breakeven_r: float = 0.0               # move stop to entry after this many R (0 = off)
    trail_mult: float = 0.0                # ATR trailing stop multiple (0 = off)
    max_bars: int = 0                      # time stop in bars (0 = off)
    cooldown_bars: int = 0                 # bars to wait after a losing trade

    @classmethod
    def from_dict(cls, data: dict | None) -> "ExecutionConfig":
        cfg = _from_dict(cls, data)
        cfg.tp_tiers = [[float(r), float(frac)] for r, frac in (cfg.tp_tiers or [])]
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BotConfig:
    """One bot = one symbol + one strategy + one timeframe (mirrors 'one bot per pair')."""

    symbol: str
    strategy: str
    interval: str = "1d"
    params: dict = field(default_factory=dict)
    capital: float | None = None           # capital slice for portfolio backtests
    enabled: bool = True
    run_at: str | None = None              # "HH:MM" ET override for daily bots
    regime_filter: bool | None = None      # override the portfolio default
    execution: dict = field(default_factory=dict)  # per-bot ExecutionConfig overrides

    @classmethod
    def from_dict(cls, data: dict) -> "BotConfig":
        bot = _from_dict(cls, data)
        bot.symbol = bot.symbol.upper()
        return bot

    @property
    def name(self) -> str:
        return f"{self.symbol}:{self.strategy}:{self.interval}"


@dataclass
class PortfolioConfig:
    name: str = "stock-bot"
    initial_capital: float = 10_000.0
    benchmark: str = "SPY"
    regime_filter: bool = True
    data_source: str = "auto"              # auto | yfinance | alpaca | csv
    daily_run_at: str = "16:05"            # ET: after the close, orders queue for next open
    timezone: str = ET
    state_file: str = "state/live_state.json"
    lookback_bars: int = 400
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    bots: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "PortfolioConfig":
        data = dict(data or {})
        risk = RiskConfig.from_dict(data.pop("risk", None))
        execution = ExecutionConfig.from_dict(data.pop("execution", None))
        bots = [BotConfig.from_dict(b) for b in data.pop("bots", [])]
        cfg = _from_dict(cls, data)
        cfg.risk, cfg.execution, cfg.bots = risk, execution, bots
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "PortfolioConfig":
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls.from_dict(data)

    def execution_for(self, bot: BotConfig) -> ExecutionConfig:
        merged = self.execution.to_dict()
        merged.update(bot.execution or {})
        return ExecutionConfig.from_dict(merged)

    def regime_for(self, bot: BotConfig) -> bool:
        return self.regime_filter if bot.regime_filter is None else bool(bot.regime_filter)

    @property
    def enabled_bots(self) -> list:
        return [b for b in self.bots if b.enabled]


@dataclass
class Credentials:
    """Secrets and endpoints, read from the environment / .env file."""

    alpaca_key: str | None = None
    alpaca_secret: str | None = None
    alpaca_paper: bool = True
    alpaca_data_feed: str = "iex"          # iex is free; sip needs a paid data plan
    telegram_token: str | None = None
    telegram_chat_id: str | None = None
    discord_webhook_url: str | None = None
    webhook_passphrase: str | None = None
    data_source: str = "auto"

    @classmethod
    def from_env(cls) -> "Credentials":
        return cls(
            alpaca_key=env("ALPACA_API_KEY"),
            alpaca_secret=env("ALPACA_SECRET_KEY"),
            alpaca_paper=env_bool("ALPACA_PAPER", True),
            alpaca_data_feed=env("ALPACA_DATA_FEED", "iex"),
            telegram_token=env("TELEGRAM_BOT_TOKEN"),
            telegram_chat_id=env("TELEGRAM_CHAT_ID"),
            discord_webhook_url=env("DISCORD_WEBHOOK_URL"),
            webhook_passphrase=env("WEBHOOK_PASSPHRASE"),
            data_source=env("DATA_SOURCE", "auto"),
        )

    @property
    def has_alpaca(self) -> bool:
        return bool(self.alpaca_key and self.alpaca_secret)
