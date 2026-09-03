"""Strategy registry."""
from __future__ import annotations

from .base import Strategy, parse_params, SIGNAL_COLUMNS
from .bollinger_reversion import BollingerReversion
from .breakout import Breakout
from .mean_reversion import MeanReversion
from .trend_following import TrendFollowing
from .trendline_breakout import TrendlineBreakout

STRATEGIES: dict[str, type[Strategy]] = {
    cls.name: cls for cls in (MeanReversion, BollingerReversion, TrendFollowing, Breakout, TrendlineBreakout)
}


def get_strategy(name: str, **params) -> Strategy:
    key = name.strip().lower()
    if key not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{name}'. Available: {', '.join(sorted(STRATEGIES))}")
    return STRATEGIES[key](**params)


def strategy_class(name: str) -> type[Strategy]:
    key = name.strip().lower()
    if key not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{name}'. Available: {', '.join(sorted(STRATEGIES))}")
    return STRATEGIES[key]


def list_strategies() -> list[tuple[str, str]]:
    return [(name, cls.description) for name, cls in sorted(STRATEGIES.items())]


__all__ = ["Strategy", "STRATEGIES", "get_strategy", "strategy_class", "list_strategies", "parse_params",
           "SIGNAL_COLUMNS"]
