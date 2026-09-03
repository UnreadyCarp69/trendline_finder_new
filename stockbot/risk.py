"""Position sizing and trade-level risk maths.

Core formula (same as the exchange bot this project mirrors):

    shares = (equity * risk_per_trade) / |entry_price - stop_price|

then capped by max position notional, leverage / buying power and rounded to whole shares.
"""
from __future__ import annotations

import math

from .config import RiskConfig


def kelly_fraction(win_rate: float, payoff: float) -> float:
    """Full Kelly fraction for a win probability and average win/average loss ratio."""
    if payoff <= 0:
        return 0.0
    return max(0.0, win_rate - (1.0 - win_rate) / payoff)


def round_shares(shares: float, fractional: bool = False) -> float:
    if shares <= 0 or not math.isfinite(shares):
        return 0.0
    if fractional:
        return math.floor(shares * 1000.0) / 1000.0
    return float(math.floor(shares))


def risk_budget(
    equity: float,
    risk: RiskConfig,
    drawdown_pct: float = 0.0,
    win_rate: float | None = None,
    payoff: float | None = None,
) -> float:
    """Dollars we are willing to lose on the next trade."""
    pct = risk.risk_per_trade_pct / 100.0
    if risk.sizing_model == "kelly" and win_rate is not None and payoff is not None:
        pct = min(pct * 5.0, risk.kelly_fraction * kelly_fraction(win_rate, payoff))
    if risk.dd_throttle_pct > 0 and drawdown_pct >= risk.dd_throttle_pct:
        pct *= risk.dd_throttle_factor
    return max(0.0, equity * pct)


def position_size(
    equity: float,
    price: float,
    stop_distance: float,
    risk: RiskConfig,
    buying_power: float | None = None,
    drawdown_pct: float = 0.0,
    win_rate: float | None = None,
    payoff: float | None = None,
    atr_pct: float | None = None,
) -> float:
    """Number of shares to trade. Returns 0.0 when the trade cannot be sized safely."""
    if price <= 0 or equity <= 0:
        return 0.0
    if not stop_distance or stop_distance <= 0 or not math.isfinite(stop_distance):
        return 0.0

    if risk.sizing_model == "vol_target" and atr_pct:
        # size so that one ATR move equals vol_target_pct of equity
        target_move = equity * risk.vol_target_pct / 100.0
        shares = target_move / (price * atr_pct / 100.0)
    else:
        budget = risk_budget(equity, risk, drawdown_pct, win_rate, payoff)
        shares = budget / stop_distance

    max_notional = equity * risk.max_position_pct / 100.0 * risk.max_leverage
    shares = min(shares, max_notional / price)
    if buying_power is not None:
        shares = min(shares, max(0.0, buying_power) / price)
    return round_shares(shares, risk.fractional_shares)


def r_multiple(entry: float, exit_price: float, stop: float, side: str = "long") -> float:
    risk_per_share = abs(entry - stop)
    if risk_per_share == 0:
        return 0.0
    pnl = (exit_price - entry) if side == "long" else (entry - exit_price)
    return pnl / risk_per_share


def stop_and_target(price: float, stop_distance: float, target_distance: float | None, side: str):
    """Absolute stop / target prices from distances, in the trade's direction."""
    if side == "long":
        stop = price - stop_distance
        target = price + target_distance if target_distance and target_distance > 0 else None
    else:
        stop = price + stop_distance
        target = price - target_distance if target_distance and target_distance > 0 else None
    return stop, target


def round_price(price: float) -> float:
    """Alpaca accepts 2 decimals for >= $1 stocks and 4 decimals below $1."""
    if price >= 1.0:
        return round(price + 1e-9, 2)
    return round(price + 1e-9, 4)
